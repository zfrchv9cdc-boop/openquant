import os
from pathlib import Path
import subprocess
import sys

import pytest

for dependency in ('torch', 'triton', 'transformers', 'safetensors'):
    pytest.importorskip(dependency)

import numpy as np
import torch

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Embedding
from openquant.research_fused_bert_embeddings import (
    ResearchFusedBertEmbeddings,
    fused_packed_bert_embeddings,
)


def tiny_packed(rows=4, dimension=8, group=4):
    values = np.arange(rows * dimension, dtype=np.float32).reshape(rows, dimension)
    quantized = quantize_int4_groupwise(values, group)
    return PackedInt4Embedding(torch.nn.Embedding(rows, dimension), quantized.data,
                               quantized.scales, quantized.shape, group)


def test_cpu_interpreter_matches_reference_for_odd_and_minilm_shapes():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1')
    env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
    result = subprocess.run(
        [sys.executable, str(root / 'tests' / 'triton_fused_bert_embeddings_interpreter_check.py')],
        cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_rejects_bad_shape_and_bad_types_before_cuda_launch():
    words, positions = tiny_packed(), tiny_packed(rows=12)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    pos = torch.tensor([[0, 1]], dtype=torch.int64)
    types = torch.zeros_like(ids)
    type_weight = torch.zeros((2, 8), dtype=torch.float32)
    gamma = torch.ones(8, dtype=torch.float32)
    beta = torch.zeros(8, dtype=torch.float32)

    with pytest.raises(ValueError, match='rank-2'):
        fused_packed_bert_embeddings(ids.reshape(-1), pos, types, words, positions,
                                     type_weight, gamma, beta)
    with pytest.raises(ValueError, match='shape'):
        fused_packed_bert_embeddings(ids, pos[:, :1], types, words, positions,
                                     type_weight, gamma, beta)
    with pytest.raises(ValueError, match='token_type_ids'):
        fused_packed_bert_embeddings(ids, pos, torch.zeros_like(ids, dtype=torch.float32),
                                     words, positions, type_weight, gamma, beta)
    with pytest.raises(ValueError, match='finite and positive'):
        fused_packed_bert_embeddings(ids, pos, types, words, positions,
                                     type_weight, gamma, beta, eps=float('nan'))


def test_adapter_falls_back_without_changing_training_semantics():
    class BertLikeEmbeddings(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.word_embeddings = tiny_packed()
            self.position_embeddings = tiny_packed(rows=12)
            self.token_type_embeddings = torch.nn.Embedding(2, 8)
            self.LayerNorm = torch.nn.LayerNorm(8)
            self.dropout = torch.nn.Dropout(.1)
            self.position_embedding_type = 'absolute'
            self.register_buffer('position_ids', torch.arange(12).view(1, -1))
            self.register_buffer('token_type_ids', torch.zeros((1, 12), dtype=torch.long))
            self.called = False

        def forward(self, **kwargs):
            self.called = True
            return torch.ones((1, 1, 8))

    base = BertLikeEmbeddings()
    base.eval()
    adapter = ResearchFusedBertEmbeddings(base, trusted_indices=True)
    assert not adapter.training
    adapter.train()
    result = adapter(input_ids=torch.tensor([[0]]))
    assert base.called
    assert adapter.last_dispatch == 'fallback'
    torch.testing.assert_close(result, torch.ones_like(result))


@pytest.mark.skipif(os.environ.get('OPENQUANT_RUN_GPU_RESEARCH') != '1',
                    reason='GPU correctness tests require explicit opt-in and an idle GPU')
def test_cuda_graph_replays_changed_inputs_and_matches_torch_layernorm():
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    words, positions = tiny_packed(rows=7, dimension=17, group=8), tiny_packed(rows=11, dimension=17, group=8)
    words = words.cuda()
    positions = positions.cuda()
    type_weight = torch.randn((2, 17), device='cuda', dtype=torch.float32)
    gamma = torch.randn(17, device='cuda', dtype=torch.float32)
    beta = torch.randn(17, device='cuda', dtype=torch.float32)
    ids = torch.tensor([[2, 1, 4]], device='cuda', dtype=torch.long)
    pos = torch.tensor([[0, 2, 5]], device='cuda', dtype=torch.long)
    types = torch.tensor([[0, 1, 0]], device='cuda', dtype=torch.long)
    expected = torch.nn.functional.layer_norm(
        words(ids) + torch.nn.functional.embedding(types, type_weight) + positions(pos),
        (17,), gamma, beta, 1e-12)
    actual = fused_packed_bert_embeddings(
        ids, pos, types, words, positions, type_weight, gamma, beta,
        trusted_indices=False)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    ids_static = ids.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused_packed_bert_embeddings(
            ids_static, pos, types, words, positions, type_weight, gamma, beta,
            trusted_indices=True)
    ids_static.copy_(torch.tensor([[6, 0, 3]], device='cuda'))
    graph.replay()
    torch.cuda.synchronize()
    expected_changed = torch.nn.functional.layer_norm(
        words(ids_static) + torch.nn.functional.embedding(types, type_weight) + positions(pos),
        (17,), gamma, beta, 1e-12)
    torch.testing.assert_close(captured, expected_changed, rtol=2e-5, atol=2e-5)

    invalid_ids = ids.clone()
    invalid_ids[0, 0] = words.num_embeddings
    with pytest.raises(ValueError, match='input_ids values'):
        fused_packed_bert_embeddings(
            invalid_ids, pos, types, words, positions, type_weight, gamma, beta,
            trusted_indices=False)
    invalid_output = fused_packed_bert_embeddings(
        invalid_ids, pos, types, words, positions, type_weight, gamma, beta,
        trusted_indices=True)
    assert torch.isnan(invalid_output[0, 0]).all().item()
    assert torch.isfinite(invalid_output[0, 1:]).all().item()
    del invalid_output
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    for _ in range(25):
        temporary = fused_packed_bert_embeddings(
            ids, pos, types, words, positions, type_weight, gamma, beta,
            trusted_indices=True)
        del temporary
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated_before
