import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

for dependency in ("torch", "triton", "transformers", "safetensors"):
    pytest.importorskip(dependency)

import torch
from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Embedding, load_packed_model
from openquant.research_fused_bert_embeddings import (
    FusedPackedBertEmbeddings,
    _ids,
    fused_packed_bert_embeddings,
    replace_packed_bert_embeddings,
)


def tiny_embedding_source():
    module = torch.nn.Module()
    qe = quantize_int4_groupwise(np.arange(15, dtype=np.float32).reshape(5, 3), 2)
    qp = quantize_int4_groupwise(np.arange(9, dtype=np.float32).reshape(3, 3), 2)
    module.word_embeddings = PackedInt4Embedding(torch.nn.Embedding(5, 3), qe.data, qe.scales, qe.shape, 2)
    module.position_embeddings = PackedInt4Embedding(torch.nn.Embedding(3, 3), qp.data, qp.scales, qp.shape, 2)
    module.token_type_embeddings = torch.nn.Embedding(2, 3)
    module.LayerNorm = torch.nn.LayerNorm(3, eps=1e-12)
    module.dropout = torch.nn.Dropout(0.1)
    module.position_embedding_type = "absolute"
    module.register_buffer("position_ids", torch.arange(3).view(1, 3), persistent=False)
    module.register_buffer("token_type_ids", torch.zeros((1, 3), dtype=torch.long), persistent=False)
    return module


def test_cpu_interpreter_matches_layernorm_expression():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="-1")
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(root / "tests" / "triton_fused_bert_embeddings_interpreter_check.py")],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cpu_api_rejects_before_cuda_work():
    source = tiny_embedding_source()
    ids = torch.tensor([[0, 1, 2]])
    with pytest.raises(ValueError, match="contiguous CUDA"):
        fused_packed_bert_embeddings(
            ids, torch.arange(3), torch.zeros(3, dtype=torch.long),
            source.word_embeddings, source.position_embeddings,
            source.token_type_embeddings.weight, source.LayerNorm.weight,
            source.LayerNorm.bias,
        )


def test_position_and_type_id_helpers_reject_other_devices_before_launch():
    cpu_ids = torch.tensor([0, 1, 2], dtype=torch.long)
    with pytest.raises(ValueError, match="share the input device"):
        _ids(cpu_ids, "position_ids", 1, 3, 3, device=torch.device("cuda:0"), validate=False)


def test_adapter_requires_inference_and_absolute_positions():
    source = tiny_embedding_source()
    adapter = FusedPackedBertEmbeddings(source)
    adapter.train()
    with pytest.raises(ValueError, match="inference-only"):
        adapter(torch.tensor([[0, 1, 2]]))
    source.position_embedding_type = "relative_key"
    with pytest.raises(ValueError, match="absolute"):
        FusedPackedBertEmbeddings(source)


def test_replacement_requires_embeddings_module():
    with pytest.raises(ValueError, match="embeddings"):
        replace_packed_bert_embeddings(torch.nn.Linear(3, 3))


@pytest.mark.skipif(os.environ.get("OPENQUANT_RUN_GPU_RESEARCH") != "1",
                    reason="GPU correctness test requires explicit opt-in")
def test_real_minilm_fused_embedding_matches_reference_and_graph_replay():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    original, counts = load_packed_model("models/minilm/minilm_int4_g32.safetensors")
    assert counts == {"linear": 37, "embedding": 2}
    candidate = FusedPackedBertEmbeddings(original.embeddings).eval().cuda()
    reference = original.embeddings.cuda().eval()
    ids = torch.tensor([[0, 1, 2, 3], [4, 3, 2, 1]], dtype=torch.long, device="cuda")
    position = torch.arange(4, dtype=torch.long, device="cuda")
    types = torch.tensor([0, 1, 0, 1], dtype=torch.long, device="cuda")
    expected = reference(ids, position_ids=position, token_type_ids=types)
    actual = candidate(ids, position_ids=position, token_type_ids=types)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
    graph = torch.cuda.CUDAGraph()
    for _ in range(3):
        candidate(ids, position_ids=position, token_type_ids=types)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = candidate(ids, position_ids=position, token_type_ids=types)
    ids.copy_(torch.tensor([[4, 2, 1, 0], [1, 2, 3, 4]], device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    expected_changed = reference(ids, position_ids=position, token_type_ids=types)
    torch.testing.assert_close(captured, expected_changed, rtol=3e-4, atol=3e-4)


@pytest.mark.skipif(os.environ.get("OPENQUANT_RUN_GPU_RESEARCH") != "1",
                    reason="GPU edge-case test requires explicit opt-in")
def test_gpu_odd_dimension_and_invalid_word_position_type_indices():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = tiny_embedding_source().eval().cuda()
    candidate = FusedPackedBertEmbeddings(source).eval()
    ids = torch.tensor([[0, 1, 4], [3, 2, 1]], dtype=torch.long, device="cuda")
    positions = torch.tensor([0, 1, 2], dtype=torch.long, device="cuda")
    types = torch.tensor([0, 1, 0], dtype=torch.long, device="cuda")

    actual = candidate(ids, position_ids=positions, token_type_ids=types)
    word = source.word_embeddings(ids)
    position = source.position_embeddings(positions).unsqueeze(0).expand(ids.shape[0], -1, -1)
    token_types = torch.nn.functional.embedding(
        types, source.token_type_embeddings.weight).unsqueeze(0).expand(ids.shape[0], -1, -1)
    expected = source.LayerNorm((word + token_types) + position)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)

    invalid_words = ids.clone()
    invalid_words[0, 0] = candidate.word_embeddings.num_embeddings
    output = candidate(invalid_words, position_ids=positions, token_type_ids=types)
    assert torch.isnan(output[0, 0]).all()
    assert torch.isfinite(output[0, 1:]).all()
    assert torch.isfinite(output[1]).all()

    invalid_positions = positions.clone()
    invalid_positions[1] = candidate.position_embeddings.num_embeddings
    output = candidate(ids, position_ids=invalid_positions, token_type_ids=types)
    assert torch.isnan(output[:, 1]).all()
    assert torch.isfinite(output[:, [0, 2]]).all()

    invalid_types = types.clone()
    invalid_types[1] = source.token_type_embeddings.num_embeddings
    output = candidate(ids, position_ids=positions, token_type_ids=invalid_types)
    assert torch.isnan(output[:, 1]).all()
    assert torch.isfinite(output[:, [0, 2]]).all()
