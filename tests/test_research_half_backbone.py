import os
import pytest
for dependency in ('torch', 'triton', 'transformers', 'safetensors', 'datasets', 'scipy'):
    pytest.importorskip(dependency)

import numpy as np
import torch
from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Embedding, PackedInt4Linear
import openquant.research_half_backbone as half_module
from openquant.research_half_backbone import (FusedHalfPackedEmbedding, HalfOutputPackedEmbedding,
                                              fuse_half_embeddings, half_backbone_copy)
from research_half_backbone_cpu import CpuEmulatedInt4Linear
from research_half_backbone_gpu import half_screen


def tiny_model():
    model = torch.nn.Module()
    qe = quantize_int4_groupwise(np.array([[0., .125, 1.], [-1., .35, .19]], np.float32), 2)
    ql = quantize_int4_groupwise(np.array([[.1, .2, .7], [-.5, 0., .3]], np.float32), 2)
    model.embed = PackedInt4Embedding(torch.nn.Embedding(2, 3), qe.data, qe.scales, qe.shape, 2)
    model.linear = PackedInt4Linear(torch.nn.Linear(3, 2), ql.data, ql.scales, ql.shape, 2)
    model.norm = torch.nn.LayerNorm(3)
    return model


def test_copy_preserves_codes_scales_biases_and_source():
    original = tiny_model()
    result, inventory = half_backbone_copy(original)
    assert isinstance(result.embed, HalfOutputPackedEmbedding)
    assert result.norm.weight.dtype == torch.float16
    assert original.norm.weight.dtype == torch.float32
    assert result.embed.base.scales.dtype == result.linear.scales.dtype == torch.float32
    assert result.linear.bias.dtype == torch.float32
    assert torch.equal(result.embed.base.packed, original.embed.packed)
    assert torch.equal(result.embed.base.scales, original.embed.scales)
    assert torch.equal(result.linear.scales, original.linear.scales)
    assert torch.equal(result.linear.bias, original.linear.bias)
    assert result.linear.scales.data_ptr() != original.linear.scales.data_ptr()
    ids = torch.tensor([[1, 0, 1]])
    assert result.embed(ids).dtype == torch.float16
    torch.testing.assert_close(result.embed(ids), original.embed(ids).half(), rtol=0, atol=0)
    assert inventory['packed_linear_count'] == 1 and inventory['packed_embedding_count'] == 1


def test_rejects_unpacked_or_non_fp32_scales():
    with pytest.raises(ValueError, match='packed embedding'):
        half_backbone_copy(torch.nn.Sequential(torch.nn.Linear(3, 3)))
    model = tiny_model()
    model.linear.scales = model.linear.scales.half()
    with pytest.raises(ValueError, match='scales'):
        half_backbone_copy(model)


def test_fused_half_embedding_is_independently_switchable(monkeypatch):
    candidate, _ = half_backbone_copy(tiny_model())
    original = candidate.embed
    ids = torch.tensor([[1, 0]])
    expected = original(ids)
    seen = {}

    def fake_decode(indices, packed, scales, dimension, group, *, trusted_indices, output_dtype):
        seen.update(packed=packed, scales=scales, trust=trusted_indices, dtype=output_dtype)
        return original.base(indices).to(output_dtype)

    monkeypatch.setattr(half_module, 'fused_packed_embedding', fake_decode)
    assert fuse_half_embeddings(candidate, trusted_indices=True) == ['embed']
    assert isinstance(candidate.embed, FusedHalfPackedEmbedding)
    torch.testing.assert_close(candidate.embed(ids), expected, rtol=0, atol=0)
    assert seen['packed'] is original.base.packed and seen['scales'] is original.base.scales
    assert seen['trust'] is True and seen['dtype'] == torch.float16
    with pytest.raises(ValueError):
        fuse_half_embeddings(candidate, trusted_indices='yes')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_emulated_linear_uses_fp16_operands_and_preserves_output_dtype(dtype):
    model = tiny_model()
    emulated = CpuEmulatedInt4Linear(model.linear)
    inputs = torch.tensor([[.18, -.72, .45], [0., .19, 1.]], dtype=dtype)
    actual = emulated(inputs)
    expected = torch.nn.functional.linear(inputs.half().float(), emulated.weight32, emulated.bias32).to(dtype)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match='dimension'):
        emulated(torch.ones((1, 4), dtype=dtype))


def test_gpu_screen_cannot_pass_without_full_frozen_evidence():
    protocol = {'pairs': 256, 'seed': 171, 'batch': 8, 'max_length': 64, 'draws': 2000,
                'repeats': 40, 'include_fused_embedding': False}
    quality = {'spearman_delta_component_bootstrap_95pct': [-.005, .003]}
    assert half_screen([], quality, protocol)['status'] == 'inconclusive'
    assert half_screen([], quality, {**protocol, 'pairs': 3})['status'] == 'inconclusive'
    assert half_screen([], quality, {**protocol, 'include_fused_embedding': True})['status'] == 'inconclusive'
    assert half_screen([], {'spearman_delta_component_bootstrap_95pct': [float('nan'), 0.]}, protocol)['status'] == 'inconclusive'

    def row(shape, ratio, upper):
        capture = lambda median: {'status': 'captured', 'median_ms': median,
                                   'replay_validation': {'status': 'passed'}}
        return {'shape': shape, 'cuda_graph': {'openquant': capture(1.), 'half_backbone': capture(ratio),
                                                'fp16': capture(.9)},
                'graph_delta_vs_openquant': {'half_backbone': {'paired_median_bootstrap_95pct_ms': [-.2, upper]}}}
    rows = [row([1, 16], .89, -.01), row([4, 32], 1., .1), row([8, 64], 1.03, .1)]
    assert half_screen(rows, quality, protocol)['status'] == 'pass'
    assert half_screen(rows, {'spearman_delta_component_bootstrap_95pct': [-.02, .01]}, protocol)['status'] == 'fail'
    rows[0]['cuda_graph']['fp16']['status'] = 'capture_failed'
    assert half_screen(rows, quality, protocol)['status'] == 'inconclusive'


@pytest.mark.skipif(os.environ.get('OPENQUANT_RUN_GPU_RESEARCH') != '1',
                    reason='GPU research tests require explicit opt-in and an idle GPU')
def test_half_packed_layer_cuda_matches_cpu_emulation_and_graph():
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    original = tiny_model()
    candidate, _ = half_backbone_copy(original)
    reference = CpuEmulatedInt4Linear(candidate.linear)
    inputs = torch.tensor([[.18, -.72, .45], [0., .19, 1.]], dtype=torch.float16)
    expected = reference(inputs)
    candidate.cuda()
    cuda_inputs = inputs.cuda()
    for _ in range(3):
        candidate.linear(cuda_inputs)
    torch.cuda.synchronize()
    actual = candidate.linear(cuda_inputs)
    torch.testing.assert_close(actual.cpu(), expected, rtol=.005, atol=.005)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = candidate.linear(cuda_inputs)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured.cpu(), actual.cpu(), rtol=0, atol=0)
