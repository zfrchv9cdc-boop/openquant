import os
from pathlib import Path
import subprocess
import sys
import pytest

for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
import torch
import numpy as np
from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.research_fused_embedding import fused_packed_embedding, _packed_embedding_kernel
import research_fused_embedding_benchmark as benchmark
from openquant.inference_v07 import PackedInt4Embedding


def test_triton_kernel_in_cpu_interpreter():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1')
    env['PYTHONPATH'] = str(root) + os.pathsep + env.get('PYTHONPATH', '')
    result = subprocess.run([sys.executable, str(root / 'tests' / 'triton_embedding_interpreter_check.py')],
                            cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_count_is_runtime_and_not_specialized():
    count = next(parameter for parameter in _packed_embedding_kernel.params if parameter.name == 'COUNT')
    assert not count.is_constexpr and count.do_not_specialize


@pytest.mark.skipif(os.environ.get('OPENQUANT_RUN_TRITON_AOT') != '1',
                    reason='offline CUDA compiler test requires explicit opt-in')
def test_offline_sm120_compiler_generates_real_binaries(tmp_path):
    import json
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'aot.json'
    result = subprocess.run([sys.executable, str(root / 'research_fused_embedding_aot.py'),
                             '--output', str(output)], cwd=root, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report['status'] == 'offline_cuda_compilation_not_gpu_execution'
    assert len(report['cases']) == 5
    assert all(case['cubin_bytes'] > 0 and case['ptx_bytes'] > 0 for case in report['cases'])
    assert all(case['ptx_declared_target'].startswith('sm_120') for case in report['cases'])
    assert {case['output_type'] for case in report['cases']} == {'fp16', 'fp32'}


@pytest.mark.parametrize('ids,packed,scales,dim,group', [
    (torch.tensor([1.]), torch.zeros((2, 2), dtype=torch.uint8), torch.ones((2, 1)), 4, 4),
    (torch.tensor([1]), torch.zeros((2, 2)), torch.ones((2, 1)), 4, 4),
    (torch.tensor([1]), torch.zeros((2, 2), dtype=torch.uint8), torch.ones((2, 1)), 4, 3),
    (torch.tensor([1]), torch.zeros((2, 2), dtype=torch.uint8), torch.ones((2, 1)), 4, 4),
])
def test_rejects_bad_or_non_cuda_inputs(ids, packed, scales, dim, group):
    with pytest.raises(ValueError):
        fused_packed_embedding(ids, packed, scales, dim, group)


def test_rejects_unsupported_output_dtype_before_device_work():
    with pytest.raises(ValueError, match='output_dtype'):
        fused_packed_embedding(torch.tensor([0]), torch.zeros((2, 2), dtype=torch.uint8),
                               torch.ones((2, 1)), 4, 4, output_dtype=torch.float64)


def test_experimental_adapter_preserves_weights_and_uses_trusted_mode(monkeypatch):
    q = quantize_int4_groupwise(np.arange(12, dtype=np.float32).reshape(3, 4), 2)
    original = PackedInt4Embedding(torch.nn.Embedding(3, 4), q.data, q.scales, q.shape, 2)
    ids = torch.tensor([[2, 0]])
    observed = {}

    def fake_decode(token_ids, packed, scales, dimension, group, *, trusted_indices):
        observed.update(packed=packed, scales=scales, trusted=trusted_indices)
        return original(token_ids)

    monkeypatch.setattr(benchmark, 'fused_packed_embedding', fake_decode)
    adapter = benchmark.ResearchFusedEmbedding(original)
    torch.testing.assert_close(adapter(ids), original(ids))
    assert observed['packed'] is original.packed
    assert observed['scales'] is original.scales
    assert observed['trusted'] is True


def test_replacement_inventory_fails_before_mutation():
    model = torch.nn.Module()
    model.embeddings = torch.nn.Module()
    q = quantize_int4_groupwise(np.arange(12, dtype=np.float32).reshape(3, 4), 2)
    original = PackedInt4Embedding(torch.nn.Embedding(3, 4), q.data, q.scales, q.shape, 2)
    model.embeddings.word_embeddings = original
    with pytest.raises(ValueError, match='inventory'):
        benchmark.replace_embeddings(model)
    assert model.embeddings.word_embeddings is original


def test_graph_screen_requires_all_shapes_and_negative_interval():
    def row(shape, ratio, upper):
        capture = lambda value: {'status': 'captured', 'median_ms': value,
                                 'replay_validation': {'status': 'passed'}}
        return {'shape': shape, 'cuda_graph': {'openquant': capture(1.0),
                                                'fused_embedding': capture(ratio)},
                'graph_delta_vs_openquant': {'fused_embedding': {'paired_median_bootstrap_95pct_ms': [-.2, upper]}}}
    rows = [row([1, 16], .89, -.01), row([4, 32], 1.0, .1), row([8, 64], 1.03, .1)]
    assert benchmark.evaluate_screen(rows)['status'] == 'pass'
    assert benchmark.evaluate_screen(rows[:2])['status'] == 'inconclusive'
    rows[0]['graph_delta_vs_openquant']['fused_embedding']['paired_median_bootstrap_95pct_ms'][1] = .01
    assert benchmark.evaluate_screen(rows)['status'] == 'fail'
    rows[1]['cuda_graph']['fused_embedding']['status'] = 'capture_failed'
    assert benchmark.evaluate_screen(rows)['status'] == 'inconclusive'


@pytest.mark.skipif(os.environ.get('OPENQUANT_RUN_GPU_RESEARCH') != '1',
                    reason='GPU research tests require explicit opt-in and an idle GPU')
@pytest.mark.parametrize('dimension,group', [(1, 2), (7, 4), (17, 8), (384, 32)])
def test_cuda_matches_reference_and_rejects_invalid(dimension, group):
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    rng = np.random.default_rng(dimension)
    weights = rng.normal(size=(5, dimension)).astype(np.float32)
    weights[0] = 0
    q = quantize_int4_groupwise(weights, group)
    padded = ((dimension + group - 1) // group) * group
    packed = torch.from_numpy(q.data.reshape(5, padded // 2).copy()).cuda()
    scales = torch.from_numpy(q.scales.copy()).cuda()
    ids = torch.tensor([[4, 0, 2], [1, 2, 1]], device='cuda', dtype=torch.int64)
    expected = dequantize_int4_groupwise(q)[ids.cpu().numpy()]
    for trusted in (False, True):
        for dtype in (torch.float32, torch.float16):
            result = fused_packed_embedding(ids, packed, scales, dimension, group,
                                            trusted_indices=trusted, output_dtype=dtype)
            np.testing.assert_array_equal(result.cpu().numpy(), expected.astype(result.cpu().numpy().dtype))
    invalid = torch.tensor([-1, 5], device='cuda')
    with pytest.raises(ValueError, match='out of range'):
        fused_packed_embedding(invalid, packed, scales, dimension, group)
    assert torch.isnan(fused_packed_embedding(invalid, packed, scales, dimension, group,
                                             trusted_indices=True)).all().item()


@pytest.mark.skipif(os.environ.get('OPENQUANT_RUN_GPU_RESEARCH') != '1',
                    reason='GPU research tests require explicit opt-in and an idle GPU')
@pytest.mark.parametrize('output_dtype', [torch.float16, torch.float32])
def test_cuda_graph_replays_changed_tokens_and_memory_stabilizes(output_dtype):
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    q = quantize_int4_groupwise(np.arange(64, dtype=np.float32).reshape(4, 16), 8)
    packed = torch.from_numpy(q.data.reshape(4, 8).copy()).cuda()
    scales = torch.from_numpy(q.scales.copy()).cuda()
    ids = torch.tensor([0, 1, 2], dtype=torch.int64, device='cuda')
    for _ in range(3):
        fused_packed_embedding(ids, packed, scales, 16, 8, trusted_indices=True, output_dtype=output_dtype)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fused_packed_embedding(ids, packed, scales, 16, 8, trusted_indices=True, output_dtype=output_dtype)
    ids.copy_(torch.tensor([3, 2, 1], device='cuda'))
    graph.replay()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(result.cpu().numpy(), dequantize_int4_groupwise(q)[[3, 2, 1]].astype(result.cpu().numpy().dtype))
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(20):
        temporary = fused_packed_embedding(ids, packed, scales, 16, 8, trusted_indices=True, output_dtype=output_dtype)
        del temporary
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before
