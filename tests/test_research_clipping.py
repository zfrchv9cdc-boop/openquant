import numpy as np
import pytest
from openquant.groupwise import dequantize_int4_groupwise, quantize_int4_groupwise
from openquant.research_clipping import quantize_clipped


@pytest.mark.parametrize("shape,group", [((3, 7), 4), ((1, 1), 2), ((4, 32), 16)])
def test_same_format_and_proxy_no_worse(shape, group):
    rng = np.random.default_rng(9)
    w = rng.normal(size=shape).astype(np.float32)
    imp = rng.uniform(.1, 2, shape[1]).astype(np.float32)
    base = quantize_int4_groupwise(w, group)
    new = quantize_clipped(w, imp, group)
    assert new.data.nbytes == base.data.nbytes
    assert new.scales.nbytes == base.scales.nbytes
    err = lambda q: np.sum((w - dequantize_int4_groupwise(q)) ** 2 * imp)
    assert err(new) <= err(base) + 1e-6


def test_zero_and_one_ratio_matches_baseline():
    w = np.array([[0., 0., 1., -2., 5.]], dtype=np.float32)
    a = quantize_int4_groupwise(w, 4)
    b = quantize_clipped(w, np.ones(5), 4, ratios=(1.,))
    np.testing.assert_array_equal(a.data, b.data)
    np.testing.assert_array_equal(a.scales, b.scales)


@pytest.mark.parametrize("imp,group", [(np.ones(2), 4), (np.array([1., -1., 2.]), 4), (np.ones(3), 3)])
def test_rejects_bad_inputs(imp, group):
    with pytest.raises(ValueError):
        quantize_clipped(np.ones((2, 3)), imp, group)


@pytest.mark.skipif(__import__('importlib').util.find_spec('torch') is None, reason='torch missing')
def test_cuda_existing_kernel_matches_clipped_decode():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    for dependency in ('triton', 'transformers', 'safetensors'):
        pytest.importorskip(dependency)
    from openquant.inference_v07 import PackedInt4Linear
    w = np.random.default_rng(1).normal(size=(17, 65)).astype(np.float32)
    q = quantize_clipped(w, np.linspace(.1, 2, 65), 16)
    original = torch.nn.Linear(65, 17, bias=False)
    module = PackedInt4Linear(original, q.data, q.scales, q.shape, 16).cuda()
    x = torch.randn(2, 65, device='cuda')
    expected = (x.half() @ torch.from_numpy(dequantize_int4_groupwise(q).copy()).cuda().half().T).float()
    torch.testing.assert_close(module(x), expected, rtol=.02, atol=.02)
