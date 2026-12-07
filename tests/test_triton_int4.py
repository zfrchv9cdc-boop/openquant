import numpy as np
import pytest
import torch

from openquant.groupwise import (
    quantize_int4_groupwise,
    dequantize_int4_groupwise,
)
from openquant.triton_int4 import int4_linear


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required",
)
@pytest.mark.parametrize("shape", [
    (3, 7, 65, 16),
    (16, 32, 128, 32),
    (33, 55, 79, 16),
])
def test_fused_int4(shape):
    batch, rows, cols, group = shape

    rng = np.random.default_rng(42)

    w = rng.normal(
        size=(rows, cols)
    ).astype(np.float32)

    x = rng.normal(
        size=(batch, cols)
    ).astype(np.float32)

    q = quantize_int4_groupwise(w, group)

    x_gpu = torch.from_numpy(x).cuda().half()

    data = torch.from_numpy(q.data).cuda()
    scales = torch.from_numpy(q.scales).cuda()

    result = int4_linear(
        x_gpu, data, scales, rows, group
    )

    reconstructed = torch.from_numpy(
        dequantize_int4_groupwise(q)
    ).cuda().half()

    reference = (
        x_gpu @ reconstructed.T
    ).float()

    assert result.shape == reference.shape
    assert torch.isfinite(result).all()

    torch.testing.assert_close(
        result,
        reference,
        rtol=0.02,
        atol=0.02,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("algorithm", ["legacy", "gemv", "packed", "batched"])
def test_fused_bias_and_output_store_odd_dimensions(algorithm):
    rng = np.random.default_rng(77)
    n, k, group, m = 7, 65, 16, 3
    w = rng.normal(size=(n, k)).astype(np.float32)
    x = torch.from_numpy(rng.normal(size=(m, k)).astype(np.float32)).cuda().half()
    bias = torch.from_numpy(rng.normal(size=n).astype(np.float32)).cuda()
    q = quantize_int4_groupwise(w, group)
    packed = torch.from_numpy(q.data.copy()).cuda()
    scales = torch.from_numpy(q.scales.copy()).cuda()

    baseline = int4_linear(x.contiguous(), packed, scales, n, group,
                           algorithm=algorithm) + bias
    fused = int4_linear(x.contiguous(), packed, scales, n, group,
                        algorithm=algorithm, bias=bias)
    fused_half = int4_linear(x.contiguous(), packed, scales, n, group,
                             algorithm=algorithm, bias=bias,
                             output_dtype=torch.float16)
    fused_from_fp32 = int4_linear(x.float().contiguous(), packed, scales, n, group,
                                  algorithm=algorithm, bias=bias)

    assert fused.shape == (m, n)
    assert fused.dtype == torch.float32
    assert fused_half.dtype == torch.float16
    torch.testing.assert_close(fused, baseline, rtol=0, atol=1e-6)
    torch.testing.assert_close(fused_from_fp32, baseline, rtol=0, atol=1e-6)
    torch.testing.assert_close(fused_half.float(), baseline.half().float(), rtol=0, atol=0)
