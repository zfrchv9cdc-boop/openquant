"""Tests for the isolated native MXFP4 research prototype."""
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from triton.tools.mxfp import MXFP4Tensor

from research_native_fp4_probe import (
    MXFP4Weights,
    dequantize_mxfp4_groupwise,
    mxfp4_linear,
    quantize_mxfp4_groupwise,
)


def unpack_codes(weights):
    codes = np.empty((weights.shape[0], weights.padded_k), dtype=np.uint8)
    codes[:, 0::2] = weights.data & 15
    codes[:, 1::2] = weights.data >> 4
    return codes


def test_mxfp4_handles_odd_dimensions_and_preserves_negative_signs():
    values = np.asarray([
        [-1.0, -0.5, -0.125, -0.0, 0.0],
        [0.125, 0.5, 1.0, 2.0, 4.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)

    packed = quantize_mxfp4_groupwise(values)
    restored = dequantize_mxfp4_groupwise(packed)

    assert isinstance(packed, MXFP4Weights)
    assert packed.shape == values.shape
    assert packed.padded_k == 32
    assert packed.data.shape == (3, 16)
    assert packed.scales_e8m0.shape == (3, 1)
    assert np.isfinite(restored).all()
    assert restored.shape == values.shape
    assert restored[0, 0] < 0
    assert restored[1, 4] > 0
    np.testing.assert_array_equal(restored[2], np.zeros(5, dtype=np.float32))


def test_mxfp4_codes_match_triton_reference_encoding():
    rng = np.random.default_rng(912)
    values = rng.normal(0.0, 0.17, size=(5, 70)).astype(np.float32)
    packed = quantize_mxfp4_groupwise(values)
    padded = np.zeros((values.shape[0], packed.padded_k), dtype=np.float32)
    padded[:, :values.shape[1]] = values
    scale = np.exp2(packed.scales_e8m0.astype(np.float32) - 127.0)
    normalized = padded / np.repeat(scale, packed.group_size, axis=1)
    expected = MXFP4Tensor(data=torch.from_numpy(normalized)).data.numpy()
    np.testing.assert_array_equal(unpack_codes(packed), expected)


def test_mxfp4_zero_groups_use_unit_scale():
    packed = quantize_mxfp4_groupwise(np.zeros((2, 65), dtype=np.float32))
    assert np.all(packed.scales_e8m0 == 127)
    assert np.all(packed.data == 0)
    assert np.all(dequantize_mxfp4_groupwise(packed) == 0)


@pytest.mark.parametrize("values", [
    np.zeros((0, 32), dtype=np.float32),
    np.zeros((2, 0), dtype=np.float32),
    np.asarray([[np.nan, 1.0]], dtype=np.float32),
    np.asarray([[np.inf, 1.0]], dtype=np.float32),
])
def test_mxfp4_rejects_empty_or_nonfinite_weights(values):
    with pytest.raises(ValueError):
        quantize_mxfp4_groupwise(values)


def test_mxfp4_rejects_unsupported_group_size_and_wrong_decode_type():
    with pytest.raises(ValueError, match="fixed at 32"):
        quantize_mxfp4_groupwise(np.ones((2, 32), dtype=np.float32), 16)
    with pytest.raises(TypeError, match="MXFP4Weights"):
        dequantize_mxfp4_groupwise(object())


def test_mxfp4_linear_rejects_bad_tensor_shapes_and_devices():
    x = torch.ones((3, 4), dtype=torch.float16)
    weights = (torch.zeros((2, 2), dtype=torch.uint8),
               torch.full((2, 1), 127, dtype=torch.uint8))
    with pytest.raises(ValueError, match="CUDA"):
        mxfp4_linear(x, weights)


@pytest.mark.skipif(
    os.environ.get("OPENQUANT_RUN_FP4_GPU_TESTS") != "1",
    reason="set OPENQUANT_RUN_FP4_GPU_TESTS=1 to run the explicit GPU correctness check",
)
def test_mxfp4_gpu_odd_shapes_match_dequantized_linear():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 10:
        pytest.skip("Blackwell-class CUDA GPU unavailable")
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)

    rng = np.random.default_rng(117)
    weight = rng.normal(0.0, 0.12, size=(129, 70)).astype(np.float32)
    packed = quantize_mxfp4_groupwise(weight)
    packed_gpu = torch.from_numpy(packed.data).cuda()
    scales_gpu = torch.from_numpy(packed.scales_e8m0).cuda()
    bias = torch.randn(129, device="cuda", dtype=torch.float32)
    x = torch.randn((17, 70), device="cuda", dtype=torch.float16)

    actual = mxfp4_linear(x, (packed_gpu, scales_gpu), bias=bias)
    actual_bk128 = mxfp4_linear(
        x, (packed_gpu, scales_gpu), bias=bias, block_k=128)
    actual_bk64 = mxfp4_linear(
        x, (packed_gpu, scales_gpu), bias=bias, block_k=64)
    dense = torch.from_numpy(dequantize_mxfp4_groupwise(packed)).cuda().half()
    expected = F.linear(x, dense, bias.half()).float()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.03)
    torch.testing.assert_close(actual_bk128, expected, rtol=0.02, atol=0.03)
    torch.testing.assert_close(actual_bk64, expected, rtol=0.02, atol=0.03)
