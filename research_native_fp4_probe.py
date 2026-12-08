"""Compile and check one MXFP4 scaled-dot tile on the local Blackwell GPU.

This is a kernel capability probe only. It does not measure model quality or
promote FP4 as a supported OpenQuant execution mode.
"""
import json
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from triton.tools.mxfp import MXFP4Tensor


@triton.jit
def _fp4_tile(X, W, S, BIAS, Y,
              M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
              HAS_BIAS: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    kb = tl.arange(0, BK // 2)
    ks = tl.arange(0, BK // 32)
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)

    for tile in range(tl.cdiv(K, BK)):
        k_full = tile * BK + k
        k_byte = tile * (BK // 2) + kb
        k_scale = tile * (BK // 32) + ks
        x = tl.load(
            X + m[:, None] * K + k_full[None, :],
            mask=(m[:, None] < M) & (k_full[None, :] < K),
            other=0.0,
        ).to(tl.float16)
        w = tl.load(
            W + n[:, None] * (K // 2) + k_byte[None, :],
            mask=(n[:, None] < N) & (k_byte[None, :] < K // 2),
            other=0,
        )
        scale = tl.load(
            S + n[:, None] * (K // 32) + k_scale[None, :],
            mask=(n[:, None] < N) & (k_scale[None, :] < K // 32),
            other=127,
        )
        accumulator = tl.dot_scaled(
            x, None, "fp16", tl.trans(w), scale, "e2m1",
            accumulator, fast_math=True,
        )

    if HAS_BIAS:
        bias = tl.load(BIAS + n, mask=n < N, other=0).to(tl.float32)
        accumulator += bias[None, :]

    tl.store(
        Y + m[:, None] * N + n[None, :],
        accumulator,
        mask=(m[:, None] < M) & (n[None, :] < N),
    )


@dataclass(frozen=True)
class MXFP4Weights:
    data: np.ndarray
    scales_e8m0: np.ndarray
    shape: tuple
    padded_k: int
    group_size: int = 32


_FP4_MAGNITUDES = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                             dtype=np.float32)


def quantize_mxfp4_groupwise(weights, group_size=32):
    """Quantize each K group to OCP MXFP4 E2M1 with E8M0 scales."""
    if group_size != 32:
        raise ValueError("MXFP4 group size is fixed at 32 elements")
    values = np.asarray(weights, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError("weights must be a nonempty 2D matrix")
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite")

    rows, cols = map(int, values.shape)
    padded_k = triton.cdiv(cols, group_size) * group_size
    padded = np.zeros((rows, padded_k), dtype=np.float32)
    padded[:, :cols] = values
    groups = padded.reshape(rows, padded_k // group_size, group_size)
    maximum = np.max(np.abs(groups), axis=2)
    exponent = np.zeros(maximum.shape, dtype=np.int16)
    nonzero = maximum > 0
    exponent[nonzero] = np.ceil(
        np.log2(maximum[nonzero].astype(np.float64) / 6.0)
    ).astype(np.int16)
    exponent = np.clip(exponent, -126, 127)
    scale = np.exp2(exponent.astype(np.float32))
    normalized = groups / scale[:, :, None]
    distance = np.abs(np.abs(normalized)[..., None] - _FP4_MAGNITUDES)
    # E2M1's even mantissa encodings win exact halfway cases.
    distance[..., ::2] -= np.float32(1e-6)
    magnitude_code = np.argmin(distance, axis=-1).astype(np.uint8)
    sign = np.signbit(groups).astype(np.uint8)
    codes = magnitude_code | (sign << 3)
    pairs = codes.reshape(rows, padded_k // 2, 2)
    packed = np.ascontiguousarray(pairs[:, :, 0] | (pairs[:, :, 1] << 4))
    scales = np.ascontiguousarray((exponent + 127).astype(np.uint8))
    return MXFP4Weights(packed, scales, (rows, cols), padded_k, group_size)


def dequantize_mxfp4_groupwise(weights):
    if not isinstance(weights, MXFP4Weights):
        raise TypeError("weights must be an MXFP4Weights instance")
    rows, cols = weights.shape
    packed = weights.data
    codes = np.empty((rows, weights.padded_k), dtype=np.uint8)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    magnitude = _FP4_MAGNITUDES[codes & 7]
    signed = np.where((codes & 8) != 0, -magnitude, magnitude)
    scale = np.exp2(weights.scales_e8m0.astype(np.float32) - 127.0)
    dense = signed * np.repeat(scale, weights.group_size, axis=1)
    return np.ascontiguousarray(dense[:, :cols], dtype=np.float32)


def mxfp4_linear(x, weights, *, bias=None, block_m=128,
                 block_n=128, block_k=256):
    """Experimental MXFP4 linear; expects packed FP4 weights on the same GPU."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("input must be a 2D tensor")
    if x.dtype not in (torch.float16, torch.float32) or not x.is_cuda:
        raise ValueError("input must be a CUDA FP16 or FP32 tensor")
    if not isinstance(weights, tuple) or len(weights) != 2:
        raise ValueError("weights must be the (packed, scales_e8m0) tensor pair")
    packed, scales = weights
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("packed FP4 values and E8M0 scales must be uint8")
    if packed.device != x.device or scales.device != x.device:
        raise ValueError("input and FP4 weights must use the same CUDA device")
    if not packed.is_contiguous() or not scales.is_contiguous():
        raise ValueError("packed FP4 values and scales must be contiguous")
    if block_m != 128 or block_n != 128 or block_k not in (64, 128, 256):
        raise ValueError("this probe supports 128x128 tiles with block_k 64, 128, or 256")

    m, input_k = x.shape
    n, packed_k = packed.shape
    padded_k = packed_k * 2
    if input_k > padded_k or padded_k % 32 or scales.shape != (n, padded_k // 32):
        raise ValueError("input, packed weight, or scale dimensions do not match")
    if m < 1 or n < 1:
        raise ValueError("input and output dimensions must be nonempty")
    x16 = x.to(torch.float16).contiguous()
    if input_k < padded_k:
        x16 = torch.nn.functional.pad(x16, (0, padded_k - input_k))
    if bias is not None:
        if (bias.shape != (n,) or bias.device != x.device
                or bias.dtype != torch.float32 or not bias.is_contiguous()):
            raise ValueError("bias must be contiguous FP32 on the input GPU")
        bias_arg = bias
    else:
        bias_arg = torch.empty((n,), device=x.device, dtype=torch.float32)
    output = torch.empty((m, n), device=x.device, dtype=torch.float32)
    _fp4_tile[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        x16, packed, scales, bias_arg, output,
        m, n, padded_k, bias is not None,
        block_m, block_n, block_k, num_warps=4, num_stages=1,
    )
    return output


def run_smoke(m=128, n=128, k=256):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FP4 probe")
    if torch.cuda.get_device_capability(0)[0] < 10:
        raise RuntimeError("MXFP4 scaled Tensor Core probe requires Blackwell or newer")
    if m < 1 or n < 1 or k < 32 or k % 32:
        raise ValueError("probe dimensions must be positive and K divisible by 32")

    torch.manual_seed(4207)
    x = torch.randn((m, k), device="cuda", dtype=torch.float16)
    fp4 = MXFP4Tensor(size=(n, k), device="cuda").random()
    packed = fp4.to_packed_tensor(dim=1).contiguous()
    scales = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
    output = torch.empty((m, n), device="cuda", dtype=torch.float32)
    _fp4_tile[(triton.cdiv(m, 128), triton.cdiv(n, 128))](
        x, packed, scales, torch.empty((n,), device="cuda", dtype=torch.float32),
        output, m, n, k, False, 128, 128, 256,
        num_warps=4,
    )
    torch.cuda.synchronize()

    dense_fp4 = fp4.to(torch.float32)
    reference = x.float() @ dense_fp4.T
    absolute_error = (output - reference).abs()
    if not torch.isfinite(output).all().item():
        raise AssertionError("FP4 kernel produced non-finite outputs")
    torch.testing.assert_close(output, reference, rtol=0.02, atol=0.03)
    return {
        "status": "passed_mxfp4_tile_correctness_probe",
        "scope": "random FP4-coded weight tile; compiler and arithmetic check only",
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "shape_mnk": [m, n, k],
        "max_abs_error": float(absolute_error.max().item()),
        "mean_abs_error": float(absolute_error.mean().item()),
    }


if __name__ == "__main__":
    print(json.dumps(run_smoke(), indent=2))
