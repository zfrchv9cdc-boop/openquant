"""Experimental INT4 packed GEMM with FP32 bias fused into the output store."""

import torch
import triton
import triton.language as tl


@triton.jit
def _packed_int4_bias_kernel(
    X, Q, S, B, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUP: tl.constexpr,
    XSM: tl.constexpr,
    XSK: tl.constexpr,
    BS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets_k = tl.arange(0, BK)
    offsets_byte = tl.arange(0, BK // 2)
    acc = tl.full((BM, BN), 0, tl.float32)

    for block in range(tl.cdiv(K, BK)):
        k = block * BK + offsets_k
        pair_k = block * BK + 2 * offsets_byte

        x = tl.load(
            X + m[:, None] * XSM + k[None, :] * XSK,
            mask=(m[:, None] < M) & (k[None, :] < K),
            other=0,
        )
        packed = tl.load(
            Q + n[:, None] * (KP // 2) + pair_k[None, :] // 2,
            mask=(n[:, None] < N) & (pair_k[None, :] < K),
            other=0,
        ).to(tl.int32)
        low = packed & 15
        high = (packed >> 4) & 15
        low = tl.where(low < 8, low, low - 16)
        high = tl.where(high < 8, high, high - 16)
        integers = tl.interleave(low, high)

        scale = tl.load(
            S + n[:, None] * (KP // GROUP) + pair_k[None, :] // GROUP,
            mask=(n[:, None] < N) & (pair_k[None, :] < K),
            other=0,
        )
        repeated_scale = tl.interleave(scale, scale)
        weights = (integers.to(tl.float32) * repeated_scale).to(tl.float16)
        acc = tl.dot(x, tl.trans(weights), acc)

    if HAS_BIAS:
        bias = tl.load(B + n * BS, mask=n < N, other=0)
        acc += bias[None, :]

    tl.store(Y + m[:, None] * N + n[None, :], acc,
             mask=(m[:, None] < M) & (n[None, :] < N))


def int4_linear_fused_bias(
    x,
    packed,
    scales,
    out_features,
    group_size,
    bias=None,
    *,
    block_m=64,
    block_n=64,
    block_k=64,
    num_warps=4,
):
    """Run packed groupwise INT4 GEMM and optional FP32 bias in one Triton launch.

    Activations may be noncontiguous; packed weights and scales must be contiguous.
    Returns FP32 output to match the existing INT4 kernel before its bias addition.
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2D tensor")
    if x.dtype != torch.float16:
        raise ValueError("x must have dtype float16")
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("packed must be a uint8 tensor")
    if not isinstance(scales, torch.Tensor) or scales.dtype != torch.float32:
        raise ValueError("scales must be a float32 tensor")

    for name, value, minimum in (
        ("block_m", block_m, 16),
        ("block_n", block_n, 16),
        ("block_k", block_k, 32),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        if value & (value - 1):
            raise ValueError(f"{name} must be a power of two")

    if not x.is_cuda or not packed.is_cuda or not scales.is_cuda:
        raise ValueError("x, packed and scales must be CUDA tensors")
    if x.device != packed.device or x.device != scales.device:
        raise ValueError("all inputs must use the same CUDA device")
    if not packed.is_contiguous() or not scales.is_contiguous():
        raise ValueError("packed weights and scales must be contiguous")
    if not isinstance(out_features, int) or isinstance(out_features, bool) or out_features < 1:
        raise ValueError("out_features must be a positive integer")
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 2 or group_size % 2:
        raise ValueError("group_size must be an even integer >= 2")
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")

    m, k = x.shape
    n = out_features
    if min(m, n, k) < 1:
        raise ValueError("matrix dimensions must be positive")
    kp = triton.cdiv(k, group_size) * group_size
    if packed.ndim != 1 or packed.numel() != n * kp // 2:
        raise ValueError("incorrect packed weight size")
    if scales.shape != (n, kp // group_size):
        raise ValueError("incorrect scales shape")
    if bias is None:
        bias_ptr = scales
        bias_stride = 0
        has_bias = False
    else:
        if not isinstance(bias, torch.Tensor) or bias.dtype != torch.float32 or bias.ndim != 1:
            raise ValueError("bias must be a 1D float32 tensor")
        if bias.shape != (n,):
            raise ValueError("bias length must equal out_features")
        if not bias.is_cuda or bias.device != x.device:
            raise ValueError("bias must use the same CUDA device")
        bias_ptr = bias
        bias_stride = bias.stride(0)
        has_bias = True

    output = torch.empty((m, n), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _packed_int4_bias_kernel[grid](
        x, packed, scales, bias_ptr, output,
        m, n, k, kp, group_size, x.stride(0), x.stride(1), bias_stride,
        has_bias, block_m, block_n, block_k, num_warps=num_warps,
    )
    return output
