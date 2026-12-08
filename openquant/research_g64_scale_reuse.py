"""Experimental G64 INT4 kernel with one scale load per output and K tile.

The kernel keeps OpenQuant's existing packed codes, dequantization rounding,
FP16 dot operands, FP32 accumulation, and bias semantics. It is opt-in research
code and does not change the production kernel dispatch.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

from openquant.inference_v07 import PackedInt4Linear


@triton.jit
def _g64_scale_reuse_gemm(
    X, Q, S, BIAS, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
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
            X + m[:, None] * K + k[None, :],
            mask=(m[:, None] < M) & (k[None, :] < K),
            other=0,
        ).to(tl.float16)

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

        # BK is exactly one G64 group. Load the scale once per output row,
        # then broadcast it across all decoded values in this tile.
        scale = tl.load(
            S + n * (KP // 64) + block,
            mask=(n < N) & (block < KP // 64),
            other=0,
        )
        scale_pairs = tl.broadcast_to(scale[:, None], (BN, BK // 2))
        repeated_scale = tl.interleave(scale_pairs, scale_pairs)
        weights = (integers.to(tl.float32) * repeated_scale).to(tl.float16)
        acc = tl.dot(x, tl.trans(weights), acc)

    if HAS_BIAS:
        bias = tl.load(BIAS + n, mask=n < N, other=0).to(tl.float32)
        acc = acc + bias[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], acc,
             mask=(m[:, None] < M) & (n[None, :] < N))


def g64_scale_reuse_linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    *,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float32,
    block_m: int = 64,
    block_n: int = 64,
    num_warps: int = 4,
) -> torch.Tensor:
    """Run G64 packed INT4 GEMM while reusing each G64 scale within a tile."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a two-dimensional tensor")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("x must be FP16 or FP32")
    if not x.is_cuda or not packed.is_cuda or not scales.is_cuda:
        raise ValueError("x, packed weights, and scales must be on CUDA")
    if not x.is_contiguous() or not packed.is_contiguous() or not scales.is_contiguous():
        raise ValueError("x, packed weights, and scales must be contiguous")
    if packed.dtype != torch.uint8 or scales.dtype != torch.float32:
        raise ValueError("packed weights must be uint8 and scales must be FP32")
    if isinstance(out_features, bool) or not isinstance(out_features, int) or out_features < 1:
        raise ValueError("out_features must be a positive integer")
    if isinstance(block_m, bool) or block_m != 64 or isinstance(block_n, bool) or block_n != 64:
        raise ValueError("the experimental G64 kernel currently requires 64x64 output tiles")
    if isinstance(num_warps, bool) or num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    if output_dtype not in (torch.float16, torch.float32):
        raise ValueError("output_dtype must be FP16 or FP32")

    m, k = x.shape
    n = out_features
    if m < 1 or k < 1:
        raise ValueError("matrix dimensions must be positive")
    kp = triton.cdiv(k, 64) * 64
    if packed.device != x.device or scales.device != x.device:
        raise ValueError("all inputs must use the same CUDA device")
    if packed.numel() != n * kp // 2 or scales.shape != (n, kp // 64):
        raise ValueError("packed weight or G64 scale shape is invalid")
    if bias is not None and (
        bias.device != x.device or bias.dtype != torch.float32
        or bias.shape != (n,) or not bias.is_contiguous()
    ):
        raise ValueError("bias must be contiguous FP32 on CUDA with shape (out_features,)")

    output = torch.empty((m, n), device=x.device, dtype=output_dtype)
    bias_arg = bias if bias is not None else output
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _g64_scale_reuse_gemm[grid](
        x, packed, scales, bias_arg, output,
        m, n, k, kp, bias is not None,
        block_m, block_n, 64,
        num_warps=num_warps,
    )
    return output


class G64ScaleReuseAdapter(nn.Module):
    """Research-only adapter that runs one existing G64 Linear through the kernel."""

    def __init__(self, base: PackedInt4Linear):
        super().__init__()
        if not isinstance(base, PackedInt4Linear) or base.group_size != 64:
            raise ValueError("adapter requires a PackedInt4Linear with group_size=64")
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.base.in_features:
            raise ValueError("Linear input dimension mismatch")
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.base.in_features)
        if self.base.fuse_activation_cast:
            flat = flat.contiguous()
        else:
            flat = flat.to(torch.float16).contiguous()
        output = g64_scale_reuse_linear(
            flat,
            self.base.packed,
            self.base.scales,
            self.base.out_features,
            bias=(self.base.bias.to(torch.float32).contiguous()
                  if self.base.fuse_output and self.base.bias is not None else None),
            output_dtype=(x.dtype if self.base.fuse_output
                          and x.dtype in (torch.float16, torch.float32)
                          else torch.float32),
        )
        if self.base.bias is not None and not self.base.fuse_output:
            output = output + self.base.bias.to(output.dtype)
        return output.reshape(*shape, self.base.out_features).to(x.dtype)


def install_g64_scale_reuse(model: nn.Module) -> list[str]:
    """Wrap every packed G64 Linear in ``model`` and return its module paths."""
    paths = [name for name, module in model.named_modules()
             if name and isinstance(module, PackedInt4Linear) and module.group_size == 64]
    if not paths:
        raise ValueError("model contains no packed G64 Linear modules")
    for name in paths:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, G64ScaleReuseAdapter(getattr(parent, attr)))
    return paths
