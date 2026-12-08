"""Research-only activation-weighted sparse residual recovery.

This module deliberately does not modify the stable OpenQuant checkpoint or
inference APIs.  It stores group-64 INT4 weights plus a small number of exact
FP16 residual entries per output row.  The entry count is derived from the
group-32/group-64 scale-byte difference, so the selected arrays have the same
storage budget as group-32 INT4 when the dimensions permit it.
"""

from dataclasses import dataclass

import numpy as np
import torch

from openquant.groupwise import (
    Groupwise4,
    dequantize_int4_groupwise,
    quantize_int4_groupwise,
)

try:
    import triton as _triton
    import triton.language as _tl
except ImportError:  # CPU-only installations can still use the packer/tests.
    _triton = None
    _tl = None


if _triton is not None:
    @_triton.jit
    def _sparse_int4_epilogue_kernel(
        X, Q, S, I, R, B, Y,
        M: _tl.constexpr, N: _tl.constexpr, K: _tl.constexpr,
        KP: _tl.constexpr, GROUP: _tl.constexpr, P: _tl.constexpr,
        HAS_BIAS: _tl.constexpr, BM: _tl.constexpr, BN: _tl.constexpr,
        BK: _tl.constexpr,
    ):
        rows = _tl.program_id(0) * BM + _tl.arange(0, BM)
        cols = _tl.program_id(1) * BN + _tl.arange(0, BN)
        kk = _tl.arange(0, BK)
        acc = _tl.full((BM, BN), 0, _tl.float32)
        for block in range(_tl.cdiv(K, BK)):
            kpos = block * BK + kk
            packed = _tl.load(
                Q + cols[:, None] * (KP // 2) + kpos[None, :] // 2,
                mask=(cols[:, None] < N) & (kpos[None, :] < K), other=0,
            ).to(_tl.int32)
            shift = (kpos[None, :] & 1) * 4
            nibble = (packed >> shift) & 15
            signed = _tl.where(nibble < 8, nibble, nibble - 16)
            scale = _tl.load(
                S + cols[:, None] * (KP // GROUP) + kpos[None, :] // GROUP,
                mask=(cols[:, None] < N) & (kpos[None, :] < K), other=0,
            )
            weight = (signed.to(_tl.float32) * scale).to(_tl.float16)
            activation = _tl.load(
                X + rows[:, None] * K + kpos[None, :],
                mask=(rows[:, None] < M) & (kpos[None, :] < K), other=0,
            )
            acc = _tl.dot(activation, _tl.trans(weight), acc)
        for p in range(P):
            idx = _tl.load(I + cols * P + p, mask=cols < N, other=0).to(_tl.int32)
            residual = _tl.load(R + cols * P + p, mask=cols < N, other=0)
            selected = _tl.load(
                X + rows[:, None] * K + idx[None, :],
                mask=(rows[:, None] < M) & (idx[None, :] < K), other=0,
            )
            acc += selected.to(_tl.float32) * residual.to(_tl.float32)[None, :]
        if HAS_BIAS:
            acc += _tl.load(B + cols, mask=cols < N, other=0)[None, :]
        _tl.store(
            Y + rows[:, None] * N + cols[None, :], acc,
            mask=(rows[:, None] < M) & (cols[None, :] < N),
        )


@dataclass(frozen=True)
class SparseResidual4:
    """Group-64 INT4 weights with exact sparse residual entries."""

    quantized: Groupwise4
    indices: np.ndarray
    values: np.ndarray
    entries_per_row: int

    @property
    def shape(self):
        return self.quantized.shape

    @property
    def group_size(self):
        return self.quantized.group_size

    @property
    def selected_bytes(self):
        return int(
            self.quantized.data.nbytes
            + self.quantized.scales.nbytes
            + self.indices.nbytes
            + self.values.nbytes
        )


def budget_entries(shape, group32=32, group64=64, *, index_bytes=2,
                   value_bytes=2):
    """Return the largest uniform entry count within the group-32 budget.

    Packed INT4 data has the same byte count for both group sizes because the
    padded input width is shared.  Only the FP32 scale arrays differ.  The
    calculation is shape-aware and works for dimensions that are not divisible
    by 64 by using the actual padded group counts.
    """
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                   for v in shape)):
        raise ValueError("shape must be a pair of positive integers")
    if (isinstance(group32, bool) or isinstance(group64, bool)
            or not isinstance(group32, int) or not isinstance(group64, int)
            or group32 < 2 or group64 < 2 or group32 % 2 or group64 % 2
            or group64 <= group32):
        raise ValueError("group sizes must be even integers with group64 > group32")
    if (isinstance(index_bytes, bool) or not isinstance(index_bytes, int)
            or index_bytes < 1 or isinstance(value_bytes, bool)
            or not isinstance(value_bytes, int) or value_bytes < 1):
        raise ValueError("index_bytes and value_bytes must be positive integers")
    rows, cols = shape
    padded32 = ((cols + group32 - 1) // group32) * group32
    padded64 = ((cols + group64 - 1) // group64) * group64
    groups32 = padded32 // group32
    groups64 = padded64 // group64
    # The packed payload is equal only when both padded widths match.  If they
    # differ, account for the extra payload bytes before selecting entries.
    data32 = rows * padded32 // 2
    data64 = rows * padded64 // 2
    budget = data32 + rows * groups32 * 4
    g64 = data64 + rows * groups64 * 4
    per_entry = index_bytes + value_bytes
    return max(0, (budget - g64) // (rows * per_entry))


def _validate_importance(importance, cols):
    values = np.asarray(importance, dtype=np.float32)
    if values.shape != (cols,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("importance must be a finite nonnegative vector matching input width")
    return values


def pack_sparse_residual(weights, *, group_size=64, entries=None,
                         importance=None, group32=32):
    """Pack weights and deterministic activation-weighted residual entries.

    Selection maximizes ``importance[k] * residual[row, k]**2``.  Stable
    descending sorting makes ties choose the lowest input-column index.
    """
    array = np.asarray(weights, dtype=np.float32)
    if array.ndim != 2 or min(array.shape) == 0 or not np.isfinite(array).all():
        raise ValueError("weights must be a finite nonempty 2D array")
    if (isinstance(group_size, bool) or not isinstance(group_size, int)
            or group_size < 2 or group_size % 2):
        raise ValueError("group_size must be an even integer >= 2")
    if group_size != 64:
        raise ValueError("sparse residual packing currently requires group_size=64")
    cols = array.shape[1]
    if cols - 1 > np.iinfo(np.uint16).max:
        raise ValueError("input width exceeds uint16 sparse-index capacity")
    budget = budget_entries(array.shape, group32, group_size)
    if entries is None:
        entries = budget
    if (isinstance(entries, bool) or not isinstance(entries, int)
            or entries < 0 or entries > budget or entries > cols):
        raise ValueError("entries must fit the exact group-32 storage budget")
    if importance is None:
        imp = np.ones(cols, dtype=np.float32)
    else:
        imp = _validate_importance(importance, cols)

    quantized = quantize_int4_groupwise(array, group_size)
    group32_quantized = quantize_int4_groupwise(array, group32)
    if (quantized.data.nbytes + quantized.scales.nbytes
            > group32_quantized.data.nbytes + group32_quantized.scales.nbytes):
        raise ValueError(
            "group-64 packed storage exceeds the group-32 budget for this padded width"
        )
    restored = dequantize_int4_groupwise(quantized)
    residual = array - restored
    indices = np.empty((array.shape[0], entries), dtype=np.uint16)
    values = np.empty((array.shape[0], entries), dtype=np.float16)
    if entries:
        scores = residual * residual * imp[None, :]
        for row in range(array.shape[0]):
            # NumPy's stable sort preserves ascending original index on ties.
            chosen = np.argsort(-scores[row], kind="stable")[:entries]
            selected = residual[row, chosen]
            if (not np.isfinite(selected).all()
                    or np.abs(selected).max(initial=0.0) > np.finfo(np.float16).max):
                raise ValueError("selected residuals overflow FP16 storage")
            indices[row] = chosen.astype(np.uint16)
            values[row] = selected.astype(np.float16)
    if not np.isfinite(values).all():
        raise ValueError("selected residuals overflow FP16 storage")
    return SparseResidual4(quantized, indices, values, entries)


def sparse_correction(x, indices, values):
    """Apply sparse residual entries with ordinary PyTorch operations."""
    if not isinstance(x, torch.Tensor) or x.ndim < 2 or not x.is_floating_point():
        raise ValueError("x must be a floating-point tensor with a feature dimension")
    if not isinstance(indices, torch.Tensor) or indices.ndim != 2:
        raise ValueError("indices must be a two-dimensional tensor")
    if not isinstance(values, torch.Tensor) or values.shape != indices.shape:
        raise ValueError("values must match indices")
    if indices.device != x.device or values.device != x.device:
        raise ValueError("all tensors must share a device")
    if indices.dtype not in (torch.uint16, torch.int16, torch.int32, torch.int64):
        raise ValueError("indices must use uint16, int16, int32, or int64")
    if x.shape[0] < 1 or x.shape[-1] < 1 or indices.shape[0] < 1:
        raise ValueError("input and output dimensions must be nonempty")
    flat = x.reshape(-1, x.shape[-1]).to(torch.float16).contiguous()
    idx = indices.to(torch.long)
    if idx.numel() and (idx.min() < 0 or idx.max() >= flat.shape[1]):
        raise ValueError("sparse index is outside the input feature dimension")
    expanded = flat.unsqueeze(1).expand(-1, indices.shape[0], -1)
    selected = torch.gather(expanded, 2, idx.unsqueeze(0).expand(flat.shape[0], -1, -1))
    result = (
        selected.to(torch.float32)
        * values.to(torch.float32).unsqueeze(0)
    ).sum(dim=-1)
    return result.reshape(*x.shape[:-1], indices.shape[0])


def sparse_int4_linear_eager(x, packed, scales, indices, values, out_features,
                             group_size, *, bias=None):
    """Research eager path: existing INT4 kernel plus sparse correction."""
    from openquant.triton_int4 import int4_linear

    if x.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if indices.shape[0] != out_features or values.shape != indices.shape:
        raise ValueError("sparse tensor shapes do not match out_features")
    base = int4_linear(
        x, packed, scales, out_features, group_size,
        algorithm="auto", bias=bias, output_dtype=torch.float32,
    )
    return base + sparse_correction(x, indices, values)


def sparse_int4_linear_fused(x, packed, scales, indices, values, out_features,
                             group_size, *, bias=None, block_m=64,
                             block_n=64, block_k=64, num_warps=4,
                             trusted_indices=False):
    """Research Triton kernel with sparse residual accumulation in the epilogue.

    The stable ``int4_linear`` API is not modified.  The sparse correction is
    accumulated directly into each output tile, so no M-by-N-by-P temporary or
    second residual GEMM is created.  By default, the index bounds are checked
    with an asynchronous device assertion.  Callers that have validated the
    host-side packed artifact may pass ``trusted_indices=True`` to remove that
    check before CUDA Graph capture; this mode must never be used for untrusted
    tensors.
    """
    if _triton is None:
        raise RuntimeError("Triton is required for the fused sparse kernel")

    if (not isinstance(x, torch.Tensor) or x.ndim != 2
            or x.dtype != torch.float16 or not x.is_cuda):
        raise ValueError("x must be a CUDA FP16 matrix")
    tensors = (packed, scales, indices, values)
    if any(not isinstance(value, torch.Tensor) or not value.is_cuda
           for value in tensors):
        raise ValueError("packed, scales, indices and values must be CUDA tensors")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if packed.dtype != torch.uint8 or scales.dtype != torch.float32:
        raise ValueError("packed must be uint8 and scales must be float32")
    if indices.dtype not in (torch.uint16, torch.int16, torch.int32, torch.int64):
        raise ValueError("indices must use an integer dtype")
    if values.dtype != torch.float16 or indices.ndim != 2 or values.shape != indices.shape:
        raise ValueError("values must be FP16 and match two-dimensional indices")
    if any(value.device != x.device for value in tensors):
        raise ValueError("all tensors must share a CUDA device")
    if not all(value.is_contiguous() for value in tensors):
        raise ValueError("all tensors must be contiguous")
    if indices.shape[0] != out_features or group_size != 64:
        raise ValueError("sparse shape or group size mismatch")
    if not isinstance(out_features, int) or out_features < 1:
        raise ValueError("out_features must be positive")
    if not isinstance(block_m, int) or block_m < 16 or block_m & (block_m - 1):
        raise ValueError("block_m must be a power of two >= 16")
    if not isinstance(block_n, int) or block_n < 16 or block_n & (block_n - 1):
        raise ValueError("block_n must be a power of two >= 16")
    if not isinstance(block_k, int) or block_k < 32 or block_k & (block_k - 1):
        raise ValueError("block_k must be a power of two >= 32")
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")

    m, k = x.shape
    n = out_features
    if min(m, k, n) < 1:
        raise ValueError("matrix dimensions must be positive")
    kp = _triton.cdiv(k, group_size) * group_size
    if packed.numel() != n * kp // 2 or scales.shape != (n, kp // group_size):
        raise ValueError("packed INT4 tensor shapes are invalid")
    if indices.numel() and not trusted_indices:
        # Avoid host synchronization.  This assertion is an ordinary CUDA
        # operation and is therefore compatible with a graph captured after
        # the tensors have been validated.  Trusted graph replay can skip it.
        idx_check = indices.to(torch.int32)
        if indices.dtype != torch.uint16:
            torch._assert_async((idx_check >= 0).all(), "sparse index is negative")
        torch._assert_async((idx_check < k).all(), "sparse index is outside input dimension")
    if bias is not None:
        if (bias.device != x.device or bias.dtype != torch.float32
                or bias.shape != (n,) or not bias.is_contiguous()):
            raise ValueError("bias must be contiguous CUDA FP32 with shape (out_features,)")

    entries = indices.shape[1]
    output = torch.empty((m, n), device=x.device, dtype=torch.float32)

    grid = (_triton.cdiv(m, block_m), _triton.cdiv(n, block_n))
    _sparse_int4_epilogue_kernel[grid](
        x, packed, scales, indices, values,
        bias if bias is not None else scales, output,
        m, n, k, kp, group_size, entries, bias is not None,
        block_m, block_n, block_k, num_warps=num_warps,
    )
    return output
