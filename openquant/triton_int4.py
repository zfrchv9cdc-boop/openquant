import torch
import triton
import triton.language as tl


@triton.jit
def _int4_matmul(
    X, Q, S, BIAS, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Each GPU program calculates one output tile.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k_offsets = tl.arange(0, BK)

    acc = tl.full((BM, BN), 0, tl.float32)

    # Process input dimensions in small tiles.
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + k_offsets

        # Load input activations (FP16).
        x = tl.load(
            X + m[:, None] * K + k[None, :],
            mask=(m[:, None] < M) & (k[None, :] < K),
            other=0,
        ).to(tl.float16)

        # Each byte contains two INT4 weights.
        packed = tl.load(
            Q + n[:, None] * (KP // 2)
              + k[None, :] // 2,
            mask=(n[:, None] < N) & (k[None, :] < K),
            other=0,
        ).to(tl.int32)

        # Extract the correct 4-bit value.
        shift = (k[None, :] & 1) * 4

        nibble = (packed >> shift) & 15

        # Convert unsigned nibble to signed integer.
        signed = tl.where(
            nibble < 8, nibble, nibble - 16
        )

        # Load only the scales needed for this tile.
        scales = tl.load(
            S + n[:, None] * (KP // GROUP)
              + k[None, :] // GROUP,
            mask=(n[:, None] < N) & (k[None, :] < K),
            other=0,
        )

        # Dequantize inside the GPU program.
        weights = (
            signed.to(tl.float32) * scales
        ).to(tl.float16)

        # Matrix multiplication with FP32 accumulation.
        acc = tl.dot(x, tl.trans(weights), acc)

    # Store completed output.
    if HAS_BIAS:
        bias = tl.load(BIAS + n, mask=n < N, other=0).to(tl.float32)
        acc = acc + bias[None, :]

    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc,
        mask=(m[:, None] < M) & (n[None, :] < N),
    )


def int4_linear(x, packed, scales, out_features, group_size, *, block_m=64, block_n=64, block_k=64, num_warps=4, algorithm="auto", bias=None, output_dtype=torch.float32):
    """Fused groupwise INT4 dequantization + matrix multiplication."""

    if x.ndim != 2 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("Input must be a 2D FP16 or FP32 tensor")

    if not x.is_cuda or not packed.is_cuda or not scales.is_cuda:
        raise ValueError("All tensors must be on CUDA")

    if not x.is_contiguous():
        raise ValueError("Input must be contiguous")

    if packed.dtype != torch.uint8:
        raise ValueError("Packed weights must be uint8")

    if scales.dtype != torch.float32:
        raise ValueError("Scales must be float32")

    if group_size < 2 or group_size % 2:
        raise ValueError("Group size must be even and >= 2")

    m, k = x.shape
    n = out_features

    kp = triton.cdiv(k, group_size) * group_size
    groups = kp // group_size

    if m < 1 or n < 1 or k < 1:
        raise ValueError("Matrix dimensions must be positive")

    if scales.shape != (n, groups):
        raise ValueError("Incorrect scales shape")

    if packed.numel() != n * kp // 2:
        raise ValueError("Incorrect packed weight count")

    if not packed.is_contiguous() or not scales.is_contiguous():
        raise ValueError("Weights and scales must be contiguous")

    if bias is not None:
        if bias.device != x.device or bias.shape != (n,) or bias.dtype != torch.float32 or not bias.is_contiguous():
            raise ValueError("Bias must be contiguous FP32 on the input GPU with shape (out_features,)")
    if output_dtype not in (torch.float16, torch.float32):
        raise ValueError("Output dtype must be FP16 or FP32")

    if packed.device != x.device or scales.device != x.device:
        raise ValueError("All tensors must use the same GPU")

    if algorithm not in ("auto", "legacy", "gemv", "packed", "batched"):
        raise ValueError("Unknown kernel algorithm")

    selected = algorithm
    if selected == "auto":
        selected = "gemv" if m <= 4 and k <= 8192 else "legacy"

    if selected == "batched":
        from openquant.triton_int4_batch import batched_int4_linear
        batch_block_n = block_n if block_n in (2, 4, 8, 16, 32) else 8
        return batched_int4_linear(
            x, packed, scales, n, group_size,
            block_n=batch_block_n,
            num_warps=num_warps,
            bias=bias,
            output_dtype=output_dtype,
        )

    if selected != "legacy":
        from openquant.triton_int4_fast import fast_int4_linear
        return fast_int4_linear(
            x, packed, scales, n, group_size,
            algorithm=selected,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=num_warps,
            bias=bias,
            output_dtype=output_dtype,
        )

    output = torch.empty(
        (m, n), device=x.device, dtype=output_dtype
    )

    bm, bn, bk = block_m, block_n, block_k

    grid = (
        triton.cdiv(m, bm),
        triton.cdiv(n, bn),
    )

    _int4_matmul[grid](
        x, packed, scales,
        bias if bias is not None else output, output,
        m, n, k, kp, group_size, bias is not None,
        bm, bn, bk,
        num_warps=num_warps,
    )

    return output
