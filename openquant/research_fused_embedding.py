"""Experimental single-launch packed INT4 embedding lookup.

This is not wired into production inference. Trusted-index mode is intended
only for inputs whose token IDs were validated upstream; invalid IDs yield NaNs
without out-of-bounds reads. Default mode checks IDs on the host, which causes a
device synchronization and is unsuitable for CUDA graph capture.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['COUNT'])
def _packed_embedding_kernel(IDS, PACKED, SCALES, OUTPUT,
                             COUNT, DIM: tl.constexpr,
                             PADDED: tl.constexpr, VOCAB: tl.constexpr,
                             GROUP: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = offset < COUNT * DIM
    row = offset // DIM
    col = offset % DIM
    index = tl.load(IDS + row, mask=inside, other=0).to(tl.int64)
    valid = inside & (index >= 0) & (index < VOCAB)
    packed = tl.load(PACKED + index * (PADDED // 2) + col // 2,
                     mask=valid, other=0).to(tl.int32)
    nibble = (packed >> ((col & 1) * 4)) & 15
    signed = tl.where(nibble < 8, nibble, nibble - 16).to(tl.float32)
    scale = tl.load(SCALES + index * (PADDED // GROUP) + col // GROUP,
                    mask=valid, other=0).to(tl.float32)
    value = tl.where(valid, signed * scale, float('nan'))
    tl.store(OUTPUT + offset, value, mask=inside)


def fused_packed_embedding(ids, packed, scales, dimension, group_size, *, trusted_indices=False,
                           output_dtype=torch.float32):
    """Decode packed rows on CUDA; invalid trusted indices produce NaN rows.

    `packed` and `scales` must follow PackedInt4Embedding's layout and reside on
    the same CUDA device as integer IDs. Returns FP32 or FP16 on that device.
    `trusted_indices=False` validates the value range by synchronizing the GPU.
    """
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError('ids must be an int32 or int64 tensor')
    if (not isinstance(packed, torch.Tensor) or packed.ndim != 2
            or packed.dtype != torch.uint8 or not packed.is_contiguous()):
        raise ValueError('packed must be a contiguous 2D uint8 tensor')
    if (not isinstance(scales, torch.Tensor) or scales.ndim != 2
            or scales.dtype != torch.float32 or not scales.is_contiguous()):
        raise ValueError('scales must be a contiguous 2D float32 tensor')
    if (not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 1
            or not isinstance(group_size, int) or isinstance(group_size, bool)
            or group_size < 2 or group_size % 2):
        raise ValueError('invalid dimension or group size')
    if not isinstance(trusted_indices, bool):
        raise ValueError('trusted_indices must be boolean')
    if output_dtype not in (torch.float16, torch.float32):
        raise ValueError('output_dtype must be torch.float16 or torch.float32')
    if not ids.is_cuda or not packed.is_cuda or not scales.is_cuda:
        raise ValueError('ids, packed and scales must be CUDA tensors')
    if ids.device != packed.device or ids.device != scales.device:
        raise ValueError('all tensors must share a CUDA device')
    padded = triton.cdiv(dimension, group_size) * group_size
    vocab = packed.shape[0]
    if vocab < 1 or packed.shape[1] != padded // 2 or scales.shape != (vocab, padded // group_size):
        raise ValueError('packed and scale dimensions do not match the embedding')
    if ids.numel() * dimension > 2**31 - 1:
        raise ValueError('embedding output exceeds supported 32-bit kernel indexing')
    if ids.numel() and not trusted_indices:
        if int(ids.min().item()) < 0 or int(ids.max().item()) >= vocab:
            raise ValueError('embedding index out of range')
    output = torch.empty((*ids.shape, dimension), device=ids.device, dtype=output_dtype)
    if ids.numel():
        flat = ids.contiguous().reshape(-1)
        total = flat.numel() * dimension
        _packed_embedding_kernel[(triton.cdiv(total, 256),)](
            flat, packed, scales, output, flat.numel(), dimension, padded,
            vocab, group_size, 256, num_warps=4)
    return output
