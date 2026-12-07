"""Research-only packed BERT word/position embedding plus LayerNorm fusion.

This prototype replaces the two packed INT4 lookup paths, token-type lookup,
embedding additions, and BERT embedding LayerNorm with one Triton kernel. It is
not enabled by the production loader. Fused embedding-plus-normalization and
packed embedding decode have prior art; this module is an OpenQuant-specific
systems experiment, not an originality claim.
"""
import math

import torch
import triton
import triton.language as tl

from openquant.inference_v07 import PackedInt4Embedding


@triton.jit(do_not_specialize=['SEQ'])
def _fused_packed_bert_embedding_kernel(
        IDS, POS_IDS, TYPE_IDS,
        WORD_PACKED, WORD_SCALES, POS_PACKED, POS_SCALES,
        TYPE_WEIGHT, LN_WEIGHT, LN_BIAS, OUTPUT,
        SEQ, DIM: tl.constexpr,
        WORD_VOCAB: tl.constexpr, WORD_PADDED: tl.constexpr,
        WORD_GROUP: tl.constexpr,
        POS_VOCAB: tl.constexpr, POS_PADDED: tl.constexpr,
        POS_GROUP: tl.constexpr,
        TYPE_VOCAB: tl.constexpr,
        IDS_S0: tl.constexpr, IDS_S1: tl.constexpr,
        POS_ROWS: tl.constexpr, POS_S0: tl.constexpr, POS_S1: tl.constexpr,
        TYPE_ROWS: tl.constexpr, TYPE_S0: tl.constexpr, TYPE_S1: tl.constexpr,
        EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    batch = row // SEQ
    token = row % SEQ
    cols = tl.arange(0, BLOCK)
    in_dim = cols < DIM

    word_id = tl.load(IDS + batch * IDS_S0 + token * IDS_S1).to(tl.int64)
    pos_batch = tl.where(POS_ROWS == 1, 0, batch)
    pos_id = tl.load(POS_IDS + pos_batch * POS_S0 + token * POS_S1).to(tl.int64)
    type_batch = tl.where(TYPE_ROWS == 1, 0, batch)
    type_id = tl.load(TYPE_IDS + type_batch * TYPE_S0 + token * TYPE_S1).to(tl.int64)

    word_valid = (word_id >= 0) & (word_id < WORD_VOCAB)
    pos_valid = (pos_id >= 0) & (pos_id < POS_VOCAB)
    type_valid = (type_id >= 0) & (type_id < TYPE_VOCAB)
    row_valid = word_valid & pos_valid & type_valid

    word_byte = tl.load(
        WORD_PACKED + word_id * (WORD_PADDED // 2) + cols // 2,
        mask=in_dim & word_valid, other=0).to(tl.int32)
    word_nibble = (word_byte >> ((cols & 1) * 4)) & 15
    word_signed = tl.where(word_nibble < 8, word_nibble, word_nibble - 16).to(tl.float32)
    word_scale = tl.load(
        WORD_SCALES + word_id * (WORD_PADDED // WORD_GROUP) + cols // WORD_GROUP,
        mask=in_dim & word_valid, other=0).to(tl.float32)
    word_value = word_signed * word_scale

    pos_byte = tl.load(
        POS_PACKED + pos_id * (POS_PADDED // 2) + cols // 2,
        mask=in_dim & pos_valid, other=0).to(tl.int32)
    pos_nibble = (pos_byte >> ((cols & 1) * 4)) & 15
    pos_signed = tl.where(pos_nibble < 8, pos_nibble, pos_nibble - 16).to(tl.float32)
    pos_scale = tl.load(
        POS_SCALES + pos_id * (POS_PADDED // POS_GROUP) + cols // POS_GROUP,
        mask=in_dim & pos_valid, other=0).to(tl.float32)
    pos_value = pos_signed * pos_scale

    type_value = tl.load(
        TYPE_WEIGHT + type_id * DIM + cols,
        mask=in_dim & type_valid, other=0).to(tl.float32)
    # Preserve Hugging Face BERT's addition order: (word + type) + position.
    summed = (word_value + type_value) + pos_value

    mean = tl.sum(tl.where(in_dim, summed, 0.0), 0) / DIM
    centered = tl.where(in_dim, summed - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / DIM
    inv_std = tl.rsqrt(variance + EPS)
    gamma = tl.load(LN_WEIGHT + cols, mask=in_dim, other=0).to(tl.float32)
    beta = tl.load(LN_BIAS + cols, mask=in_dim, other=0).to(tl.float32)
    normalized = centered * inv_std * gamma + beta
    normalized = tl.where(row_valid, normalized, float('nan'))
    tl.store(OUTPUT + row * DIM + cols, normalized, mask=in_dim)


def _launch_fused_packed_bert_embeddings(
        input_ids, position_ids, token_type_ids,
        word_embeddings, position_embeddings, token_type_weight,
        layer_norm_weight, layer_norm_bias, eps):
    """Internal launcher kept separate so Triton's CPU interpreter can test it."""
    batch, seq = input_ids.shape
    dim = word_embeddings.embedding_dim
    output = torch.empty((batch, seq, dim), device=input_ids.device, dtype=torch.float32)
    _fused_packed_bert_embedding_kernel[(batch * seq,)](
        input_ids, position_ids, token_type_ids,
        word_embeddings.packed, word_embeddings.scales,
        position_embeddings.packed, position_embeddings.scales,
        token_type_weight, layer_norm_weight, layer_norm_bias, output,
        seq, dim,
        word_embeddings.num_embeddings, word_embeddings.padded_dim,
        word_embeddings.group_size,
        position_embeddings.num_embeddings, position_embeddings.padded_dim,
        position_embeddings.group_size,
        token_type_weight.shape[0],
        input_ids.stride(0), input_ids.stride(1),
        position_ids.shape[0], position_ids.stride(0), position_ids.stride(1),
        token_type_ids.shape[0], token_type_ids.stride(0), token_type_ids.stride(1),
        eps, triton.next_power_of_2(dim), num_warps=4,
        enable_fp_fusion=False)
    return output


def _validate_index_range(name, indices, limit):
    if indices.numel():
        low, high = int(indices.min().item()), int(indices.max().item())
        if low < 0 or high >= limit:
            raise ValueError(f'{name} values must be in [0, {limit})')


def fused_packed_bert_embeddings(
        input_ids, position_ids, token_type_ids,
        word_embeddings, position_embeddings, token_type_weight,
        layer_norm_weight, layer_norm_bias, eps=1e-12, *,
        trusted_indices=False):
    """Fuse packed word/position lookup, token-type addition and LayerNorm.

    Inputs are validated structurally on every call. By default, index ranges
    are also checked, which synchronizes CUDA. ``trusted_indices=True`` skips
    those value checks for graph capture; invalid IDs remain memory-safe and
    produce NaNs, so callers must validate IDs before capture/replay.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError('input_ids must be a rank-2 int32 or int64 tensor')
    if min(input_ids.shape) < 1:
        raise ValueError('input_ids must have nonempty batch and sequence dimensions')
    if not isinstance(word_embeddings, PackedInt4Embedding) or not isinstance(position_embeddings, PackedInt4Embedding):
        raise TypeError('word and position tables must be PackedInt4Embedding modules')
    if not isinstance(trusted_indices, bool):
        raise ValueError('trusted_indices must be boolean')
    if not isinstance(eps, (float, int)) or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')

    batch, seq = input_ids.shape
    dim = word_embeddings.embedding_dim
    if dim != position_embeddings.embedding_dim or dim > 1024:
        raise ValueError('embedding dimensions must match and be <= 1024')
    for name, table in (('word', word_embeddings), ('position', position_embeddings)):
        if (table.packed.dtype != torch.uint8 or table.scales.dtype != torch.float32
                or not table.packed.is_contiguous() or not table.scales.is_contiguous()):
            raise ValueError(f'{name} table must have contiguous uint8 data and float32 scales')
        expected_padded = triton.cdiv(dim, table.group_size) * table.group_size
        if (table.group_size < 2 or table.group_size % 2
                or table.padded_dim != expected_padded
                or table.packed.shape != (table.num_embeddings, expected_padded // 2)
                or table.scales.shape != (table.num_embeddings, expected_padded // table.group_size)):
            raise ValueError(f'{name} table packed shape or group size is inconsistent')
    if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2 or position_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError('position_ids must be a rank-2 int32 or int64 tensor')
    if not isinstance(token_type_ids, torch.Tensor) or token_type_ids.ndim != 2 or token_type_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError('token_type_ids must be a rank-2 int32 or int64 tensor')
    for name, ids in (('position_ids', position_ids), ('token_type_ids', token_type_ids)):
        if ids.shape[1] != seq or ids.shape[0] not in (1, batch):
            raise ValueError(f'{name} must have shape [1, sequence] or [batch, sequence]')
    if (not isinstance(token_type_weight, torch.Tensor) or token_type_weight.ndim != 2
            or token_type_weight.shape[0] < 1
            or token_type_weight.shape[1] != dim or token_type_weight.dtype != torch.float32
            or not token_type_weight.is_contiguous()):
        raise ValueError('token_type_weight must be contiguous float32 with the shared embedding dimension')
    for name, weight in (('layer_norm_weight', layer_norm_weight), ('layer_norm_bias', layer_norm_bias)):
        if (not isinstance(weight, torch.Tensor) or weight.shape != (dim,)
                or weight.dtype != torch.float32 or not weight.is_contiguous()):
            raise ValueError(f'{name} must be contiguous float32 with shape [embedding_dim]')

    tensors = (input_ids, position_ids, token_type_ids,
               word_embeddings.packed, word_embeddings.scales,
               position_embeddings.packed, position_embeddings.scales,
               token_type_weight, layer_norm_weight, layer_norm_bias)
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError('all fused BERT embedding tensors must be on CUDA')
    if any(tensor.device != input_ids.device for tensor in tensors):
        raise ValueError('all fused BERT embedding tensors must share a CUDA device')
    if torch.cuda.is_current_stream_capturing() and not trusted_indices:
        raise ValueError('trusted_indices=True is required during CUDA graph capture')

    if not trusted_indices:
        _validate_index_range('input_ids', input_ids, word_embeddings.num_embeddings)
        _validate_index_range('position_ids', position_ids, position_embeddings.num_embeddings)
        _validate_index_range('token_type_ids', token_type_ids, token_type_weight.shape[0])
    return _launch_fused_packed_bert_embeddings(
        input_ids, position_ids, token_type_ids,
        word_embeddings, position_embeddings, token_type_weight,
        layer_norm_weight, layer_norm_bias, float(eps))


class ResearchFusedBertEmbeddings(torch.nn.Module):
    """Drop-in research adapter for Hugging Face absolute-position BERT."""

    def __init__(self, base, *, trusted_indices=False):
        super().__init__()
        if not hasattr(base, 'word_embeddings') or not hasattr(base, 'position_embeddings'):
            raise TypeError('expected a Hugging Face BERT embeddings module')
        if not isinstance(base.word_embeddings, PackedInt4Embedding) or not isinstance(base.position_embeddings, PackedInt4Embedding):
            raise TypeError('word and position embedding tables must use OpenQuant packed INT4')
        if not hasattr(base, 'token_type_embeddings') or not hasattr(base, 'LayerNorm'):
            raise TypeError('BERT embeddings must contain token-type embeddings and LayerNorm')
        if not isinstance(trusted_indices, bool):
            raise ValueError('trusted_indices must be boolean')
        self.base = base
        self.trusted_indices = trusted_indices
        self.last_dispatch = 'fallback'
        # PyTorch modules default to training mode even when wrapping an eval model.
        self.train(base.training)

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, past_key_values_length=0):
        base = self.base
        if (self.training or base.training or inputs_embeds is not None or input_ids is None
                or getattr(base, 'position_embedding_type', None) != 'absolute'):
            self.last_dispatch = 'fallback'
            return base(input_ids=input_ids, token_type_ids=token_type_ids,
                        position_ids=position_ids, inputs_embeds=inputs_embeds,
                        past_key_values_length=past_key_values_length)
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            self.last_dispatch = 'fallback'
            return base(input_ids=input_ids, token_type_ids=token_type_ids,
                        position_ids=position_ids, inputs_embeds=inputs_embeds,
                        past_key_values_length=past_key_values_length)
        if (not input_ids.is_cuda
                or (torch.cuda.is_current_stream_capturing() and not self.trusted_indices)):
            self.last_dispatch = 'fallback'
            return base(input_ids=input_ids, token_type_ids=token_type_ids,
                        position_ids=position_ids, inputs_embeds=inputs_embeds,
                        past_key_values_length=past_key_values_length)
        if (isinstance(past_key_values_length, bool) or not isinstance(past_key_values_length, int)
                or past_key_values_length < 0):
            raise ValueError('past_key_values_length must be a nonnegative integer')
        batch, seq = input_ids.shape
        if position_ids is None:
            stop = past_key_values_length + seq
            if stop > base.position_ids.shape[1]:
                raise ValueError('position range exceeds the model position table')
            position_ids = base.position_ids[:, past_key_values_length:stop]
        if token_type_ids is None:
            if not hasattr(base, 'token_type_ids'):
                token_type_ids = torch.zeros((1, seq), dtype=torch.long, device=input_ids.device)
            else:
                token_type_ids = base.token_type_ids[:, :seq]

        self.last_dispatch = 'fused'
        output = fused_packed_bert_embeddings(
            input_ids, position_ids, token_type_ids,
            base.word_embeddings, base.position_embeddings,
            base.token_type_embeddings.weight,
            base.LayerNorm.weight, base.LayerNorm.bias, base.LayerNorm.eps,
            trusted_indices=self.trusted_indices)
        return base.dropout(output)
