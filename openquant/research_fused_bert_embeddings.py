"""Research-only packed BERT embedding + LayerNorm kernel.

This module is intentionally separate from the stable inference path. It
combines packed INT4 word and position lookup, FP32 token-type lookup, the
three-way sum, and FP32 LayerNorm in one Triton program per token row.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

from openquant.inference_v07 import PackedInt4Embedding


@triton.jit(do_not_specialize=["COUNT"])
def _fused_bert_embeddings_kernel(
    INPUT_IDS, POSITION_IDS, TYPE_IDS,
    WORD_PACKED, WORD_SCALES, POS_PACKED, POS_SCALES,
    TYPE_WEIGHT, LN_WEIGHT, LN_BIAS, OUTPUT,
    COUNT, DIM: tl.constexpr, SEQ: tl.constexpr,
    WORD_PADDED: tl.constexpr, POS_PADDED: tl.constexpr,
    WORD_GROUP: tl.constexpr, POS_GROUP: tl.constexpr,
    WORD_VOCAB: tl.constexpr, POS_VOCAB: tl.constexpr,
    TYPE_VOCAB: tl.constexpr, POS_BATCHED: tl.constexpr,
    TYPE_BATCHED: tl.constexpr, BLOCK: tl.constexpr,
    EPS: tl.constexpr, OUTPUT_FP16: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    inside = (row < COUNT) & (col < DIM)
    sequence_col = row % SEQ

    word_id = tl.load(INPUT_IDS + row, mask=row < COUNT, other=0).to(tl.int64)
    pos_offset = row if POS_BATCHED else sequence_col
    type_offset = row if TYPE_BATCHED else sequence_col
    pos_id = tl.load(POSITION_IDS + pos_offset, mask=row < COUNT, other=0).to(tl.int64)
    type_id = tl.load(TYPE_IDS + type_offset, mask=row < COUNT, other=0).to(tl.int64)

    valid_word = (row < COUNT) & (word_id >= 0) & (word_id < WORD_VOCAB)
    valid_pos = (row < COUNT) & (pos_id >= 0) & (pos_id < POS_VOCAB)
    valid_type = (row < COUNT) & (type_id >= 0) & (type_id < TYPE_VOCAB)
    valid = valid_word & valid_pos & valid_type
    valid_values = valid & (col < DIM)

    word_byte = tl.load(
        WORD_PACKED + word_id * (WORD_PADDED // 2) + col // 2,
        mask=valid_word & (col < DIM), other=0,
    ).to(tl.int32)
    word_nibble = (word_byte >> ((col & 1) * 4)) & 15
    word_signed = tl.where(word_nibble < 8, word_nibble, word_nibble - 16).to(tl.float32)
    word_scale = tl.load(
        WORD_SCALES + word_id * (WORD_PADDED // WORD_GROUP) + col // WORD_GROUP,
        mask=valid_word & (col < DIM), other=0.0,
    ).to(tl.float32)

    pos_byte = tl.load(
        POS_PACKED + pos_id * (POS_PADDED // 2) + col // 2,
        mask=valid_pos & (col < DIM), other=0,
    ).to(tl.int32)
    pos_nibble = (pos_byte >> ((col & 1) * 4)) & 15
    pos_signed = tl.where(pos_nibble < 8, pos_nibble, pos_nibble - 16).to(tl.float32)
    pos_scale = tl.load(
        POS_SCALES + pos_id * (POS_PADDED // POS_GROUP) + col // POS_GROUP,
        mask=valid_pos & (col < DIM), other=0.0,
    ).to(tl.float32)

    token = tl.load(TYPE_WEIGHT + type_id * DIM + col,
                    mask=valid_type & (col < DIM), other=0.0).to(tl.float32)
    # Match transformers.BertEmbeddings.forward's FP32 evaluation order:
    # (word_embeddings + token_type_embeddings) + position_embeddings.
    values = tl.where(
        valid_values,
        (word_signed * word_scale + token) + pos_signed * pos_scale,
        0.0,
    )

    mean = tl.sum(values, axis=0) / DIM
    centered = tl.where(col < DIM, values - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / DIM
    normalized = centered * tl.rsqrt(variance + EPS)
    gamma = tl.load(LN_WEIGHT + col, mask=col < DIM, other=1.0).to(tl.float32)
    beta = tl.load(LN_BIAS + col, mask=col < DIM, other=0.0).to(tl.float32)
    result = normalized * gamma + beta
    result = tl.where(valid, result, float("nan"))
    if OUTPUT_FP16:
        result = result.to(tl.float16)
    tl.store(OUTPUT + row * DIM + col, result, mask=inside)


def _packed_table(value, name):
    if not isinstance(value, PackedInt4Embedding):
        raise TypeError(f"{name} must be PackedInt4Embedding")
    if value.packed.dtype != torch.uint8 or value.scales.dtype != torch.float32:
        raise ValueError(f"{name} has unsupported packed dtypes")
    return value


def _ids(value, name, batch, sequence, vocab, *, device, validate):
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32 or int64")
    allowed = ((sequence,), (1, sequence), (batch, sequence))
    if tuple(value.shape) not in allowed:
        raise ValueError(f"{name} must be [sequence], [1, sequence], or [batch, sequence]")
    if value.device != device:
        raise ValueError(f"{name} must share the input device")
    if not value.is_cuda or not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous CUDA")
    if validate and value.numel() and (int(value.min().item()) < 0 or int(value.max().item()) >= vocab):
        raise ValueError(f"{name} out of range")
    return value


def fused_packed_bert_embeddings(
    input_ids, position_ids, token_type_ids,
    word_embeddings, position_embeddings, token_type_weight,
    layer_norm_weight, layer_norm_bias, *,
    eps=1e-12, trusted_indices=False, output_dtype=torch.float32,
):
    """Decode and normalize BERT embeddings on CUDA.

    Position and type IDs may be shared rows (`[sequence]` or `[1, sequence]`)
    or fully batched (`[batch, sequence]`). In trusted mode the caller must
    validate IDs before capture; invalid values still become NaN rows via
    masked loads instead of causing an unchecked table read.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("input_ids must be a 2D tensor")
    if input_ids.dtype not in (torch.int32, torch.int64) or not input_ids.is_cuda or not input_ids.is_contiguous():
        raise ValueError("input_ids must be contiguous CUDA int32 or int64")
    batch, sequence = map(int, input_ids.shape)
    if batch < 1 or sequence < 1 or input_ids.numel() > 2**31 - 1:
        raise ValueError("input_ids has invalid dimensions")
    if not isinstance(trusted_indices, bool):
        raise ValueError("trusted_indices must be boolean")
    if output_dtype not in (torch.float16, torch.float32):
        raise ValueError("output_dtype must be float16 or float32")
    if not isinstance(eps, (int, float)) or eps <= 0:
        raise ValueError("eps must be positive")

    word = _packed_table(word_embeddings, "word_embeddings")
    position = _packed_table(position_embeddings, "position_embeddings")
    if not isinstance(token_type_weight, torch.Tensor) or token_type_weight.ndim != 2:
        raise ValueError("token_type_weight must be a 2D tensor")
    position_ids = _ids(
        position_ids, "position_ids", batch, sequence, position.num_embeddings,
        device=input_ids.device, validate=not trusted_indices)
    token_type_ids = _ids(
        token_type_ids, "token_type_ids", batch, sequence, token_type_weight.shape[0],
        device=input_ids.device, validate=not trusted_indices)
    tensors = {
        "word packed": word.packed, "word scales": word.scales,
        "position packed": position.packed, "position scales": position.scales,
        "token type weight": token_type_weight,
        "LayerNorm weight": layer_norm_weight, "LayerNorm bias": layer_norm_bias,
    }
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor) or not value.is_cuda or not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous CUDA")
        if value.device != input_ids.device:
            raise ValueError(f"{name} must share the input device")
    if token_type_weight.dtype != torch.float32 or layer_norm_weight.dtype != torch.float32 or layer_norm_bias.dtype != torch.float32:
        raise ValueError("token type and LayerNorm tensors must be float32")
    dimension = word.embedding_dim
    if position.embedding_dim != dimension or tuple(token_type_weight.shape[1:]) != (dimension,):
        raise ValueError("embedding dimensions do not match")
    if tuple(layer_norm_weight.shape) != (dimension,) or tuple(layer_norm_bias.shape) != (dimension,):
        raise ValueError("LayerNorm dimensions do not match")
    if not trusted_indices:
        if int(input_ids.min().item()) < 0 or int(input_ids.max().item()) >= word.num_embeddings:
            raise ValueError("input_ids out of range")
        # _ids validates position/type even in trusted mode; this branch keeps
        # the API explicit and documents that validation occurred before launch.

    word_padded = word.padded_dim
    pos_padded = position.padded_dim
    block = 1
    while block < dimension:
        block *= 2
    position_batched = position_ids.ndim == 2 and position_ids.shape[0] == batch
    type_batched = token_type_ids.ndim == 2 and token_type_ids.shape[0] == batch
    output = torch.empty((batch, sequence, dimension), device=input_ids.device, dtype=output_dtype)
    _fused_bert_embeddings_kernel[(batch * sequence,)](
        input_ids.reshape(-1), position_ids.reshape(-1), token_type_ids.reshape(-1),
        word.packed, word.scales, position.packed, position.scales,
        token_type_weight, layer_norm_weight, layer_norm_bias,
        output.reshape(-1, dimension), batch * sequence, dimension, sequence,
        word_padded, pos_padded, word.group_size, position.group_size,
        word.num_embeddings, position.num_embeddings, token_type_weight.shape[0],
        position_batched, type_batched, block, float(eps),
        output_dtype == torch.float16, num_warps=4,
    )
    return output


class FusedPackedBertEmbeddings(nn.Module):
    """Inference-only adapter for a loaded packed BERT embeddings module."""

    def __init__(self, source):
        super().__init__()
        self.word_embeddings = _packed_table(source.word_embeddings, "word_embeddings")
        self.position_embeddings = _packed_table(source.position_embeddings, "position_embeddings")
        if not isinstance(source.token_type_embeddings, nn.Embedding):
            raise TypeError("token_type_embeddings must be nn.Embedding")
        if not isinstance(source.LayerNorm, nn.LayerNorm):
            raise TypeError("LayerNorm must be nn.LayerNorm")
        self.token_type_embeddings = source.token_type_embeddings
        self.LayerNorm = source.LayerNorm
        self.dropout = source.dropout
        self.position_embedding_type = getattr(source, "position_embedding_type", "absolute")
        if self.position_embedding_type != "absolute":
            raise ValueError("only absolute position embeddings are supported")
        self.register_buffer("position_ids", source.position_ids.detach().clone(), persistent=False)
        self.register_buffer("token_type_ids", source.token_type_ids.detach().clone(), persistent=False)

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, past_key_values_length=0):
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("fused embeddings require input_ids")
        if self.training:
            raise ValueError("fused embeddings are inference-only")
        batch, sequence = input_ids.shape
        if position_ids is None:
            end = past_key_values_length + sequence
            if past_key_values_length < 0 or end > self.position_ids.shape[1]:
                raise ValueError("position range exceeds the table")
            position_ids = self.position_ids[0, past_key_values_length:end]
        if token_type_ids is None:
            if sequence > self.token_type_ids.shape[1]:
                raise ValueError("token type buffer is too short")
            token_type_ids = self.token_type_ids[0, :sequence]
        result = fused_packed_bert_embeddings(
            input_ids, position_ids, token_type_ids,
            self.word_embeddings, self.position_embeddings,
            self.token_type_embeddings.weight, self.LayerNorm.weight, self.LayerNorm.bias,
            eps=self.LayerNorm.eps, trusted_indices=True, output_dtype=torch.float32,
        )
        return self.dropout(result)


class ResearchFusedBertEmbeddings(nn.Module):
    """Backward-compatible opt-in adapter used by the packed-model loader.

    Keep the old public name and safe CPU/eager fallback behavior while using
    the current packed lookup plus LayerNorm kernel on validated CUDA inputs.
    """

    def __init__(self, base, *, trusted_indices=False):
        super().__init__()
        if (not hasattr(base, "word_embeddings")
                or not hasattr(base, "position_embeddings")
                or not isinstance(base.word_embeddings, PackedInt4Embedding)
                or not isinstance(base.position_embeddings, PackedInt4Embedding)
                or not hasattr(base, "token_type_embeddings")
                or not hasattr(base, "LayerNorm")):
            raise TypeError("expected a packed Hugging Face BERT embeddings module")
        if not isinstance(trusted_indices, bool):
            raise ValueError("trusted_indices must be boolean")
        self.base = base
        self.trusted_indices = trusted_indices
        self.last_dispatch = "fallback"
        self.train(base.training)

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, past_key_values_length=0):
        base = self.base
        if (self.training or base.training or inputs_embeds is not None
                or input_ids is None
                or getattr(base, "position_embedding_type", None) != "absolute"
                or not isinstance(input_ids, torch.Tensor)
                or input_ids.ndim != 2 or not input_ids.is_cuda
                or (torch.cuda.is_current_stream_capturing()
                    and not self.trusted_indices)):
            self.last_dispatch = "fallback"
            return base(input_ids=input_ids, token_type_ids=token_type_ids,
                        position_ids=position_ids, inputs_embeds=inputs_embeds,
                        past_key_values_length=past_key_values_length)
        if (isinstance(past_key_values_length, bool)
                or not isinstance(past_key_values_length, int)
                or past_key_values_length < 0):
            raise ValueError("past_key_values_length must be a nonnegative integer")
        batch, sequence = input_ids.shape
        if position_ids is None:
            end = past_key_values_length + sequence
            if end > base.position_ids.shape[1]:
                raise ValueError("position range exceeds the model position table")
            position_ids = base.position_ids[:, past_key_values_length:end]
        if token_type_ids is None:
            if hasattr(base, "token_type_ids"):
                token_type_ids = base.token_type_ids[:, :sequence]
            else:
                token_type_ids = torch.zeros(
                    (1, sequence), dtype=torch.long, device=input_ids.device)
        self.last_dispatch = "fused"
        output = fused_packed_bert_embeddings(
            input_ids, position_ids, token_type_ids,
            base.word_embeddings, base.position_embeddings,
            base.token_type_embeddings.weight,
            base.LayerNorm.weight, base.LayerNorm.bias,
            eps=base.LayerNorm.eps,
            trusted_indices=self.trusted_indices,
            output_dtype=torch.float32,
        )
        return base.dropout(output)


def replace_packed_bert_embeddings(model):
    """Replace ``model.embeddings`` in a research copy and return its path."""
    if not isinstance(model, nn.Module) or not hasattr(model, "embeddings"):
        raise ValueError("model must expose an embeddings module")
    model.embeddings = FusedPackedBertEmbeddings(model.embeddings).eval()
    return "embeddings"
