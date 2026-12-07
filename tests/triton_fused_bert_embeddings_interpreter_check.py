"""Independent CPU-interpreter check for the research BERT fusion kernel."""
import numpy as np
import torch
import torch.nn.functional as F

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Embedding
from openquant.research_fused_bert_embeddings import _launch_fused_packed_bert_embeddings


def packed_table(values, group):
    quantized = quantize_int4_groupwise(values, group)
    return PackedInt4Embedding(
        torch.nn.Embedding(*values.shape), quantized.data, quantized.scales,
        quantized.shape, group)


def check_case(dimension, group):
    rng = np.random.default_rng(71 + dimension)
    word_values = rng.normal(size=(7, dimension)).astype(np.float32)
    position_values = rng.normal(size=(11, dimension)).astype(np.float32)
    word_values[0] = 0.0
    position_values[0] = 0.0
    words = packed_table(word_values, group)
    positions = packed_table(position_values, group)
    ids = torch.tensor([[2, 0, 6], [1, 2, 1]], dtype=torch.int64)
    position_ids = torch.tensor([[0, 3, 10]], dtype=torch.int64)
    type_ids = torch.tensor([[0, 1, 0], [1, 0, 1]], dtype=torch.int64)
    type_weight = torch.from_numpy(rng.normal(size=(2, dimension)).astype(np.float32))
    gamma = torch.from_numpy(rng.normal(size=dimension).astype(np.float32))
    beta = torch.from_numpy(rng.normal(size=dimension).astype(np.float32))
    expected_sum = words(ids) + F.embedding(type_ids, type_weight)
    expected_sum = expected_sum + positions(position_ids.expand(ids.shape[0], -1))
    expected = F.layer_norm(expected_sum, (dimension,), gamma, beta, 1e-12)

    actual = _launch_fused_packed_bert_embeddings(
        ids, position_ids, type_ids, words, positions,
        type_weight, gamma, beta, 1e-12)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    bad_words = ids.clone()
    bad_words[0, 0] = words.num_embeddings
    invalid = _launch_fused_packed_bert_embeddings(
        bad_words, position_ids, type_ids, words, positions,
        type_weight, gamma, beta, 1e-12)
    assert torch.isnan(invalid[0, 0]).all()
    assert torch.isfinite(invalid[0, 1:]).all()

    bad_position_ids = position_ids.clone()
    bad_position_ids[0, 1] = positions.num_embeddings
    invalid_position = _launch_fused_packed_bert_embeddings(
        ids, bad_position_ids, type_ids, words, positions,
        type_weight, gamma, beta, 1e-12)
    assert torch.isnan(invalid_position[0, 1]).all()
    assert torch.isfinite(invalid_position[0, 0]).all()

    bad_type_ids = type_ids.clone()
    bad_type_ids[1, 2] = type_weight.shape[0]
    invalid_type = _launch_fused_packed_bert_embeddings(
        ids, position_ids, bad_type_ids, words, positions,
        type_weight, gamma, beta, 1e-12)
    assert torch.isnan(invalid_type[1, 2]).all()
    assert torch.isfinite(invalid_type[1, 1]).all()


for dimension, group in ((1, 2), (7, 4), (17, 8), (384, 32)):
    check_case(dimension, group)

print('CPU interpreter matched LayerNorm reference for odd and MiniLM dimensions.')
