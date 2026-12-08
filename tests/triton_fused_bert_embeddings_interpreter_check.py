"""Run the fused BERT embedding kernel with TRITON_INTERPRET=1."""

import numpy as np
import torch
from openquant.groupwise import dequantize_int4_groupwise, quantize_int4_groupwise
from openquant.research_fused_bert_embeddings import _fused_bert_embeddings_kernel

rng = np.random.default_rng(1208)
dimension, word_group, position_group = 7, 4, 4
word = rng.normal(size=(5, dimension)).astype(np.float32)
position = rng.normal(size=(3, dimension)).astype(np.float32)
word[0] = 0
position[0] = 0
word_q = quantize_int4_groupwise(word, word_group)
position_q = quantize_int4_groupwise(position, position_group)
word_padded = ((dimension + word_group - 1) // word_group) * word_group
position_padded = ((dimension + position_group - 1) // position_group) * position_group
word_packed = torch.from_numpy(word_q.data.reshape(5, word_padded // 2).copy())
position_packed = torch.from_numpy(position_q.data.reshape(3, position_padded // 2).copy())
word_scales = torch.from_numpy(word_q.scales.copy())
position_scales = torch.from_numpy(position_q.scales.copy())
token_weight = torch.from_numpy(rng.normal(size=(2, dimension)).astype(np.float32))
gamma = torch.from_numpy(rng.normal(size=(dimension,)).astype(np.float32))
beta = torch.from_numpy(rng.normal(size=(dimension,)).astype(np.float32))
input_ids = torch.tensor([[4, 0, 2], [1, 2, 3]], dtype=torch.int64)
position_ids = torch.tensor([0, 1, 2], dtype=torch.int64)
type_ids = torch.tensor([0, 1, 0], dtype=torch.int64)


def run(words=input_ids, positions=position_ids, types=type_ids):
    output = torch.empty((6, dimension), dtype=torch.float32)
    _fused_bert_embeddings_kernel[(6,)](
        words.reshape(-1), positions, types,
        word_packed, word_scales, position_packed, position_scales,
        token_weight, gamma, beta, output,
        6, dimension, 3, word_padded, position_padded, word_group, position_group,
        5, 3, 2, False, False, 8, 1e-12, False, num_warps=4,
    )
    return output.reshape(2, 3, dimension)


output = run()
word_decoded = torch.from_numpy(dequantize_int4_groupwise(word_q))[input_ids.numpy()]
position_decoded = torch.from_numpy(dequantize_int4_groupwise(position_q))[position_ids.numpy()][None]
position_decoded = position_decoded.expand(2, -1, -1)
types = token_weight[type_ids].unsqueeze(0).expand(2, -1, -1)
expected = torch.nn.functional.layer_norm(
    word_decoded + position_decoded + types, (dimension,), gamma, beta, 1e-12)
torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-5)

bad_words = input_ids.clone()
bad_words[0, 0] = 5
invalid_word = run(words=bad_words)
assert torch.isnan(invalid_word[0, 0]).all()
assert torch.isfinite(invalid_word[0, 1:]).all()
assert torch.isfinite(invalid_word[1]).all()

bad_positions = position_ids.clone()
bad_positions[1] = 3
invalid_position = run(positions=bad_positions)
assert torch.isnan(invalid_position[:, 1]).all()
assert torch.isfinite(invalid_position[:, [0, 2]]).all()

bad_types = type_ids.clone()
bad_types[2] = 2
invalid_type = run(types=bad_types)
assert torch.isnan(invalid_type[:, 2]).all()
assert torch.isfinite(invalid_type[:, :2]).all()
print("TRITON fused BERT embedding interpreter check passed")
