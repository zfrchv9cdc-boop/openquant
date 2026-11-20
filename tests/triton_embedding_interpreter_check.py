"""Run via TRITON_INTERPRET=1; validates kernel math on CPU, not CUDA."""
import numpy as np
import torch
import triton
from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.research_fused_embedding import _packed_embedding_kernel

for dimension, group in ((1, 2), (7, 4), (8, 4), (17, 8), (384, 32)):
    weights = np.random.default_rng(dimension).normal(size=(5, dimension)).astype(np.float32)
    weights[0] = 0
    q = quantize_int4_groupwise(weights, group)
    padded = ((dimension + group - 1) // group) * group
    packed = torch.from_numpy(q.data.reshape(5, padded // 2).copy())
    scales = torch.from_numpy(q.scales.copy())
    all_ids = torch.tensor([4, 0, 2, 2, -1, 5], dtype=torch.int64)
    for count in (1, 3, 6):
        ids = all_ids[:count]
        for dtype in (torch.float32, torch.float16):
            output = torch.empty((count, dimension), dtype=dtype)
            _packed_embedding_kernel[(triton.cdiv(output.numel(), 256),)](
                ids, packed, scales, output, count, dimension, padded, 5, group, 256, num_warps=4)
            valid_count = min(count, 4)
            expected = dequantize_int4_groupwise(q)[ids[:valid_count].numpy()]
            np.testing.assert_array_equal(output[:valid_count].numpy(), expected.astype(output.numpy().dtype))
            if count > 4:
                assert torch.isnan(output[4:]).all().item()
print('CPU Triton interpreter cases passed; CUDA is not validated')
