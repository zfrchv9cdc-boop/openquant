import pytest

for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)

import numpy as np
import torch
from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Embedding
from research_embedding_profile import numpy_decode, profile_lookup


@pytest.mark.parametrize('dimension,group', [(1, 2), (7, 4), (8, 4), (17, 8)])
def test_independent_decoder_handles_odd_shapes_and_repeated_ids(dimension, group):
    weight = np.linspace(-1, 1, 3 * dimension, dtype=np.float32).reshape(3, dimension)
    weight[0] = 0
    q = quantize_int4_groupwise(weight, group)
    padded = ((dimension + group - 1) // group) * group
    packed = q.data.reshape(3, padded // 2)
    ids = np.array([[2, 0, 2], [1, 1, 0]], dtype=np.int64)
    result = numpy_decode(ids, packed, q.scales, dimension, group)
    np.testing.assert_array_equal(result, dequantize_int4_groupwise(q)[ids])
    layer = PackedInt4Embedding(torch.nn.Embedding(3, dimension), q.data, q.scales, q.shape, group)
    profile = profile_lookup(layer, torch.from_numpy(ids))
    assert profile['max_abs_error_vs_numpy'] == 0.0
    assert profile['output_shape'] == [2, 3, dimension]
    assert profile['profiled_operator_calls_including_nested'] > 0


@pytest.mark.parametrize('indices', [np.array([-1]), np.array([3]), np.array([0.5])])
def test_invalid_indices_rejected(indices):
    with pytest.raises(ValueError):
        numpy_decode(indices, np.zeros((3, 2), np.uint8), np.ones((3, 1), np.float32), 4, 4)


def test_invalid_packed_shape_rejected():
    with pytest.raises(ValueError):
        numpy_decode(np.array([0]), np.zeros(3, np.uint8), np.ones((3, 1), np.float32), 4, 4)
