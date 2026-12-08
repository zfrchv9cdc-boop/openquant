from pathlib import Path

import numpy as np
import pytest

from openquant.research_sparse_residual import pack_sparse_residual
from openquant.rust_groupwise import default_library_path
from openquant.rust_sparse_residual import RustSparseResidualPacker


LIBRARY_AVAILABLE = Path(default_library_path()).is_file()


@pytest.fixture
def rust_packer():
    if not LIBRARY_AVAILABLE:
        pytest.skip("optional Rust library has not been built")
    return RustSparseResidualPacker()


@pytest.mark.parametrize("shape", [(7, 384), (13, 1536), (9, 383)])
def test_rust_sparse_packing_matches_numpy_exactly(rust_packer, shape):
    rng = np.random.default_rng(sum(shape))
    weights = rng.normal(size=shape).astype(np.float32)
    importance = rng.uniform(0, 3, size=shape[1]).astype(np.float32)
    if shape[1] == 384:
        weights[0, :8] = 0.0  # Stable ties are resolved by lower feature index.
    expected = pack_sparse_residual(weights, importance=importance)
    actual = rust_packer.pack(weights, importance=importance)

    assert actual.shape == expected.shape
    assert actual.group_size == expected.group_size
    assert actual.entries_per_row == expected.entries_per_row
    np.testing.assert_array_equal(actual.quantized.data, expected.quantized.data)
    np.testing.assert_array_equal(actual.quantized.scales, expected.quantized.scales)
    np.testing.assert_array_equal(actual.indices, expected.indices)
    np.testing.assert_array_equal(actual.values, expected.values)
    assert actual.selected_bytes == expected.selected_bytes


def test_rust_sparse_packing_uses_low_indices_for_score_ties(rust_packer):
    weights = np.zeros((3, 384), dtype=np.float32)
    importance = np.zeros(384, dtype=np.float32)
    expected = pack_sparse_residual(weights, importance=importance, entries=4)
    actual = rust_packer.pack(weights, importance=importance, entries=4)
    np.testing.assert_array_equal(actual.indices, expected.indices)
    np.testing.assert_array_equal(actual.indices[:, 0], np.zeros(3, dtype=np.uint16))


@pytest.mark.parametrize("bad_importance", [
    np.ones(383, dtype=np.float32),
    np.full(384, np.nan, dtype=np.float32),
    np.full(384, -1, dtype=np.float32),
])
def test_rust_sparse_packing_rejects_invalid_importance(rust_packer, bad_importance):
    with pytest.raises(ValueError):
        rust_packer.pack(np.ones((2, 384), dtype=np.float32), importance=bad_importance)


def test_rust_sparse_packing_rejects_invalid_shapes_and_budget(rust_packer):
    with pytest.raises(ValueError):
        rust_packer.pack(np.ones(384, dtype=np.float32))
    with pytest.raises(ValueError):
        rust_packer.pack(np.ones((2, 384), dtype=np.float32), entries=7)
    with pytest.raises(ValueError):
        rust_packer.pack(np.ones((2, 65), dtype=np.float32))


@pytest.mark.parametrize("bad_weights", [
    np.ones((2, 384), dtype=np.float32),
    np.full((2, 384), np.nan, dtype=np.float32),
])
def test_rust_sparse_packing_rejects_nonfinite_weights(rust_packer, bad_weights):
    if np.isfinite(bad_weights).all():
        bad_weights[0, 0] = np.inf
    with pytest.raises(ValueError):
        rust_packer.pack(bad_weights)


def test_rust_sparse_packing_rejects_fp16_residual_overflow(rust_packer):
    weights = np.zeros((1, 64), dtype=np.float32)
    weights[0, 0] = 1_000_000.0
    weights[0, 1] = 71_428.0
    with pytest.raises(ValueError, match="FP16"):
        rust_packer.pack(weights, entries=1)
