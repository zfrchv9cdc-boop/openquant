import os

import numpy as np
import pytest
import torch

from openquant.groupwise import dequantize_int4_groupwise, quantize_int4_groupwise
from openquant.research_sparse_residual import (
    budget_entries,
    pack_sparse_residual,
    sparse_correction,
    sparse_int4_linear_fused,
)


@pytest.mark.parametrize("shape,expected", [
    ((1536, 384), 6),
    ((1536, 1536), 24),
    ((7, 65), 0),
])
def test_budget_entries_is_shape_aware(shape, expected):
    assert budget_entries(shape) == expected


def test_pack_is_exact_budget_and_deterministic():
    rng = np.random.default_rng(12)
    weights = rng.normal(size=(9, 384)).astype(np.float32)
    importance = np.linspace(0.25, 2.0, 384, dtype=np.float32)
    first = pack_sparse_residual(weights, importance=importance)
    second = pack_sparse_residual(weights, importance=importance)
    assert first.entries_per_row == 6
    assert first.selected_bytes == (
        quantize_int4_groupwise(weights, 32).data.nbytes
        + quantize_int4_groupwise(weights, 32).scales.nbytes
    )
    np.testing.assert_array_equal(first.indices, second.indices)
    np.testing.assert_array_equal(first.values, second.values)


@pytest.mark.parametrize("cols,entries", [(384, 6), (1536, 24)])
def test_exact_budget_for_minilm_linear_widths(cols, entries):
    rng = np.random.default_rng(cols)
    weights = rng.normal(size=(2, cols)).astype(np.float32)
    sparse = pack_sparse_residual(weights)
    group32 = quantize_int4_groupwise(weights, 32)
    assert sparse.entries_per_row == entries
    assert sparse.selected_bytes == group32.data.nbytes + group32.scales.nbytes


def test_padded_odd_width_never_exceeds_group32_budget():
    weights = np.arange(5 * 65, dtype=np.float32).reshape(5, 65) / 100
    with pytest.raises(ValueError, match="exceeds the group-32 budget"):
        pack_sparse_residual(weights)


def test_weighted_selection_prefers_large_important_residual():
    weights = np.zeros((2, 384), dtype=np.float32)
    # Make the residual ranking unambiguous after groupwise quantization.
    weights[0, 3] = 0.71
    weights[0, 8] = 0.40
    weights[0, 9] = 0.39
    importance = np.ones(384, dtype=np.float32)
    importance[8] = 100.0
    packed = pack_sparse_residual(weights, importance=importance, entries=1)
    assert int(packed.indices[0, 0]) == 8


def test_zero_importance_has_stable_low_index_ties():
    weights = np.random.default_rng(3).normal(size=(2, 384)).astype(np.float32)
    packed = pack_sparse_residual(weights, importance=np.zeros(384, dtype=np.float32),
                                  entries=2)
    np.testing.assert_array_equal(packed.indices[:, 0], 0)
    np.testing.assert_array_equal(packed.indices[:, 1], 1)


def test_sparse_correction_matches_explicit_indexed_sum():
    x = torch.tensor([[1., 2., 3., 4.], [2., -1., 0.5, 3.]])
    indices = torch.tensor([[0, 3], [1, 2]], dtype=torch.int16)
    values = torch.tensor([[0.5, -2.], [3., 4.]], dtype=torch.float16)
    actual = sparse_correction(x, indices, values)
    expected = torch.tensor([
        [1. * .5 + 4. * -2., 2. * 3. + 3. * 4.],
        [2. * .5 + 3. * -2., -1. * 3. + .5 * 4.],
    ])
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)


def test_sparse_correction_rejects_bad_indices_and_shapes():
    x = torch.ones(2, 4)
    values = torch.ones(2, 1, dtype=torch.float16)
    with pytest.raises(ValueError):
        sparse_correction(x, torch.tensor([[4], [0]], dtype=torch.int16), values)
    with pytest.raises(ValueError):
        sparse_correction(x, torch.tensor([[0]], dtype=torch.int16), values)
    with pytest.raises(ValueError):
        sparse_correction(torch.ones(0, 4), torch.tensor([[0]], dtype=torch.int16),
                          torch.ones(1, 1, dtype=torch.float16))


@pytest.mark.parametrize("bad", [
    np.ones(4, dtype=np.float32),
    np.full((2, 384), np.nan, dtype=np.float32),
])
def test_pack_rejects_invalid_weight_inputs(bad):
    with pytest.raises(ValueError):
        pack_sparse_residual(bad)


def test_pack_rejects_fp16_residual_overflow():
    weights = np.zeros((2, 384), dtype=np.float32)
    weights[0, 0] = 1.0e10
    weights[0, 1] = 7.0e9
    with pytest.raises(ValueError, match="overflow"):
        pack_sparse_residual(weights)


def test_pack_rejects_invalid_importance_and_entry_count():
    weights = np.ones((2, 384), dtype=np.float32)
    with pytest.raises(ValueError):
        pack_sparse_residual(weights, importance=np.ones(383))
    with pytest.raises(ValueError):
        pack_sparse_residual(weights, importance=np.full(384, np.nan))
    with pytest.raises(ValueError):
        pack_sparse_residual(weights, entries=7)


@pytest.mark.skipif(
    os.environ.get("OPENQUANT_RUN_SPARSE_GPU") != "1",
    reason="opt-in GPU test; set OPENQUANT_RUN_SPARSE_GPU=1",
)
def test_fused_sparse_kernel_matches_dequantized_reference():
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(7)
    n, k = 17, 64
    weights = rng.normal(size=(n, k)).astype(np.float32)
    q = pack_sparse_residual(weights, importance=np.ones(k, dtype=np.float32),
                             entries=budget_entries((n, k)))
    x = torch.from_numpy(rng.normal(size=(3, k)).astype(np.float32)).cuda().half()
    packed = torch.from_numpy(q.quantized.data.copy()).cuda()
    scales = torch.from_numpy(q.quantized.scales.copy()).cuda()
    indices = torch.from_numpy(q.indices.copy()).cuda()
    values = torch.from_numpy(q.values.copy()).cuda()
    actual = sparse_int4_linear_fused(
        x, packed, scales, indices, values, n, 64,
    )
    restored = torch.from_numpy(dequantize_int4_groupwise(q.quantized).copy()).cuda().half()
    reference = x @ restored.T
    reference = reference + sparse_correction(x, indices, values)
    torch.testing.assert_close(actual, reference.float(), rtol=0.03, atol=0.03)
