import numpy as np
import pytest

# The research module depends on the full model-evaluation stack; skip cleanly
# on minimal package installs before importing it.
pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("safetensors")

from research_residual_sickr import (
    assert_within_g32_budget,
    component_pearson_delta_interval,
    filter_exact_calibration_overlap,
    sentence_components,
    sentence_reuse_summary,
)


def test_byte_budget_accepts_equal_or_smaller_variants():
    assert_within_g32_budget(
        {"int4_g32": 100, "int4_g64": 90, "g64_weighted_residual": 99},
        {"int4_g32": 1000, "int4_g64": 990, "g64_weighted_residual": 999},
    )


def test_byte_budget_rejects_any_variant_over_g32():
    with pytest.raises(ValueError, match="selected-weight"):
        assert_within_g32_budget({"int4_g32": 100, "residual": 101})
    with pytest.raises(ValueError, match="model tensor"):
        assert_within_g32_budget(
            {"int4_g32": 100, "residual": 90},
            {"int4_g32": 1000, "residual": 1001},
        )


def test_exact_calibration_sentence_overlap_filter():
    calibration = [{"sentence1": "A repeated sentence", "sentence2": "calibration"}]
    evaluation = [
        {"sentence1": " a  REPEATED sentence ", "sentence2": "new", "score": 1.0},
        {"sentence1": "other one", "sentence2": "other two", "score": 2.0},
    ]
    kept, removed = filter_exact_calibration_overlap(calibration, evaluation)
    assert removed == 1
    assert kept == [evaluation[1]]


def test_sentence_reuse_summary_exposes_pair_dependence():
    rows = [
        {"sentence1": "shared", "sentence2": "one"},
        {"sentence1": "shared", "sentence2": "two"},
    ]
    assert sentence_reuse_summary(rows) == {
        "unique_normalized_sentence_count": 3,
        "repeated_normalized_sentence_count": 1,
        "pairs_containing_repeated_sentences": 2,
        "sentence_connected_component_count": 1,
        "largest_sentence_component_pairs": 2,
        "largest_sentence_component_pair_share": 1.0,
    }


def test_component_pearson_bootstrap_resamples_dependency_clusters():
    labels = np.arange(31, dtype=float)
    rows = [{"sentence1": f"left {i}", "sentence2": f"right {i}"} for i in range(len(labels))]
    groups = sentence_components(rows)
    ci = component_pearson_delta_interval(
        labels, labels[::-1], labels, groups, seed=7, draws=41, chunk_draws=9
    )
    assert ci == pytest.approx([2.0, 2.0], abs=1e-12)
    assert ci == component_pearson_delta_interval(
        labels, labels[::-1], labels, groups, seed=7, draws=41, chunk_draws=9
    )


def test_component_pearson_bootstrap_rejects_invalid_partition():
    with pytest.raises(ValueError, match="partition"):
        component_pearson_delta_interval(
            np.arange(5), np.arange(5), np.arange(5), [np.array([0, 1, 2, 3])]
        )
