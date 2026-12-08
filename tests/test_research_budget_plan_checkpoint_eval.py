import numpy as np
import pytest

for dependency in ("torch", "triton", "transformers", "datasets", "scipy", "safetensors"):
    pytest.importorskip(dependency)

from research_budget_plan_checkpoint_eval import compare_quality, task_metrics, validate_equal_storage


def test_task_metrics_tracks_order_and_rejects_constant_scores():
    labels = np.linspace(0.0, 1.0, 10)
    assert task_metrics(labels, labels)["spearman"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="nonconstant"):
        task_metrics(labels, np.ones_like(labels))


def test_paired_quality_comparison_uses_same_size_clustered_control():
    labels = np.linspace(0.0, 1.0, 60)
    reference = labels + 0.02 * np.sin(np.arange(60) * 0.7)
    control = reference + 0.04
    candidate = reference + 0.01
    components = [np.arange(start, start + 3) for start in range(0, 60, 3)]

    result = compare_quality(
        labels, reference, control, candidate, components, seed=19, draws=100)

    assert result["direction"] == "candidate_minus_baseline"
    assert result["pair_score_mae_delta"] == pytest.approx(-0.03, abs=1e-12)
    assert result["pair_score_mae_delta_component_bootstrap_95pct"][1] < 0
    assert result["pair_error_decision"] == "lower_pair_score_error"
    assert result["task_spearman_delta_component_bootstrap_95pct"]
    assert result["component_count"] == 20


def test_paired_quality_comparison_rejects_mismatched_or_nonfinite_scores():
    labels = np.linspace(0.0, 1.0, 12)
    components = [np.arange(0, 4), np.arange(4, 8), np.arange(8, 12)]
    with pytest.raises(ValueError, match="matching and finite"):
        compare_quality(labels, labels, labels[:-1], labels, components, seed=1, draws=100)
    bad = labels.copy()
    bad[2] = np.nan
    with pytest.raises(ValueError, match="matching and finite"):
        compare_quality(labels, labels, labels, bad, components, seed=1, draws=100)

def test_equal_storage_gate_reports_eight_byte_header_difference():
    planned = {
        "checkpoint_file_bytes": 1000,
        "model_unique_tensor_storage_bytes": 900,
        "manifest_bytes": 208,
        "checkpoint_and_manifest_bytes": 1208,
    }
    control = {
        "checkpoint_file_bytes": 1008,
        "model_unique_tensor_storage_bytes": 900,
        "manifest_bytes": 208,
        "checkpoint_and_manifest_bytes": 1216,
    }

    result = validate_equal_storage(planned, control)

    assert result["model_tensor_storage_bytes_equal"] is True
    assert result["checkpoint_file_bytes_delta_planned_minus_control"] == -8
    assert result["manifest_bytes_delta_planned_minus_control"] == 0
    assert result["checkpoint_and_manifest_bytes_delta_planned_minus_control"] == -8


@pytest.mark.parametrize("key", ["model_unique_tensor_storage_bytes"])
def test_equal_storage_gate_rejects_different_executable_storage(key):
    planned = {
        "checkpoint_file_bytes": 1000,
        "model_unique_tensor_storage_bytes": 900,
        "manifest_bytes": 208,
        "checkpoint_and_manifest_bytes": 1208,
    }
    control = dict(planned)
    control[key] += 1
    with pytest.raises(ValueError, match="model tensor storage"):
        validate_equal_storage(planned, control)