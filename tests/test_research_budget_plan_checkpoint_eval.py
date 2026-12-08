import numpy as np
import pytest

for dependency in ("torch", "triton", "transformers", "datasets", "scipy", "safetensors"):
    pytest.importorskip(dependency)

from research_budget_plan_checkpoint_eval import compare_quality, task_metrics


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
