import pytest

from research_rust_checkpoint_compare import paired_speedup_summary


def test_paired_speedup_summary_is_deterministic_and_reports_medians():
    result = paired_speedup_summary(
        [0.20, 0.18, 0.22], [0.10, 0.09, 0.11], seed=17, draws=2000)

    assert result["paired_speedups_numpy_over_rust"] == [2.0, 2.0, 2.0]
    assert result["median_paired_speedup"] == 2.0
    assert result["median_numpy_seconds"] == 0.20
    assert result["median_rust_seconds"] == 0.10
    assert result["paired_speedup_median_bootstrap_95pct"] == [2.0, 2.0]
    assert result == paired_speedup_summary(
        [0.20, 0.18, 0.22], [0.10, 0.09, 0.11], seed=17, draws=2000)


@pytest.mark.parametrize("numpy_seconds,rust_seconds,seed,draws", [
    ([0.1, 0.2], [0.05, 0.1], 1, 2000),
    ([0.1, 0.2, 0.3], [0.05, 0.1], 1, 2000),
    ([0.1, float("nan"), 0.3], [0.05, 0.1, 0.15], 1, 2000),
    ([0.1, 0.2, 0.3], [0.05, 0.1, 0.15], 1, 999),
])
def test_paired_speedup_summary_rejects_invalid_samples(
        numpy_seconds, rust_seconds, seed, draws):
    with pytest.raises(ValueError):
        paired_speedup_summary(numpy_seconds, rust_seconds, seed, draws)
