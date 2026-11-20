import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("datasets")
pytest.importorskip("transformers")
pytest.importorskip("triton")
pytest.importorskip("safetensors")

import torch

from research_bnb_baseline import (
    bnb_module_storage,
    bnb_quant_state_bytes,
    component_correlation_deltas,
    exclude_sentence_overlap,
    openquant_module_storage,
    paired_correlation_deltas,
    paired_metrics,
    pair_scores,
    sentence_components,
    validate_layer_names,
)


def _embeddings(scores):
    rows = []
    for value in scores:
        value = float(value)
        rows.extend(([1.0, 0.0], [value, (1.0 - value * value) ** 0.5]))
    return torch.tensor(rows, dtype=torch.float32)


def test_layer_names_require_four_unique_nonempty_paths():
    names = [f"encoder.layer.{i}.intermediate.dense" for i in (0, 2, 4, 5)]
    assert validate_layer_names(names) == names
    with pytest.raises(ValueError):
        validate_layer_names(names[:3])
    with pytest.raises(ValueError):
        validate_layer_names(names[:3] + [names[0]])
    with pytest.raises(ValueError):
        validate_layer_names(names[:3] + [""])


def test_pair_scores_are_consecutive_cosines():
    value = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 0.],
                          [1., 0.], [0.6, 0.8]])
    np.testing.assert_allclose(pair_scores(value), [0., 0., 0.6])


def test_paired_metrics_report_quality_and_drift():
    labels = [0.1, 0.2, 0.3, 0.4, 0.5]
    reference = _embeddings(labels)
    candidate = _embeddings([0.12, 0.18, 0.31, 0.39, 0.5])
    result = paired_metrics(labels, reference, candidate, seed=7, draws=128)
    assert result["pair_count"] == 5
    assert result["reference_spearman"] == pytest.approx(1.0)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["paired_cosine_drift_mae"] == pytest.approx(0.012)
    assert result["paired_cosine_drift_mean_bootstrap_95pct"][0] <= result["paired_cosine_drift_mean_bootstrap_95pct"][1]


def test_paired_metrics_reject_mismatched_or_nonfinite_data():
    embeddings = _embeddings([0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        paired_metrics([0.1, 0.2], embeddings, embeddings)
    bad = embeddings.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        pair_scores(bad)
    with pytest.raises(ValueError):
        paired_metrics([1.0, 1.0, 1.0], embeddings, embeddings)


def test_paired_correlation_bootstrap_is_deterministic_and_chunked():
    labels = np.linspace(0.05, 0.95, 20)
    baseline = labels + np.sin(np.arange(20)) * 0.03
    candidate = labels + np.cos(np.arange(20)) * 0.04
    first = paired_correlation_deltas(
        labels, baseline, candidate, seed=19, draws=128, chunk_draws=16
    )
    second = paired_correlation_deltas(
        labels, baseline, candidate, seed=19, draws=128, chunk_draws=7
    )
    assert first["direction"] == "candidate_minus_baseline"
    assert first["pair_count"] == 20
    assert first["pearson_delta_bootstrap_95pct"] == pytest.approx(
        second["pearson_delta_bootstrap_95pct"]
    )
    assert first["spearman_delta_bootstrap_95pct"] == pytest.approx(
        second["spearman_delta_bootstrap_95pct"]
    )
    assert first["pearson_delta_bootstrap_95pct"][0] <= first["pearson_delta"]
    assert first["pearson_delta"] <= first["pearson_delta_bootstrap_95pct"][1]


def test_paired_correlation_bootstrap_rejects_invalid_arrays():
    with pytest.raises(ValueError):
        paired_correlation_deltas([1, 2, 3], [1, 2], [2, 3, 4])
    with pytest.raises(ValueError):
        paired_correlation_deltas([1, 1, 1], [1, 2, 3], [1, 2, 3])


def test_sickr_overlap_exclusion_normalizes_case_and_whitespace():
    calibration = [{"sentence1": " A   sentence ", "sentence2": "Another"}]
    evaluation = [
        {"sentence1": "a sentence", "sentence2": "new one"},
        {"sentence1": "third", "sentence2": "fourth"},
    ]
    kept, removed = exclude_sentence_overlap(calibration, evaluation)
    assert removed == 1
    assert kept == [evaluation[1]]


def test_sentence_components_and_paired_component_bootstrap():
    rows = [
        {"sentence1": "a", "sentence2": "b"},
        {"sentence1": " B ", "sentence2": "c"},
        {"sentence1": "d", "sentence2": "e"},
        {"sentence1": "f", "sentence2": "g"},
        {"sentence1": "x", "sentence2": "y"},
    ]
    groups = sentence_components(rows)
    assert sorted(sorted(group.tolist()) for group in groups) == [[0, 1], [2], [3], [4]]
    labels = np.array([0.1, 0.2, 0.35, 0.6, 0.8])
    base = np.array([0.13, 0.19, 0.37, 0.58, 0.75])
    candidate = np.array([0.11, 0.22, 0.34, 0.62, 0.83])
    first = component_correlation_deltas(labels, base, candidate, groups, seed=12, draws=64)
    second = component_correlation_deltas(labels, base, candidate, groups, seed=12, draws=64)
    assert first == second
    assert first["resampling_unit"].startswith("connected components")
    assert first["pair_count"] == 5
    assert first["component_count"] == 4
    assert first["pearson_delta_component_bootstrap_95pct"][0] <= first["pearson_delta_component_bootstrap_95pct"][1]
    assert first["spearman_delta_component_bootstrap_95pct"][0] <= first["spearman_delta_component_bootstrap_95pct"][1]


def test_component_bootstrap_rejects_incomplete_partition():
    with pytest.raises(ValueError):
        component_correlation_deltas([1, 2, 3], [1, 2, 3], [1, 2, 3], [np.array([0, 1])])


def test_bnb_quant_state_byte_accounting_includes_nested_tensors_and_metadata():
    state = {
        "weight": torch.zeros(10, dtype=torch.uint8),
        "bias": torch.zeros(2, dtype=torch.float16),
        "weight.absmax": torch.zeros(3, dtype=torch.float32),
        "weight.quant_map": torch.zeros(16, dtype=torch.float32),
        "weight.nested_absmax": torch.zeros(2, dtype=torch.float32),
        "weight.nested_quant_map": torch.zeros(16, dtype=torch.float32),
        "weight.quant_state.bitsandbytes__nf4": torch.zeros(20, dtype=torch.uint8),
    }
    result = bnb_quant_state_bytes(state)
    assert result == {
        "primary_absmax": 12,
        "primary_codebook": 64,
        "nested_absmax": 8,
        "nested_codebook": 64,
        "packed_metadata": 20,
        "other_quant_state": 0,
        "total": 168,
        "tensor_count": 5,
    }
    with pytest.raises(ValueError):
        bnb_quant_state_bytes({"weight": torch.zeros(1)})


def test_bnb_module_storage_uses_state_dict_tensor_bytes():
    class FakeQuantState:
        quant_type = "nf4"

    class FakeWeight:
        quant_state = FakeQuantState()

    class FakeModule:
        weight = FakeWeight()

        def state_dict(self):
            return {
                "weight": torch.zeros(10, dtype=torch.uint8),
                "bias": torch.zeros(2, dtype=torch.float16),
                "weight.absmax": torch.zeros(3, dtype=torch.float32),
                "weight.quant_map": torch.zeros(16, dtype=torch.float32),
                "weight.quant_state.bitsandbytes__nf4": torch.zeros(4, dtype=torch.uint8),
            }

    result = bnb_module_storage(FakeModule())
    assert result["packed_weight_bytes"] == 10
    assert result["bias_bytes"] == 4
    assert result["quant_state"]["total"] == 80
    assert result["total_layer_bytes"] == 94


def test_openquant_storage_includes_packed_data_scales_and_bias():
    class Q:
        data = np.zeros(12, dtype=np.uint8)
        scales = np.zeros((2, 3), dtype=np.float32)

    result = openquant_module_storage(Q(), torch.zeros(2, dtype=torch.float16))
    assert result == {
        "packed_weight_bytes": 12,
        "scale_bytes": 24,
        "bias_bytes": 4,
        "total_layer_bytes": 40,
    }
