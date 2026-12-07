import pytest
import numpy as np

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("datasets")
pytest.importorskip("transformers")
pytest.importorskip("scipy")

from torch import nn

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Linear
from research_fused_int4_io_gpu import evaluate_fused_io_screen
from research_fused_int4_io_gpu import (
    configure_unfused_openquant_baseline,
    enable_fused_io,
)


def make_results(candidate_ratios=(0.89, 1.00, 1.02), delta_intervals=((-0.2, -0.1), (-0.01, 0.01), (-0.01, 0.01))):
    rows = []
    for shape, ratio, interval in zip(((1, 16), (4, 32), (8, 64)), candidate_ratios, delta_intervals):
        base_ms = 1.0
        rows.append({
            "shape": list(shape),
            "cuda_graph": {
                "openquant": {"status": "captured", "median_ms": base_ms,
                              "replay_validation": {"status": "passed"}},
                "fused_int4_io": {"status": "captured", "median_ms": ratio * base_ms,
                                  "replay_validation": {"status": "passed"}},
            },
            "graph_delta_vs_openquant": {
                "fused_int4_io": {"paired_median_bootstrap_95pct_ms": list(interval)}
            },
        })
    return rows


def test_screen_requires_three_shapes_and_quality_interval():
    quality = {"spearman_delta_component_bootstrap_95pct": [-0.005, 0.003]}
    assert evaluate_fused_io_screen(make_results()[:2], quality)["status"] == "inconclusive"
    assert evaluate_fused_io_screen(make_results(), {})["status"] == "inconclusive"


def test_screen_passes_only_with_quality_and_significant_speed_gate():
    quality = {"spearman_delta_component_bootstrap_95pct": [-0.005, 0.003]}
    result = evaluate_fused_io_screen(make_results(), quality)
    assert result["status"] == "pass"


def test_screen_fails_quality_loss_and_regression_gate():
    bad_quality = {"spearman_delta_component_bootstrap_95pct": [-0.02, 0.001]}
    assert evaluate_fused_io_screen(make_results(), bad_quality)["status"] == "fail"
    quality = {"spearman_delta_component_bootstrap_95pct": [-0.005, 0.003]}
    slow = make_results(candidate_ratios=(0.89, 1.06, 1.00))
    assert evaluate_fused_io_screen(slow, quality)["status"] == "fail"


def test_screen_does_not_call_uncertain_speed_a_pass():
    quality = {"spearman_delta_component_bootstrap_95pct": [-0.005, 0.003]}
    uncertain = make_results(delta_intervals=((-0.2, 0.01), (-0.01, 0.01), (-0.01, 0.01)))
    assert evaluate_fused_io_screen(uncertain, quality)["status"] == "fail"


def make_packed_model(count):
    modules = []
    for seed in range(count):
        original = nn.Linear(4, 4)
        with torch.no_grad():
            original.weight.copy_(torch.from_numpy(
                np.random.default_rng(seed).normal(size=(4, 4)).astype(np.float32)))
        quantized = quantize_int4_groupwise(original.weight.detach().numpy(), 2)
        modules.append(PackedInt4Linear(original, quantized.data, quantized.scales,
                                        quantized.shape, 2))
    return nn.Sequential(*modules)


def test_enable_fused_io_requires_and_sets_full_packed_layer_coverage():
    model = make_packed_model(37)
    paths = enable_fused_io(model)
    assert len(paths) == 37
    assert all(model.get_submodule(path).fuse_output for path in paths)
    assert all(model.get_submodule(path).fuse_activation_cast for path in paths)


def test_enable_fused_io_rejects_partial_layer_inventory():
    with pytest.raises(ValueError, match="expected 37"):
        enable_fused_io(make_packed_model(36))


def test_experiment_baseline_explicitly_disables_both_fusions():
    model = nn.Sequential(*make_packed_model(37))
    paths = configure_unfused_openquant_baseline(model)
    assert len(paths) == 37
    assert all(not model.get_submodule(path).fuse_output for path in paths)
    assert all(not model.get_submodule(path).fuse_activation_cast for path in paths)

