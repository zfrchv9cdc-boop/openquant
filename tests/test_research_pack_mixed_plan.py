import pytest

from research_pack_mixed_plan import select_preserved_layers


@pytest.fixture
def report():
    return {
        "calibration_plan": {"layers": [
            {"layer": "encoder.layer.0.attention.self.query"},
            {"layer": "encoder.layer.5.attention.self.query"},
        ]},
        "results": {
            "pairwise_planned": {"quantized_layers": [
                "encoder.layer.5.attention.self.query"]},
            "independent_absolute_sum": {"quantized_layers": [
                "encoder.layer.0.attention.self.query"]},
        },
    }


def test_plan_outputs_select_one_of_equal_shape_calibration_layers(report):
    assert select_preserved_layers(report, "pairwise_planned") == [
        "encoder.layer.0.attention.self.query"]
    assert select_preserved_layers(report, "independent_absolute_sum") == [
        "encoder.layer.5.attention.self.query"]


def test_control_keeps_unmeasured_same_architecture_query(report):
    assert select_preserved_layers(report, "unmeasured_query3") == [
        "encoder.layer.3.attention.self.query"]


def test_invalid_plan_variant_or_missing_choices_fail(report):
    with pytest.raises(ValueError):
        select_preserved_layers(report, "uniform_int4")
    report["results"]["pairwise_planned"]["quantized_layers"] = []
    with pytest.raises(ValueError, match="expects exactly one"):
        select_preserved_layers(report, "pairwise_planned")
