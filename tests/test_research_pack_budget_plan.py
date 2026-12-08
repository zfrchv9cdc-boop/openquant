import pytest

from research_pack_budget_plan import select_raw_layers


def make_plan():
    return {
        "status": "experimental_estimate_not_converted",
        "layers": [
            {"layer": "encoder.layer.0.intermediate.dense", "choice": "original"},
            {"layer": "encoder.layer.5.intermediate.dense", "choice": "int4"},
        ],
    }


def make_measurements():
    return {"candidates": [
        {"layer": "encoder.layer.0.intermediate.dense",
         "packed_array_bytes": 368640, "dense_weight_bytes": 2359296},
        {"layer": "encoder.layer.5.intermediate.dense",
         "packed_array_bytes": 368640, "dense_weight_bytes": 2359296},
    ]}


def test_plan_preserves_the_selected_raw_layer():
    result = select_raw_layers(make_plan(), make_measurements())
    assert result["planned_raw_layers"] == ["encoder.layer.0.intermediate.dense"]
    assert result["selected_raw_layers"] == result["planned_raw_layers"]
    assert result["is_equal_byte_swap"] is False


def test_equal_byte_swap_accepts_same_shape_candidate():
    result = select_raw_layers(
        make_plan(), make_measurements(), "encoder.layer.5.intermediate.dense")
    assert result["selected_raw_layers"] == ["encoder.layer.5.intermediate.dense"]
    assert result["is_equal_byte_swap"] is True


@pytest.mark.parametrize("override,match", [
    ("unknown.layer", "one of the measured"),
    ("encoder.layer.0.attention.self.query", "one of the measured"),
])
def test_swap_rejects_unmeasured_or_unlisted_layer(override, match):
    with pytest.raises(ValueError, match=match):
        select_raw_layers(make_plan(), make_measurements(), override)


def test_swap_rejects_unequal_storage_costs():
    measurements = make_measurements()
    measurements["candidates"][1]["dense_weight_bytes"] = 589824
    with pytest.raises(ValueError, match="equal packed and dense"):
        select_raw_layers(
            make_plan(), measurements, "encoder.layer.5.intermediate.dense")


def test_duplicate_candidate_layers_are_rejected():
    measurements = make_measurements()
    measurements["candidates"].append(dict(measurements["candidates"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        select_raw_layers(make_plan(), measurements)
