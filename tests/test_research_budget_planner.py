import pytest
from research_budget_planner import plan


def row(name, packed, dense, error):
    return {"layer": name, "packed_array_bytes": packed,
            "dense_weight_bytes": dense, "calibration_pair_mae": error}


def test_optimal_allocation_and_budget():
    rows = [row("a", 2, 5, .3), row("b", 2, 5, .1)]
    result = plan(rows, 7)
    assert [x["choice"] for x in result["layers"]] == ["original", "int4"]
    assert result["planned_weight_array_bytes"] == 7
    assert result["estimated_sum_of_individual_pair_mae"] == pytest.approx(.1)


def test_all_packed_and_all_original():
    rows = [row("a", 2, 5, .3), row("b", 2, 5, .1)]
    assert all(x["choice"] == "int4" for x in plan(rows, 4)["layers"])
    assert all(x["choice"] == "original" for x in plan(rows, 10)["layers"])


@pytest.mark.parametrize("rows,budget", [([], 0), ([row("a", 2, 5, .1)], 1),
    ([row("a", 2, 5, float('nan'))], 3), ([row("a", 2, 5, .1)] * 2, 20),
    ([row("a", -1, 5, .1)], 10), ([row("a", 2, 5, .1)], -1)])
def test_invalid_inputs(rows, budget):
    with pytest.raises(ValueError):
        plan(rows, budget)
