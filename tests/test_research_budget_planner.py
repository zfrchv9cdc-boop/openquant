import pytest
import itertools
import random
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


def test_random_small_cases_match_exhaustive_optimum():
    rng = random.Random(314159)
    for _ in range(100):
        rows = [row(str(i), rng.randint(1, 8), rng.randint(2, 12), rng.randint(0, 20) / 10)
                for i in range(5)]
        budget = rng.randint(5, 50)
        feasible = []
        for choices in itertools.product((0, 1), repeat=len(rows)):
            size = sum(r['dense_weight_bytes'] if c else r['packed_array_bytes'] for r, c in zip(rows, choices))
            error = sum(0 if c else r['calibration_pair_mae'] for r, c in zip(rows, choices))
            if size <= budget:
                feasible.append((error, size))
        if not feasible:
            with pytest.raises(ValueError):
                plan(rows, budget)
        else:
            result = plan(rows, budget)
            best_error = min(v[0] for v in feasible)
            assert result['estimated_sum_of_individual_pair_mae'] == pytest.approx(best_error)
            assert result['planned_weight_array_bytes'] <= budget


@pytest.mark.parametrize("rows,budget", [([], 0), ([row("a", 2, 5, .1)], 1),
    ([row("a", 2, 5, float('nan'))], 3), ([row("a", 2, 5, .1)] * 2, 20),
    ([row("a", -1, 5, .1)], 10), ([row("a", 2, 5, .1)], -1)])
def test_invalid_inputs(rows, budget):
    with pytest.raises(ValueError):
        plan(rows, budget)
