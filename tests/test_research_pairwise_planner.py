import itertools
import json
import random

import pytest

from research_pairwise_planner import load_measurements, plan
from research_pairwise_validate import paired_spearman_comparisons, sample_indices


def candidate(name, packed, dense, delta):
    return {"layer": name, "packed_bytes": packed, "dense_bytes": dense,
            "score_delta": delta}


def test_signed_effects_allow_pair_cancellation_under_budget():
    rows = [candidate("a", 2, 5, [0.4, -0.2]),
            candidate("b", 2, 5, [-0.4, 0.2])]
    result = plan(rows, 4)
    assert [row["choice"] for row in result["layers"]] == ["int4", "int4"]
    assert result["predicted_paired_score_mae"] == pytest.approx(0)


def test_measured_pair_term_can_reverse_first_order_decision():
    rows = [candidate("a", 2, 5, [0.1, 0.1]),
            candidate("b", 2, 5, [0.1, 0.1])]
    first_order = plan(rows, 4)
    corrected = plan(rows, 4, [{"layers": ["a", "b"], "score_delta": [-0.2, -0.2]}])
    assert first_order["predicted_paired_score_mae"] == pytest.approx(0.2)
    assert corrected["predicted_paired_score_mae"] == pytest.approx(0)


def test_exact_search_matches_exhaustive_feasible_optimum():
    rng = random.Random(2871)
    for _ in range(40):
        rows = [candidate(str(i), rng.randint(1, 4), rng.randint(5, 8),
                          [rng.randint(-5, 5) / 10 for _ in range(7)]) for i in range(5)]
        terms = [{"layers": [str(i), str(j)],
                  "score_delta": [rng.randint(-3, 3) / 20 for _ in range(7)]}
                 for i, j in itertools.combinations(range(5), 2)]
        budget = rng.randint(10, 35)
        scored = []
        for bits in itertools.product((0, 1), repeat=5):
            size = sum(r["dense_bytes"] if keep else r["packed_bytes"]
                       for r, keep in zip(rows, bits))
            if size > budget:
                continue
            selected = {r["layer"] for r, keep in zip(rows, bits) if not keep}
            predicted = [0.0] * 7
            for r in rows:
                if r["layer"] in selected:
                    predicted = [a + b for a, b in zip(predicted, r["score_delta"])]
            for term in terms:
                if set(term["layers"]) <= selected:
                    predicted = [a + b for a, b in zip(predicted, term["score_delta"])]
            mae = sum(map(abs, predicted)) / len(predicted)
            scored.append((mae, size, bits))
        if not scored:
            with pytest.raises(ValueError, match="budget"):
                plan(rows, budget, terms)
            continue
        result = plan(rows, budget, terms)
        assert result["predicted_paired_score_mae"] == pytest.approx(min(scored)[0])
        assert result["planned_candidate_bytes"] == min(scored)[1]


@pytest.mark.parametrize("rows,budget,terms", [
    ([], 0, []),
    ([candidate("a", 2, 4, [0.1])], -1, []),
    ([candidate("a", 2, 4, [0.1]), candidate("a", 3, 4, [0.2])], 8, []),
    ([candidate("a", 2, 4, [float("nan")])], 4, []),
    ([candidate("a", 2, 4, [0.1]), candidate("b", 2, 4, [0.1, 0.2])], 8, []),
    ([candidate("a", 2, 4, [0.1]), candidate("b", 2, 4, [0.1])], 8,
     [{"layers": ["a", "missing"], "score_delta": [0.0]}]),
    ([candidate("a", 2, 4, [0.1]), candidate("b", 2, 4, [0.1])], 8,
     [{"layers": ["a", "b"], "score_delta": [0.0]},
      {"layers": ["b", "a"], "score_delta": [0.0]}]),
])
def test_invalid_inputs(rows, budget, terms):
    with pytest.raises(ValueError):
        plan(rows, budget, terms)


def test_hard_candidate_limit_prevents_accidental_exponential_search():
    rows = [candidate(str(i), 1, 2, [0.0]) for i in range(21)]
    with pytest.raises(ValueError, match="candidate count"):
        plan(rows, 21)


def test_measurement_loader_aligns_effects_and_rejects_mixed_samples(tmp_path):
    base = {"status": "exploratory_dense_fp32_intervention", "model": "m",
            "checkpoint_sha256": "h", "dataset": "d", "split": "train",
            "dataset_fingerprint": "f", "indices": [2, 5], "seed": 11,
            "group_size": 32, "score_effects": {}, "layer_storage": []}
    reports = []
    for layers, effects, stores in (
        (["a", "b"], {"single_a": [0.1, -0.1], "single_b": [-0.1, 0.1],
                       "interaction": [0.0, 0.0]},
         [{"layer": "a", "packed_bytes": 2, "dense_bytes": 5},
          {"layer": "b", "packed_bytes": 3, "dense_bytes": 7}]),
        (["a", "c"], {"single_a": [0.1, -0.1], "single_b": [0.2, 0.2],
                       "interaction": [0.01, -0.01]},
         [{"layer": "a", "packed_bytes": 2, "dense_bytes": 5},
          {"layer": "c", "packed_bytes": 4, "dense_bytes": 9}]),
    ):
        report = {**base, "layers": layers, "score_effects": effects, "layer_storage": stores}
        path = tmp_path / f"{layers[1]}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        reports.append(str(path))
    candidates, interactions, identity = load_measurements(reports)
    assert [r["layer"] for r in candidates] == ["a", "b", "c"]
    assert len(interactions) == 2
    assert identity[3] == "train"
    with pytest.raises(ValueError, match="identical"):
        second = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
        second["indices"] = [3, 6]
        (tmp_path / "c.json").write_text(json.dumps(second), encoding="utf-8")
        load_measurements(reports)


def test_heldout_sample_selection_is_deterministic_and_subset_only():
    eligible = list(range(10, 30))
    chosen = sample_indices(eligible, 10, 55)
    assert chosen == sample_indices(eligible, 10, 55)
    assert chosen == sorted(chosen)
    assert set(chosen) <= set(eligible)
    with pytest.raises(ValueError):
        sample_indices(eligible, 21, 55)


def test_reported_candidate_intervals_use_their_named_baselines():
    import numpy as np

    from research_clipping_minilm import paired_spearman_delta_interval

    gold = np.arange(20, dtype=np.float64)
    fp32 = gold.copy()
    planned = gold[::-1].copy()
    candidate = gold.copy()
    actual = paired_spearman_comparisons(
        gold, fp32, planned, candidate, seed=77, draws=256)
    expected_fp32 = paired_spearman_delta_interval(
        gold, fp32, candidate, seed=77, draws=256)
    expected_planned = paired_spearman_delta_interval(
        gold, planned, candidate, seed=77, draws=256)

    assert actual["spearman_delta_vs_fp32_bootstrap_95pct"] == expected_fp32
    assert actual["spearman_delta_vs_pairwise_planned_bootstrap_95pct"] == expected_planned
    assert actual["spearman_delta_vs_fp32_bootstrap_95pct"] != \
        actual["spearman_delta_vs_pairwise_planned_bootstrap_95pct"]
