"""Experimental byte-budget planner for existing sensitivity reports.

Plans only measured INT4-versus-original choices; it does not convert a model.
"""
import argparse
import json
import math
from pathlib import Path


def plan(candidates, budget):
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a nonempty list")
    seen = set()
    states = [(0, 0.0, ())]
    for c in candidates:
        name = c["layer"]
        packed, dense = c["packed_array_bytes"], c["dense_weight_bytes"]
        error = c["calibration_pair_mae"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("layer names must be nonempty and unique")
        seen.add(name)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (packed, dense)):
            raise ValueError("byte counts must be positive integers")
        if isinstance(error, bool) or not isinstance(error, (int, float)) or not math.isfinite(error) or error < 0:
            raise ValueError("calibration error must be finite and nonnegative")
        expanded = []
        for size, loss, choices in states:
            for fmt, cost, err in (("int4", packed, error), ("original", dense, 0.0)):
                if size + cost <= budget:
                    expanded.append((size + cost, loss + err, choices + (fmt,)))
        # Keep only nondominated (bytes, error) states. Stable ordering makes ties reproducible.
        expanded.sort(key=lambda s: (s[0], s[1], s[2]))
        states = []
        best = math.inf
        for state in expanded:
            if state[1] < best:
                states.append(state)
                best = state[1]
        if not states:
            raise ValueError("budget cannot fit even the cheapest combination")
    size, loss, choices = min(states, key=lambda s: (s[1], s[0], s[2]))
    return {"budget_bytes": budget, "planned_weight_array_bytes": size,
            "estimated_sum_of_individual_pair_mae": loss,
            "layers": [{"layer": c["layer"], "choice": choice,
                        "weight_array_bytes": c["packed_array_bytes"] if choice == "int4" else c["dense_weight_bytes"],
                        "estimated_error": c["calibration_pair_mae"] if choice == "int4" else 0.0}
                       for c, choice in zip(candidates, choices)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Phase 1 sensitivity JSON")
    parser.add_argument("--budget-bytes", required=True, type=int)
    parser.add_argument("--output", required=True, help="new JSON path")
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = plan(report["candidates"], args.budget_bytes)
    result["status"] = "experimental_estimate_not_converted"
    result["source_report"] = args.input
    result["warning"] = ("Only listed weight arrays are counted; model metadata, other weights, runtime memory and latency are excluded. "
                         "Summed single-layer MAE is a heuristic, not a predicted task score. No mixed model has been created.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2))
    print("Report:", out)


if __name__ == "__main__":
    main()
