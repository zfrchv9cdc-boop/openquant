"""Experimental interaction-aware allocation from paired signed score deltas.

This is a calibration surrogate, not a task-quality guarantee or a new
quantization algorithm. It exactly enumerates binary original/INT4 choices
for small candidate sets and accounts for measured pairwise correction terms.
"""
import argparse
import itertools
import json
import math
from pathlib import Path


def _finite_vector(value, name, length=None):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} vectors must have the same length")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"{name} must contain finite numbers")
        result.append(float(item))
    return result


def plan(candidates, budget_bytes, interactions=None, max_candidates=20):
    """Choose a byte-feasible subset minimizing calibration paired-score MAE.

    Each candidate has ``layer``, ``packed_bytes``, ``dense_bytes`` and a
    signed ``score_delta`` vector (INT4 score minus reference score). Each
    optional interaction has ``layers`` and a signed ``score_delta`` vector
    equal to joint_delta - single_a_delta - single_b_delta. The predicted
    joint effect is the sum of selected single effects and measured pair terms.
    """
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 0:
        raise ValueError("budget_bytes must be a nonnegative integer")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if not isinstance(candidates, list) or not candidates or len(candidates) > max_candidates:
        raise ValueError("candidate count is outside the supported exact-search range")
    names, rows, length = set(), [], None
    for row in candidates:
        if not isinstance(row, dict):
            raise ValueError("each candidate must be an object")
        name = row.get("layer")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("layer names must be nonempty and unique")
        names.add(name)
        costs = (row.get("packed_bytes"), row.get("dense_bytes"))
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in costs):
            raise ValueError("packed_bytes and dense_bytes must be positive integers")
        delta = _finite_vector(row.get("score_delta"), "score_delta", length)
        length = len(delta)
        rows.append({"layer": name, "packed_bytes": costs[0], "dense_bytes": costs[1], "score_delta": delta})

    corrections = {}
    for item in interactions or []:
        if not isinstance(item, dict):
            raise ValueError("each interaction must be an object")
        pair = item.get("layers")
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(name not in names for name in pair)):
            raise ValueError("interaction layers must name two distinct candidates")
        key = tuple(sorted(pair))
        if key in corrections:
            raise ValueError("duplicate interaction pair")
        corrections[key] = _finite_vector(item.get("score_delta"), "interaction score_delta", length)

    best = None
    independent_best = None
    for bits in itertools.product((0, 1), repeat=len(rows)):
        size = sum(row["dense_bytes"] if keep else row["packed_bytes"]
                   for row, keep in zip(rows, bits))
        if size > budget_bytes:
            continue
        predicted = [0.0] * length
        selected = {row["layer"] for row, keep in zip(rows, bits) if not keep}
        for row in rows:
            if row["layer"] in selected:
                predicted = [a + b for a, b in zip(predicted, row["score_delta"])]
        for (left, right), delta in corrections.items():
            if left in selected and right in selected:
                predicted = [a + b for a, b in zip(predicted, delta)]
        mae = sum(abs(value) for value in predicted) / length
        independent_mae = sum(sum(abs(value) for value in row["score_delta"]) / length
                              for row in rows if row["layer"] in selected)
        # Deterministic tie break: lower predicted error, smaller total size,
        # then lexicographically stable preference for packed layers.
        key = (mae, size, bits)
        if best is None or key < best[0]:
            best = (key, bits, predicted, selected)
        independent_key = (independent_mae, size, bits)
        if independent_best is None or independent_key < independent_best[0]:
            independent_best = (independent_key, bits)
    if best is None:
        raise ValueError("budget cannot fit the cheapest feasible combination")
    (mae, size, _), bits, predicted, selected = best
    (independent_mae, independent_size, _), independent_bits = independent_best
    return {
        "status": "experimental_calibration_surrogate_not_quality_claim",
        "budget_bytes": budget_bytes,
        "planned_candidate_bytes": size,
        "calibration_pairs": length,
        "predicted_paired_score_mae": mae,
        "independent_absolute_sum_baseline": {
            "planned_candidate_bytes": independent_size,
            "sum_of_single_layer_mae": independent_mae,
            "layers": [{"layer": row["layer"], "choice": "original" if keep else "int4",
                        "bytes": row["dense_bytes"] if keep else row["packed_bytes"]}
                       for row, keep in zip(rows, independent_bits)],
        },
        "measured_pair_interactions_used": sum(1 for a, b in corrections if a in selected and b in selected),
        "measured_interaction_pairs": len(corrections),
        "possible_interaction_pairs": len(rows) * (len(rows) - 1) // 2,
        "unmeasured_interaction_pairs_assumed_zero": len(rows) * (len(rows) - 1) // 2 - len(corrections),
        "layers": [{"layer": row["layer"], "choice": "original" if keep else "int4",
                    "bytes": row["dense_bytes"] if keep else row["packed_bytes"]}
                   for row, keep in zip(rows, bits)],
        "predicted_signed_score_deltas": predicted,
        "warning": ("Prediction adds measured first-order per-pair score effects and optional measured pairwise corrections. "
                    "It is only a calibration-set surrogate; higher-order effects, labeled task quality, complete model storage, "
                    "latency, and packed inference must be measured separately. Any unmeasured pair term is assumed to be zero."),
    }


def load_measurements(paths):
    """Combine pairwise reports emitted by research_layer_interactions.py."""
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if not reports:
        raise ValueError("at least one measurement report is required")
    candidates, interactions, identity = {}, [], None
    for report in reports:
        expected_status = "exploratory_dense_fp32_intervention"
        if report.get("status") != expected_status or "score_effects" not in report:
            raise ValueError("report lacks exported signed score effects")
        current = (report.get("model"), report.get("checkpoint_sha256"), report.get("dataset"),
                   report.get("split"), report.get("dataset_fingerprint"), report.get("indices"),
                   report.get("seed"), report.get("group_size"))
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError("reports must use identical model, checkpoint, split, indices, seed, and group size")
        effects = report["score_effects"]
        layers = report.get("layers")
        if not isinstance(layers, list) or len(layers) != 2:
            raise ValueError("report must contain two layer metadata rows")
        for name, effect, info in zip(layers, (effects.get("single_a"), effects.get("single_b")), report["layer_storage"]):
            if info.get("layer") != name:
                raise ValueError("layer storage metadata is misaligned")
            row = {"layer": name, "packed_bytes": info["packed_bytes"],
                   "dense_bytes": info["dense_bytes"], "score_delta": effect}
            if name in candidates and candidates[name] != row:
                raise ValueError(f"inconsistent repeated measurements for {name}")
            candidates[name] = row
        interactions.append({"layers": layers, "score_delta": effects.get("interaction")})
    return list(candidates.values()), interactions, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", nargs="+", required=True)
    parser.add_argument("--budget-bytes", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    candidates, interactions, identity = load_measurements(args.measurements)
    result = plan(candidates, args.budget_bytes, interactions)
    result["source_reports"] = args.measurements
    result["measurement_identity"] = {"model": identity[0], "checkpoint_sha256": identity[1],
        "dataset": identity[2], "split": identity[3], "dataset_fingerprint": identity[4],
        "indices": identity[5], "seed": identity[6], "group_size": identity[7]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
