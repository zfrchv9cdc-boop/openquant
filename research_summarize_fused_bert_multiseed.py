"""Summarize paired latency evidence across seeded fused-BERT reports.

This analysis preserves the paired trial deltas within each report and uses a
hierarchical bootstrap over report seeds and paired trials. It describes these
measurements; it does not estimate performance on other machines or models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from openquant.inference_v07 import MODEL_ID


def _finite_samples(values, label):
    if not isinstance(values, list) or len(values) < 3:
        raise ValueError(f"{label} must contain at least three paired samples")
    samples = [float(value) for value in values]
    if not all(math.isfinite(value) for value in samples):
        raise ValueError(f"{label} contains a non-finite value")
    return samples


def _quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _hierarchical_interval(samples_by_seed, *, seed, draws):
    rng = random.Random(seed)
    estimates = []
    seed_count = len(samples_by_seed)
    for _ in range(draws):
        pooled = []
        for _ in range(seed_count):
            samples = samples_by_seed[rng.randrange(seed_count)]
            pooled.extend(rng.choice(samples) for _ in samples)
        estimates.append(statistics.median(pooled))
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)]


def _load_reports(paths):
    reports = []
    for path in paths:
        raw = Path(path).read_bytes()
        report = json.loads(raw.decode("utf-8"))
        # The original in-checkout L6 benchmark predates explicit model fields.
        # Its loader is pinned to MODEL_ID and records the exact source hash.
        # Use that hash as the local checkpoint identity, not as an upstream
        # model revision. Newer cross-model reports carry repo revisions.
        if "model_id" not in report and report.get("source_sha256"):
            report["model_id"] = MODEL_ID
            report["model_revision"] = f"local-source-sha256:{report['source_sha256']}"
        report["_source_path"] = str(path)
        report["_source_sha256"] = hashlib.sha256(raw).hexdigest()
        reports.append(report)
    if len(reports) < 2:
        raise ValueError("at least two seeded reports are required")
    return reports


def summarize_reports(paths, *, seed=20261216, bootstrap_draws=10_000):
    """Validate compatible reports and summarize paired latency deltas."""
    if bootstrap_draws < 1_000:
        raise ValueError("bootstrap_draws must be at least 1000")
    reports = _load_reports(paths)
    required = ("model_id", "model_revision", "dataset", "dataset_revision",
                "dataset_overlap_audit_sha256", "seed", "results", "quality")
    for report in reports:
        missing = [key for key in required if key not in report]
        if missing:
            raise ValueError(f"{report['_source_path']} missing fields: {missing}")
        if report["dataset"] != "mteb/sts13-sts":
            raise ValueError("all reports must use the pinned STS13 dataset")
        if not report["dataset_overlap_audit_sha256"]:
            raise ValueError("all reports must record the frozen overlap audit")

    groups = {}
    for report in reports:
        key = (report["model_id"], report["model_revision"],
               report["dataset"], report["dataset_revision"],
               report["dataset_overlap_audit_sha256"])
        groups.setdefault(key, []).append(report)

    output_models = []
    for group_index, (identity, group) in enumerate(sorted(groups.items())):
        seeds = [int(report["seed"]) for report in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate run seed for model {identity[0]}")
        if len(group) < 2:
            raise ValueError(f"model {identity[0]} has fewer than two seeded reports")
        by_shape = []
        shape_sets = []
        for report in group:
            rows = report["results"]
            shape_map = {tuple(int(part) for part in row["shape"]): row for row in rows}
            if len(shape_map) != len(rows):
                raise ValueError("report contains duplicate timing shapes")
            shape_sets.append(set(shape_map))
            by_shape.append(shape_map)
        if any(shapes != shape_sets[0] for shapes in shape_sets[1:]):
            raise ValueError("seeded reports must contain the same timing shapes")

        shape_summaries = []
        for shape in sorted(shape_sets[0]):
            metric_summaries = {}
            for metric_index, (metric_name, delta_getter, baseline_getter,
                               candidate_getter) in enumerate((
                    ("full_encoder_cuda_graph",
                     lambda row: row["graph_delta_vs_openquant"]["fused_full_embeddings"],
                     lambda row: row["cuda_graph"]["openquant"],
                     lambda row: row["cuda_graph"]["fused_full_embeddings"]),
                    ("text_to_cpu_request",
                     lambda row: row["text_to_ready_embedding_wall"][
                         "paired_delta_vs_openquant"]["fused_full_embeddings"],
                     lambda row: row["text_to_ready_embedding_wall"][
                         "results"]["openquant"],
                     lambda row: row["text_to_ready_embedding_wall"][
                         "results"]["fused_full_embeddings"]))):
                samples_by_seed = []
                reductions = {}
                for report, rows in zip(group, by_shape):
                    row = rows[shape]
                    delta = delta_getter(row)
                    samples_by_seed.append(_finite_samples(
                        delta["paired_delta_samples_ms"],
                        f"{metric_name} seed {report['seed']}"))
                    baseline_ms = float(baseline_getter(row)["median_ms"])
                    candidate_ms = float(candidate_getter(row)["median_ms"])
                    if (not math.isfinite(baseline_ms) or baseline_ms <= 0
                            or not math.isfinite(candidate_ms) or candidate_ms <= 0):
                        raise ValueError(f"{metric_name} has an invalid median")
                    reductions[str(report["seed"])] = (
                        100.0 * (1.0 - candidate_ms / baseline_ms))
                pooled = [value for values in samples_by_seed for value in values]
                metric_summaries[metric_name] = {
                    "paired_delta_direction": "candidate_minus_openquant_ms",
                    "median_paired_delta_ms": statistics.median(pooled),
                    "hierarchical_bootstrap_95pct_ms": _hierarchical_interval(
                        samples_by_seed,
                        seed=seed + group_index * 10_000 + metric_index * 100
                        + shape[0] * 10 + shape[1],
                        draws=bootstrap_draws),
                    "median_latency_reduction_percent_across_seeds": statistics.median(
                        reductions.values()),
                    "latency_reduction_percent_by_seed": reductions,
                    "all_seed_medians_faster": all(value > 0 for value in reductions.values()),
                    "paired_samples_per_seed": [len(values) for values in samples_by_seed],
                }

            quality_by_seed = {}
            for report in group:
                quality = report["quality"]
                delta = quality["component_bootstrap_candidate_minus_baseline"]
                quality_by_seed[str(report["seed"])] = {
                    "baseline_task_spearman": float(quality["baseline_task_spearman"]),
                    "candidate_task_spearman": float(quality["candidate_task_spearman"]),
                    "delta": float(delta["spearman_delta"]),
                    "component_bootstrap_95pct": list(
                        delta["spearman_delta_component_bootstrap_95pct"]),
                }
            shape_summaries.append({
                "shape": list(shape),
                "timing": metric_summaries,
                "task_quality_by_seed": quality_by_seed,
            })

        output_models.append({
            "model_id": identity[0],
            "model_revision": identity[1],
            "dataset": identity[2],
            "dataset_revision": identity[3],
            "overlap_audit_sha256": identity[4],
            "seeds": seeds,
            "reports": [{"path": row["_source_path"],
                         "sha256": row["_source_sha256"]} for row in group],
            "shapes": shape_summaries,
        })

    return {
        "status": "descriptive_multiseed_research_summary",
        "meaning": "hierarchical summary of these pinned MiniLM/STS13 runs only; not a general performance claim",
        "bootstrap": {
            "method": "resample run seeds, then paired latency trial deltas within each selected seed",
            "draws": bootstrap_draws,
            "seed": seed,
            "interval": "percentile 95 percent",
        },
        "models": output_models,
        "limitations": [
            "Only three run seeds per model are currently included.",
            "The two models share the BERT architecture and were tested on one GPU.",
            "The frozen filter removes exact sentence matches only; paraphrases and pretraining exposure remain possible.",
            "Latency reductions are not a claim of a new quantization algorithm or production deployment.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    try:
        summary = summarize_reports(
            args.reports, seed=args.seed, bootstrap_draws=args.bootstrap_draws)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    compact = [{
        "model_id": model["model_id"],
        "seeds": model["seeds"],
        "shapes": [{
            "shape": row["shape"],
            "graph_delta_ms": row["timing"]["full_encoder_cuda_graph"][
                "median_paired_delta_ms"],
            "request_delta_ms": row["timing"]["text_to_cpu_request"][
                "median_paired_delta_ms"],
        } for row in model["shapes"]],
    } for model in summary["models"]]
    print(json.dumps({"models": compact, "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
