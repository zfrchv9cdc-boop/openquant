"""Evaluate a research plan by dense INT4 interventions, not packed inference."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, load_fp32_reference
from openquant.research_sensitivity import int4_candidate, replace_linear_weight, pair_drift, bootstrap_mean_interval
from research_bnb_baseline import (
    STSB_REVISION, component_correlation_deltas, pair_scores, sentence_components,
)
from research_minilm_sensitivity import sampled_rows, get_embeddings, quality


def validate_plan(plan):
    if plan.get("status") != "experimental_estimate_not_converted":
        raise ValueError("expected an experimental planner report")
    layers = plan.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("plan requires layers")
    seen = set()
    for row in layers:
        name = row.get("layer")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("invalid or duplicate layer")
        if row.get("choice") not in ("int4", "original"):
            raise ValueError("invalid layer choice")
        seen.add(name)
    return layers


def evaluate(rows, reference, output, seed):
    drift = pair_drift(reference, output)
    return {"pair_score_mae_vs_fp32": float(drift.mean()),
            "pair_score_mae_bootstrap_95pct": bootstrap_mean_interval(drift, seed=seed),
            "labeled_spearman": quality(rows, output)}


def component_mean_interval(values, components, *, seed, draws=2000):
    """Bootstrap a mean by connected sentence components, not individual pairs."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("values must be a finite vector with at least three pairs")
    if not isinstance(components, list) or not components or any(
            len(group) == 0 for group in components):
        raise ValueError("components must be nonempty index groups")
    indices = np.concatenate(components)
    if (len(indices) != len(values)
            or not np.array_equal(np.sort(indices), np.arange(len(values)))):
        raise ValueError("components must partition every pair index exactly once")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    rng = np.random.default_rng(seed)
    grouped_values = [values[group] for group in components]
    samples = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        chosen = rng.integers(0, len(grouped_values), size=len(grouped_values))
        samples[index] = np.concatenate(
            [grouped_values[int(group)] for group in chosen]).mean()
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def evaluate_component_task(rows, reference, output, components, *, seed, draws):
    """Score a complete task set with sentence-component bootstrap intervals."""
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    reference_scores = pair_scores(reference)
    candidate_scores = pair_scores(output)
    if labels.shape != reference_scores.shape or labels.shape != candidate_scores.shape:
        raise ValueError("task rows and embeddings must contain matching sentence pairs")
    if not np.isfinite(labels).all() or np.ptp(labels) == 0:
        raise ValueError("task labels must be finite and nonconstant")
    drift = np.abs(reference_scores - candidate_scores)
    correlation = component_correlation_deltas(
        labels, reference_scores, candidate_scores, components,
        seed=seed, draws=draws)
    return {
        "pair_score_mae_vs_fp32": float(drift.mean()),
        "pair_score_mae_component_bootstrap_95pct": component_mean_interval(
            drift, components, seed=seed + 1, draws=draws),
        "baseline_task_spearman": quality(rows, reference),
        "candidate_task_spearman": quality(rows, output),
        "task_spearman_delta_component_bootstrap": correlation[
            "spearman_delta_component_bootstrap_95pct"],
        "task_spearman_delta": correlation["spearman_delta"],
        "task_pearson_delta_component_bootstrap": correlation[
            "pearson_delta_component_bootstrap_95pct"],
        "task_pearson_delta": correlation["pearson_delta"],
        "pair_count": len(rows),
        "component_count": len(components),
        "bootstrap_draws": draws,
        "bootstrap_resampling_unit": "connected components of exact normalized sentence reuse",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--dataset", choices=("stsb-validation", "sts13-unseen"),
                   default="stsb-validation")
    p.add_argument("--sts13-audit", default="research_results/sts13_overlap_audit_20261208.json")
    p.add_argument("--pairs", type=int, default=None,
                   help="sample count for STS-B; STS13 always uses every eligible pair")
    p.add_argument("--seed", type=int, default=53)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--bootstrap-draws", type=int, default=2000)
    p.add_argument("--min-free-mb", type=int, default=2048)
    p.add_argument("--max-gpu-utilization", type=int, default=20)
    args = p.parse_args()
    if ((args.pairs is not None and args.pairs < 3) or args.batch < 1
            or args.bootstrap_draws < 100 or args.min_free_mb < 0
            or not 0 <= args.max_gpu_utilization <= 100):
        p.error("invalid pair count, batch, bootstrap draws, or GPU gate")
    if args.dataset == "sts13-unseen" and args.pairs is not None:
        p.error("sts13-unseen uses every eligible pair; omit --pairs")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    gpu_utilization = None
    free_bytes_before = None
    total_gpu_bytes = None
    if args.device == "cuda":
        from research_bnb_interleaved import check_idle_gpu
        gpu_utilization = check_idle_gpu(args.max_gpu_utilization)
        free_bytes_before, total_gpu_bytes = torch.cuda.mem_get_info()
        if free_bytes_before < args.min_free_mb * 1024 * 1024:
            p.error("insufficient free GPU memory")
    out = Path(args.output)
    if out.exists():
        p.error("output exists; choose a new path")
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    layers = validate_plan(plan)
    # The planner report references the measurement report; use its exact quantizer settings.
    measurements = json.loads(Path(plan["source_report"]).read_text(encoding="utf-8"))
    group = measurements["group_size"]
    source = Path(args.source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != measurements["source_sha256"]:
        raise ValueError("checkpoint does not match sensitivity report")
    audit_sha256 = None
    components = None
    if args.dataset == "stsb-validation":
        dataset = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION,
                               split="validation")
        indices, rows = sampled_rows(dataset, args.pairs or 128, args.seed)
        dataset_id, dataset_revision, dataset_split = (
            "sentence-transformers/stsb", STSB_REVISION, "validation")
        eligible_index_sha256 = None
    else:
        # Keep this lazy: its dataset-revision helpers import older mixed-plan
        # research modules that import this evaluator for validation helpers.
        from research_heldout_sts13 import load_heldout as load_sts13_heldout
        from research_heldout_sts13 import validate_frozen_audit as validate_sts13_audit
        dataset_full, selected_indices, audit = load_sts13_heldout()
        audit_sha256 = validate_sts13_audit(args.sts13_audit, audit)
        dataset = dataset_full.select(selected_indices)
        indices = selected_indices
        rows = [dataset[index] for index in range(len(dataset))]
        components = sentence_components(rows)
        dataset_id, dataset_revision, dataset_split = (
            audit["dataset"], audit["revision"], "test (exact-overlap filtered)")
        eligible_index_sha256 = audit["eligible_indices_sha256"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).to(args.device).eval()
    candidates = {}
    for row in layers:
        module = model.get_submodule(row["layer"])
        if not isinstance(module, torch.nn.Linear):
            raise ValueError("plan contains non-linear layer")
        candidates[row["layer"]] = int4_candidate(module.weight, group)[0]
    def encode():
        return get_embeddings(model, tokenizer, rows, args.device, args.batch,
                              measurements["max_length"])
    reference = encode()
    variants = {"planned": {x["layer"] for x in layers if x["choice"] == "int4"},
                "all_tested_int4": {x["layer"] for x in layers}}
    # Swap one original and one INT4 layer only when both formats have identical byte costs.
    sizes = {x["layer"]: (x["packed_array_bytes"], x["dense_weight_bytes"])
             for x in measurements["candidates"]}
    originals = [x["layer"] for x in layers if x["choice"] == "original"]
    compressed = [x["layer"] for x in layers if x["choice"] == "int4"]
    for original in originals:
        matches = [other for other in compressed if sizes[other] == sizes[original]]
        if matches:
            variants["equal_weight_bytes_swap"] = (variants["planned"] | {original}) - {matches[0]}
            break
    results = {}
    variant_pair_scores = {}
    for name, quantized in variants.items():
        with ExitStack() as stack:
            for layer in layers:
                n = layer["layer"]
                if n in quantized:
                    stack.enter_context(replace_linear_weight(model, n, candidates[n]))
            result = encode()
        metrics = (evaluate_component_task(
            rows, reference, result, components, seed=args.seed, draws=args.bootstrap_draws)
            if components is not None
            else evaluate(rows, reference, result, args.seed))
        results[name] = {"quantized_layers": sorted(quantized), **metrics}
        if components is not None:
            variant_pair_scores[name] = pair_scores(result)

    paired_variant_comparisons = {}
    if components is not None:
        labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
        reference_scores = pair_scores(reference)
        planned_scores = variant_pair_scores["planned"]
        for offset, control_name in enumerate(("all_tested_int4", "equal_weight_bytes_swap")):
            if control_name not in variant_pair_scores:
                continue
            control_scores = variant_pair_scores[control_name]
            mae_difference = (np.abs(planned_scores - reference_scores)
                              - np.abs(control_scores - reference_scores))
            task_difference = component_correlation_deltas(
                labels, control_scores, planned_scores, components,
                seed=args.seed + 100 + offset, draws=args.bootstrap_draws)
            paired_variant_comparisons[control_name] = {
                "direction": "planned_minus_control",
                "pair_score_mae_delta": float(mae_difference.mean()),
                "pair_score_mae_delta_component_bootstrap_95pct": component_mean_interval(
                    mae_difference, components, seed=args.seed + 200 + offset,
                    draws=args.bootstrap_draws),
                "task_spearman_delta": task_difference["spearman_delta"],
                "task_spearman_delta_component_bootstrap_95pct": task_difference[
                    "spearman_delta_component_bootstrap_95pct"],
                "task_pearson_delta": task_difference["pearson_delta"],
                "task_pearson_delta_component_bootstrap_95pct": task_difference[
                    "pearson_delta_component_bootstrap_95pct"],
                "bootstrap_resampling_unit": "connected components of exact normalized sentence reuse",
                "bootstrap_draws": args.bootstrap_draws,
            }
    report = {
        "status": "dense_intervention_not_packed_inference",
        "plan": args.plan,
        "plan_sha256": hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(),
        "sensitivity_source_report": plan["source_report"],
        "sensitivity_source_sha256": hashlib.sha256(
            Path(plan["source_report"]).read_bytes()).hexdigest(),
        "model": MODEL_ID,
        "checkpoint_sha256": sha,
        "dataset": dataset_id,
        "split": dataset_split,
        "dataset_revision": dataset_revision,
        "fingerprint": dataset._fingerprint,
        "indices": indices,
        "eligible_index_sha256": eligible_index_sha256,
        "overlap_audit_sha256": audit_sha256,
        "seed": args.seed,
        "batch": args.batch,
        "group_size": group,
        "pair_count": len(rows),
        "component_count": len(components) if components is not None else None,
        "bootstrap_draws": args.bootstrap_draws if components is not None else None,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "gpu_idle_gate_samples_percent": gpu_utilization,
        "free_gpu_bytes_before": free_bytes_before,
        "total_gpu_bytes": total_gpu_bytes,
        "reference_spearman": quality(rows, reference),
        "results": results,
        "paired_variant_comparisons": paired_variant_comparisons,
        "caveat": ("This is a dense FP32 intervention, not packed inference. It tests whether an STS-B calibration ranking transfers to the filtered STS13 task set. The all-INT4 variant can use fewer bytes than the budgeted plan; the swap, when available, has equal weight-array bytes. It does not measure packed-model latency or allocated VRAM." if components is not None else
                   "Validation split has been explored previously; seeds may overlap. Dense FP32 execution only. All-INT4 may use fewer bytes than the plan; the swap, when available, has equal weight-array bytes. No latency or actual compressed memory is measured."),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["results"], indent=2))
    print("Reference Spearman:", report["reference_spearman"])
    print("Report:", out)


if __name__ == "__main__":
    main()
