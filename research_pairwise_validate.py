"""Held-out real-model check for pairwise calibration allocation hypotheses.

This runs the actual MiniLM with dequantized INT4 weights in dense FP32 Linear
modules. It measures task and teacher fidelity, not packed inference speed.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, load_fp32_reference
from openquant.research_sensitivity import (bootstrap_mean_interval, int4_candidate,
                                            pair_drift, replace_linear_weight)
from research_clipping_minilm import paired_spearman_delta_interval, split_without_exact_sentence_overlap
from research_layer_interactions import sampled_rows
from research_minilm_sensitivity import get_embeddings, quality
from research_pairwise_planner import load_measurements, plan


def _quantized_names(rows):
    return {row["layer"] for row in rows if row["choice"] == "int4"}


def equal_byte_swaps(rows, storage):
    """Return unique one-for-one format swaps preserving selected-array bytes."""
    chosen = _quantized_names(rows)
    output = []
    for original in sorted(set(storage) - chosen):
        for quantized in sorted(chosen):
            if storage[original]["dense_bytes"] - storage[original]["packed_bytes"] != \
                    storage[quantized]["dense_bytes"] - storage[quantized]["packed_bytes"]:
                continue
            swapped = (chosen | {original}) - {quantized}
            if swapped not in output:
                output.append(swapped)
    return output


def sample_indices(eligible, count, seed):
    if (not isinstance(eligible, list) or not eligible
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in eligible)
            or len(set(eligible)) != len(eligible)):
        raise ValueError("eligible indices must be a nonempty unique list of nonnegative integers")
    if isinstance(count, bool) or not isinstance(count, int) or count < 3 or count > len(eligible):
        raise ValueError("pair count must be between three and the number of eligible rows")
    return sorted(random.Random(seed).sample(eligible, count))


def evaluate_config(model, names, replacements, rows, tokenizer, device, batch, max_length):
    from contextlib import ExitStack
    with ExitStack() as stack:
        for name in sorted(names):
            stack.enter_context(replace_linear_weight(model, name, replacements[name]))
        return get_embeddings(model, tokenizer, rows, device, batch, max_length)


def paired_spearman_comparisons(gold, fp32_scores, planned_scores, candidate_scores,
                                seed, draws):
    """Return labeled paired intervals using the named baseline vectors."""
    return {
        "spearman_delta_vs_fp32_bootstrap_95pct": paired_spearman_delta_interval(
            gold, fp32_scores, candidate_scores, seed, draws),
        "spearman_delta_vs_pairwise_planned_bootstrap_95pct":
            paired_spearman_delta_interval(
                gold, planned_scores, candidate_scores, seed, draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", nargs="+", required=True)
    parser.add_argument("--budget-bytes", required=True, type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--pairs", type=int, default=None,
                        help="default: 256 for STS-B validation; all eligible rows for BIOSSES")
    parser.add_argument("--evaluation-dataset", choices=("stsb-validation", "biosses-sts-test"),
                        default="stsb-validation")
    parser.add_argument("--biosses-audit", default="reports/research_biosses_sample_audit_20261120.json")
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if (args.pairs is not None and args.pairs < 10) or args.batch < 1 or not 4 <= args.max_length <= 512 or args.draws < 1:
        parser.error("invalid pair count, batch size, maximum length, or bootstrap draws")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    candidates, interactions, identity = load_measurements(args.measurements)
    if identity[3] != "train":
        parser.error("calibration measurements must use the STS-B train split")
    calibration_ids = identity[5]
    train = load_dataset("sentence-transformers/stsb", split="train")
    if train._fingerprint != identity[4]:
        raise ValueError("dataset fingerprint differs from calibration reports")
    calibration = [train[index] for index in calibration_ids]
    audit_sha = None
    if args.evaluation_dataset == "stsb-validation":
        dataset = load_dataset("sentence-transformers/stsb", split="validation")
        if args.pairs is not None and args.pairs > len(dataset):
            parser.error("requested validation pairs exceed the dataset split")
        count = args.pairs if args.pairs is not None else 256
        indices, heldout = split_without_exact_sentence_overlap(calibration, dataset, count, args.seed)
        evaluation_dataset_name, evaluation_split = "sentence-transformers/stsb", "validation"
        evaluation_protocol = {"fingerprint": dataset._fingerprint}
    else:
        from research_heldout_biosses import load_heldout, validate_frozen_audit
        dataset, eligible, evaluation_protocol = load_heldout()
        audit_sha = validate_frozen_audit(args.biosses_audit, evaluation_protocol)
        count = args.pairs if args.pairs is not None else len(eligible)
        indices = sample_indices(eligible, count, args.seed)
        heldout = [dataset[index] for index in indices]
        evaluation_dataset_name, evaluation_split = "mteb/biosses-sts", "test"
    source = Path(args.source)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != identity[1]:
        raise ValueError("checkpoint hash differs from calibration reports")
    chosen = plan(candidates, args.budget_bytes, interactions)
    independent = chosen["independent_absolute_sum_baseline"]["layers"]
    names = [row["layer"] for row in candidates]
    module = load_fp32_reference(source).to(args.device).eval()
    for name in names:
        if type(module.get_submodule(name)) is not torch.nn.Linear:
            raise TypeError("only standard Linear layers are supported: " + name)
    replacements, storage = {}, {}
    for row in candidates:
        name = row["layer"]
        replacements[name], metadata = int4_candidate(module.get_submodule(name).weight, identity[7])
        if metadata["packed_array_bytes"] != row["packed_bytes"] or metadata["dense_weight_bytes"] != row["dense_bytes"]:
            raise ValueError("candidate storage differs from calibration measurement: " + name)
        storage[name] = {"packed_bytes": row["packed_bytes"], "dense_bytes": row["dense_bytes"]}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    reference = get_embeddings(module, tokenizer, heldout, args.device, args.batch, args.max_length)
    gold = np.asarray([float(row["score"]) for row in heldout], dtype=np.float64)
    fp32_scores = (reference[0::2] * reference[1::2]).sum(dim=1).numpy()

    variants = {
        "pairwise_planned": _quantized_names(chosen["layers"]),
        "independent_absolute_sum": _quantized_names(independent),
    }
    all_int4 = set(names)
    int4_bytes = sum(storage[name]["packed_bytes"] for name in names)
    if int4_bytes <= args.budget_bytes:
        variants["all_candidates_int4"] = all_int4
    for number, selected in enumerate(equal_byte_swaps(chosen["layers"], storage), start=1):
        variants[f"equal_byte_swap_{number}"] = selected
    # Deduplicate compute while retaining clear names in the report.
    outputs_by_choice = {}
    results = {}
    for label, selected in variants.items():
        key = tuple(sorted(selected))
        if key not in outputs_by_choice:
            outputs_by_choice[key] = evaluate_config(module, selected, replacements, heldout,
                tokenizer, args.device, args.batch, args.max_length)
        embeddings = outputs_by_choice[key]
        scores = (embeddings[0::2] * embeddings[1::2]).sum(dim=1).numpy()
        planned_embeddings = outputs_by_choice[
            tuple(sorted(variants["pairwise_planned"]))]
        planned_scores = (planned_embeddings[0::2] * planned_embeddings[1::2]).sum(dim=1).numpy()
        comparisons = paired_spearman_comparisons(
            gold, fp32_scores, planned_scores, scores, args.seed, args.draws)
        result = {"quantized_layers": list(key),
                  "selected_candidate_array_bytes": sum(storage[name]["packed_bytes"] if name in selected
                      else storage[name]["dense_bytes"] for name in names),
                  "pair_score_mae_vs_fp32": float(pair_drift(reference, embeddings).mean()),
                  "pair_score_mae_bootstrap_95pct": bootstrap_mean_interval(
                      pair_drift(reference, embeddings), seed=args.seed, draws=args.draws),
                  "labeled_spearman": quality(heldout, embeddings),
                  "spearman_delta_vs_fp32_bootstrap_95pct":
                      comparisons["spearman_delta_vs_fp32_bootstrap_95pct"]}
        if label != "pairwise_planned":
            result["spearman_delta_vs_pairwise_planned_bootstrap_95pct"] = comparisons[
                "spearman_delta_vs_pairwise_planned_bootstrap_95pct"]
        results[label] = result
    caveat = ("The actual pretrained MiniLM is evaluated on an exact-overlap-filtered held-out split, but all candidates run as dense FP32 Linear layers with dequantized weights. "
          "This does not measure packed inference, deployed memory, latency, or an external quantizer. "
          "STS-B validation has been explored in earlier work; this result is exploratory, not an untouched confirmatory test."
          if args.evaluation_dataset == "stsb-validation" else
          "The actual pretrained MiniLM is evaluated on the frozen 100-pair BIOSSES test audit, which excluded exact sentence overlap with STS-B train/validation/test and SICK-R test. "
          "All candidates run as dense FP32 Linear layers with dequantized weights; packed inference, deployed memory, latency, and external quantizers are not measured. "
          "Pair bootstrap treats related biomedical pairs as independent, so intervals are descriptive.")
    report = {"status": "heldout_dense_fp32_intervention_not_packed_runtime",
        "model": MODEL_ID, "checkpoint_sha256": source_sha,
        "dataset": "sentence-transformers/stsb", "calibration_split": "train",
        "evaluation_dataset": evaluation_dataset_name, "evaluation_split": evaluation_split,
        "calibration_indices": calibration_ids,
        "evaluation_fingerprint": dataset._fingerprint, "evaluation_protocol": evaluation_protocol,
        "evaluation_audit_sha256": audit_sha, "evaluation_indices": indices,
        "seed": args.seed, "pairs": len(heldout), "batch": args.batch,
        "max_length": args.max_length, "group_size": identity[7], "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "budget_bytes": args.budget_bytes, "calibration_plan": chosen,
        "reference_spearman": quality(heldout, reference), "results": results,
        "limitations": caveat}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"reference_spearman": report["reference_spearman"], "results": results}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
