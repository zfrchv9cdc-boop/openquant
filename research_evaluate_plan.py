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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--seed", type=int, default=53)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.pairs < 3 or args.batch < 1:
        p.error("pairs must be >= 3 and batch must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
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
    dataset = load_dataset("sentence-transformers/stsb", split="validation")
    indices, rows = sampled_rows(dataset, args.pairs, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).to(args.device).eval()
    candidates = {}
    for row in layers:
        module = model.get_submodule(row["layer"])
        if not isinstance(module, torch.nn.Linear):
            raise ValueError("plan contains non-linear layer")
        candidates[row["layer"]] = int4_candidate(module.weight, group)[0]
    def encode():
        return get_embeddings(model, tokenizer, rows, args.device, args.batch, measurements["max_length"])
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
    for name, quantized in variants.items():
        with ExitStack() as stack:
            for layer in layers:
                n = layer["layer"]
                if n in quantized:
                    stack.enter_context(replace_linear_weight(model, n, candidates[n]))
            result = encode()
        results[name] = {"quantized_layers": sorted(quantized), **evaluate(rows, reference, result, args.seed)}
    report = {"status": "dense_intervention_not_packed_inference", "plan": args.plan,
              "model": MODEL_ID, "checkpoint_sha256": sha, "dataset": "sentence-transformers/stsb",
              "split": "validation", "fingerprint": dataset._fingerprint, "indices": indices,
              "seed": args.seed, "batch": args.batch, "group_size": group,
              "reference_spearman": quality(rows, reference), "results": results,
              "caveat": "Validation split has been explored previously; seeds may overlap. Dense FP32 execution only. All-INT4 may use fewer bytes than the plan; the swap, when available, has equal weight-array bytes. No latency or actual compressed memory is measured."}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["results"], indent=2))
    print("Reference Spearman:", report["reference_spearman"])
    print("Report:", out)


if __name__ == "__main__":
    main()
