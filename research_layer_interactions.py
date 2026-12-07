"""Measure two-layer INT4 interaction on pretrained MiniLM and STS-B."""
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
from openquant.research_sensitivity import int4_candidate, replace_linear_weight, bootstrap_mean_interval
from research_minilm_sensitivity import sampled_rows, get_embeddings, DEFAULT_LAYERS


def interaction_metrics(reference, first, second, both, seed=42):
    """Compare signed score changes, preserving per-pair cancellation."""
    tensors = [reference, first, second, both]
    if any(x.ndim != 2 or x.shape != reference.shape for x in tensors):
        raise ValueError("embedding shapes must match and be two-dimensional")
    if reference.shape[0] < 4 or reference.shape[0] % 2:
        raise ValueError("at least two pairs are required")
    if not all(torch.isfinite(x).all().item() for x in tensors):
        raise ValueError("embeddings must be finite")
    scores = [(x[::2] * x[1::2]).sum(dim=1).double().cpu().numpy() for x in tensors]
    ref, a, b, ab = scores
    interaction = ab - a - b + ref
    return {"single_a_mae": float(np.mean(np.abs(a - ref))),
            "single_b_mae": float(np.mean(np.abs(b - ref))),
            "joint_mae": float(np.mean(np.abs(ab - ref))),
            "additive_prediction_mae": float(np.mean(np.abs(a + b - 2 * ref))),
            "interaction_mean_absolute": float(np.mean(np.abs(interaction))),
            "interaction_mean_signed": float(np.mean(interaction)),
            "interaction_absolute_bootstrap_95pct": bootstrap_mean_interval(np.abs(interaction), seed=seed)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="new JSON path; existing files are never overwritten")
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--split", choices=("train", "validation"), default="validation",
                   help="Use train for calibration; validation is retained for historical comparability")
    p.add_argument("--export-score-effects", action="store_true",
                   help="include signed per-pair first-order and interaction effects for the planner")
    p.add_argument("--layers", nargs=2, default=[DEFAULT_LAYERS[1], DEFAULT_LAYERS[3]])
    p.add_argument("--source", default="models/minilm/model.safetensors")
    args = p.parse_args()
    if args.pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512 or args.group_size < 2 or args.group_size % 2:
        p.error("invalid pairs, batch, length or group size")
    if args.layers[0] == args.layers[1]:
        p.error("choose two distinct layers")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    output = Path(args.output)
    if output.exists():
        p.error("output exists; choose a new path")
    source = Path(args.source)
    if not source.is_file():
        p.error("source checkpoint does not exist")
    dataset = load_dataset("sentence-transformers/stsb", split=args.split)
    indices, rows = sampled_rows(dataset, args.pairs, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).to(args.device).eval()
    modules = [model.get_submodule(name) for name in args.layers]
    if not all(isinstance(m, torch.nn.Linear) for m in modules):
        p.error("both layers must be Linear modules")
    if modules[0].weight is modules[1].weight:
        p.error("shared weight parameters are unsupported")
    measured = [int4_candidate(m.weight, args.group_size) for m in modules]
    candidates = [row[0] for row in measured]
    def encode():
        return get_embeddings(model, tokenizer, rows, args.device, args.batch, args.max_length)
    ref = encode()
    observed = []
    for selected in ((0,), (1,), (0, 1)):
        with ExitStack() as stack:
            for i in selected:
                stack.enter_context(replace_linear_weight(model, args.layers[i], candidates[i]))
            observed.append(encode())
    metrics = interaction_metrics(ref, *observed, seed=args.seed)
    paired_scores = [((value[0::2] * value[1::2]).sum(dim=1).double().cpu().numpy())
                     for value in (ref, *observed)]
    score_effects = {
        "single_a": (paired_scores[1] - paired_scores[0]).tolist(),
        "single_b": (paired_scores[2] - paired_scores[0]).tolist(),
        "joint": (paired_scores[3] - paired_scores[0]).tolist(),
        "interaction": (paired_scores[3] - paired_scores[1] - paired_scores[2] + paired_scores[0]).tolist(),
    }
    report = {"status": "exploratory_dense_fp32_intervention", "model": MODEL_ID,
              "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "dataset": "sentence-transformers/stsb", "split": args.split,
              "dataset_fingerprint": dataset._fingerprint, "indices": indices,
              "seed": args.seed, "batch": args.batch, "max_length": args.max_length,
              "layers": args.layers, "group_size": args.group_size, "device": args.device,
              "layer_storage": [{"layer": name, "packed_bytes": info["packed_array_bytes"],
                                 "dense_bytes": info["dense_weight_bytes"]}
                                for name, (_, info) in zip(args.layers, measured)],
              "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
              "torch": torch.__version__, "metrics": metrics,
              "caveat": "Dense single- and two-layer interventions; no compressed runtime, performance or allocation improvement is established. Pair bootstrap ignores dependence and selection."}
    if args.export_score_effects:
        report["score_effects"] = score_effects
        report["score_effects_definition"] = "Each vector contains paired cosine score change from FP32 in dataset index order; interaction = joint - single_a - single_b."
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(metrics, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
