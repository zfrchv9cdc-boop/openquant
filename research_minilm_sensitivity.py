"""Compare INT4 layer-sensitivity proxies on real STS-B sentence pairs.

This is a dense, eager FP32 intervention experiment, not compressed inference.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences, load_fp32_reference
from openquant.research_sensitivity import (
    bootstrap_mean_interval, int4_candidate, pair_drift, replace_linear_weight,
)


DEFAULT_LAYERS = [
    "encoder.layer.0.attention.self.query",
    "encoder.layer.0.intermediate.dense",
    "encoder.layer.5.attention.self.query",
    "encoder.layer.5.intermediate.dense",
]


def sampled_rows(dataset, count, seed):
    if count < 3 or count > len(dataset):
        raise ValueError("pair count must be between 3 and dataset size")
    indices = sorted(random.Random(seed).sample(range(len(dataset)), count))
    return indices, [dataset[i] for i in indices]


def get_embeddings(model, tokenizer, rows, device, batch, max_length):
    texts = [s for row in rows for s in (row["sentence1"], row["sentence2"])]
    result = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            token = tokenizer(texts[start:start + batch], padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt")
            token = {k: v.to(device) for k, v in token.items()}
            result.append(encode_sentences(model, token).float().cpu())
    return torch.cat(result)


def quality(rows, embedding):
    scores = (embedding[0::2] * embedding[1::2]).sum(dim=1).numpy()
    value = float(spearmanr([float(r["score"]) for r in rows], scores).statistic)
    return value if np.isfinite(value) else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--output", default="reports/research_minilm_sensitivity.json")
    p.add_argument("--pairs", type=int, default=32, help="pairs per split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    args = p.parse_args()
    if args.pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512:
        p.error("invalid pair count, batch, or maximum length")
    if args.group_size < 2 or args.group_size % 2:
        p.error("group size must be an even integer >= 2")
    if len(set(args.layers)) != len(args.layers):
        p.error("layer names must be unique")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    source = Path(args.source)
    if not source.is_file():
        p.error(f"checkpoint missing: {source}")
    started = time.perf_counter()
    train = load_dataset("sentence-transformers/stsb", split="train")
    valid = load_dataset("sentence-transformers/stsb", split="validation")
    train_ids, calibration = sampled_rows(train, args.pairs, args.seed)
    valid_ids, heldout = sampled_rows(valid, args.pairs, args.seed + 1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).to(args.device).eval()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    reference_cal = get_embeddings(model, tokenizer, calibration, args.device, args.batch, args.max_length)
    reference_hold = get_embeddings(model, tokenizer, heldout, args.device, args.batch, args.max_length)
    results = []
    for name in args.layers:
        module = model.get_submodule(name)
        replacement, stats = int4_candidate(module.weight, args.group_size)
        with replace_linear_weight(model, name, replacement):
            cal = get_embeddings(model, tokenizer, calibration, args.device, args.batch, args.max_length)
            hold = get_embeddings(model, tokenizer, heldout, args.device, args.batch, args.max_length)
        cal_error = pair_drift(reference_cal, cal)
        hold_error = pair_drift(reference_hold, hold)
        results.append({"layer": name, **stats,
            "calibration_pair_mae": float(cal_error.mean()),
            "holdout_pair_mae": float(hold_error.mean()),
            "holdout_pair_mae_bootstrap_95pct": bootstrap_mean_interval(hold_error, seed=args.seed),
            "holdout_spearman": quality(heldout, hold)})
        print(f"{name}: calibration={cal_error.mean():.7g}, held-out={hold_error.mean():.7g}", flush=True)
    by_task = max(results, key=lambda x: x["calibration_pair_mae"])
    by_weight = max(results, key=lambda x: x["relative_weight_squared_error"])
    oracle = max(results, key=lambda x: x["holdout_pair_mae"])
    report = {
        "status": "exploratory_single_layer_dense_intervention",
        "caveat": "No compressed execution, allocation plan, latency or model-size gain is established. Split samples can contain duplicate or related texts.",
        "model": MODEL_ID, "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "torch": torch.__version__, "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "dataset": "sentence-transformers/stsb", "calibration_split": "train", "holdout_split": "validation",
        "dataset_fingerprints": {"train": train._fingerprint, "validation": valid._fingerprint},
        "calibration_indices": train_ids, "holdout_indices": valid_ids,
        "seed": args.seed, "batch": args.batch, "max_length": args.max_length,
        "group_size": args.group_size, "calibration_pairs": len(calibration), "holdout_pairs": len(heldout),
        "reference_holdout_spearman": quality(heldout, reference_hold),
        "candidates": results,
        "most_sensitive_by_calibration": by_task["layer"],
        "most_sensitive_by_weight_error": by_weight["layer"],
        "most_sensitive_by_holdout_oracle": oracle["layer"],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None,
        "wall_seconds": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
