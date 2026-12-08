"""Calibrate mixed group-64 INT4 / FP32 MiniLM under a group-32 INT4 budget.

Experimental only: chooses query layers on STS-B train using teacher-score
drift. Held-out quality and runtime are separate, mandatory experiments.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.checkpoint import pack_checkpoint
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, load_fp32_reference, load_packed_model
from research_bnb_baseline import STSB_REVISION, pair_scores
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_minilm_sensitivity import get_embeddings, sampled_rows
from research_packed_plan import tensor_bytes


QUERY_LAYERS = tuple(f"encoder.layer.{i}.attention.self.query" for i in range(6))


def validate_output_paths(output, checkpoint):
    """Reject report/checkpoint aliases, including the checkpoint manifest."""
    report_path = Path(output).resolve(strict=False)
    checkpoint_path = Path(checkpoint).resolve(strict=False)
    manifest_path = Path(checkpoint).with_suffix(".json").resolve(strict=False)
    if report_path in {checkpoint_path, manifest_path}:
        raise ValueError("report output must differ from checkpoint and its .json manifest")


def choose_layers(base_error, effects, interactions, costs, budget):
    """Exactly search subsets minimizing predicted mean absolute score drift.

    Effects are changes when each G64 packed layer is restored to FP32 in the
    already-quantized model. Interaction is joint effect minus both singles.
    All costs and the budget are *extra* bytes beyond the complete G64 model.
    """
    base = np.asarray(base_error, dtype=np.float64)
    if base.ndim != 1 or base.size < 3 or not np.isfinite(base).all():
        raise ValueError("base error must contain at least three finite scores")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    names = sorted(costs)
    if not names or len(names) > 20 or set(effects) != set(names):
        raise ValueError("require matching effects and 1 to 20 costs")
    if any(not isinstance(costs[n], int) or isinstance(costs[n], bool) or costs[n] <= 0 for n in names):
        raise ValueError("costs must be positive integers")
    effects = {n: np.asarray(effects[n], dtype=np.float64) for n in names}
    if any(v.shape != base.shape or not np.isfinite(v).all() for v in effects.values()):
        raise ValueError("invalid effect vector")
    terms = {}
    for pair, values in interactions.items():
        if not isinstance(pair, tuple) or len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(names):
            raise ValueError("invalid interaction pair")
        key = tuple(sorted(pair))
        if key in terms:
            raise ValueError("duplicate interaction")
        values = np.asarray(values, dtype=np.float64)
        if values.shape != base.shape or not np.isfinite(values).all():
            raise ValueError("invalid interaction vector")
        terms[key] = values
    best = None
    for bits in itertools.product((0, 1), repeat=len(names)):
        selected = tuple(n for n, bit in zip(names, bits) if bit)
        cost = sum(costs[n] for n in selected)
        if cost > budget:
            continue
        prediction = base.copy()
        for n in selected:
            prediction += effects[n]
        for pair in itertools.combinations(selected, 2):
            prediction += terms.get(pair, 0.0)
        score = float(np.mean(np.abs(prediction)))
        key = (score, cost, selected)
        if best is None or key < best[0]:
            best = (key, prediction)
    key, prediction = best
    return {"preserved_layers": list(key[2]), "extra_tensor_bytes": key[1],
            "predicted_calibration_score_mae": key[0],
            "predicted_score_error": prediction.tolist()}


@contextmanager
def restored_layers(model, reference, names, device):
    """Temporarily restore original linears; always restore packed modules."""
    old = []
    try:
        for name in names:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            current = getattr(parent, attr)
            source = reference.get_submodule(name)
            if not isinstance(current, PackedInt4Linear) or type(source) is not torch.nn.Linear:
                raise ValueError("expected packed and FP32 linear pair: " + name)
            replacement = deepcopy(source).to(device).eval()
            old.append((parent, attr, current))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(old):
            setattr(parent, attr, original)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--g32", default="models/minilm/minilm_int4_g32.safetensors")
    p.add_argument("--g64", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--seed", type=int, default=6401)
    p.add_argument("--reserve-bytes", type=int, default=8192)
    p.add_argument("--max-gpu-utilization", type=int, default=20)
    p.add_argument("--min-free-mb", type=int, default=2048)
    p.add_argument("--backend", choices=("numpy", "rust", "auto"), default="auto")
    args = p.parse_args()
    if (args.pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512
            or args.reserve_bytes < 0 or not 0 <= args.max_gpu_utilization <= 100
            or args.min_free_mb < 0):
        p.error("invalid calibration arguments")
    if not torch.cuda.is_available():
        p.error("CUDA required for packed model execution")
    output, checkpoint = Path(args.output), Path(args.checkpoint)
    try:
        validate_output_paths(output, checkpoint)
    except ValueError as error:
        p.error(str(error))
    if output.exists() or checkpoint.exists() or checkpoint.with_suffix(".json").exists():
        p.error("output or checkpoint already exists")
    source_hash = digest(args.source)
    for path, group in ((args.g32, 32), (args.g64, 64)):
        manifest = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8-sig"))
        if manifest.get("source_sha256") != source_hash:
            raise ValueError("archive source hash differs")
        compressed = [x for x in manifest["entries"] if x["mode"] == "int4_groupwise"]
        if len(compressed) != 39 or any(x["group_size"] != group for x in compressed):
            raise ValueError("archive does not contain the expected uniform format")
    baseline32, inventory32 = load_packed_model(args.g32)
    model, inventory64 = load_packed_model(args.g64)
    if inventory32 != {"linear": 37, "embedding": 2} or inventory64 != inventory32:
        raise ValueError("unexpected packed model inventory")
    bytes32, bytes64 = tensor_bytes(baseline32), tensor_bytes(model)
    del baseline32
    budget = bytes32 - bytes64 - args.reserve_bytes
    if budget < 0:
        raise ValueError("G64 model leaves no budget after reserve")
    reference = load_fp32_reference(args.source).eval()
    costs = {}
    for name in QUERY_LAYERS:
        packed, dense = model.get_submodule(name), reference.get_submodule(name)
        if not isinstance(packed, PackedInt4Linear) or type(dense) is not torch.nn.Linear:
            raise ValueError("unexpected query layer: " + name)
        costs[name] = int(dense.weight.numel() * dense.weight.element_size()
                          - packed.packed.numel() * packed.packed.element_size()
                          - packed.scales.numel() * packed.scales.element_size())
    ds = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    indices, rows = sampled_rows(ds, args.pairs, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    gpu_idle_gate = check_idle_gpu(args.max_gpu_utilization)
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        p.error("insufficient free GPU memory for the requested safety threshold")
    reference.cuda()
    reference_scores = pair_scores(get_embeddings(reference, tokenizer, rows, "cuda", args.batch, args.max_length))
    reference.cpu()
    model.cuda()
    def scores(names):
        with restored_layers(model, reference, names, "cuda"):
            embeddings = get_embeddings(model, tokenizer, rows, "cuda", args.batch, args.max_length)
        return pair_scores(embeddings)
    base = scores(())
    effects = {name: scores((name,)) - base for name in QUERY_LAYERS}
    interactions = {}
    for a, b in itertools.combinations(QUERY_LAYERS, 2):
        check_no_known_game()
        interactions[(a, b)] = scores((a, b)) - base - effects[a] - effects[b]
        print("calibrated", a, b, flush=True)
    base_error = base - reference_scores
    chosen = choose_layers(base_error, effects, interactions, costs, budget)
    first_order = choose_layers(base_error, effects, {}, costs, budget)
    actual_scores = scores(chosen["preserved_layers"])
    stats = pack_checkpoint(args.source, checkpoint, group_size=64, backend=args.backend,
                            keep_raw_names=[n + ".weight" for n in chosen["preserved_layers"]])
    converted, converted_counts = load_packed_model(checkpoint)
    actual_tensor_bytes = tensor_bytes(converted)
    expected_counts = {"linear": 37 - len(chosen["preserved_layers"]), "embedding": 2}
    if converted_counts != expected_counts or actual_tensor_bytes != bytes64 + chosen["extra_tensor_bytes"]:
        raise ValueError("converted model inventory or tensor storage differs from plan")
    del converted
    actual_file_bytes = checkpoint.stat().st_size + checkpoint.with_suffix(".json").stat().st_size
    g32_file_bytes = Path(args.g32).stat().st_size + Path(args.g32).with_suffix(".json").stat().st_size
    report = {"status": "experimental_train_calibration_no_heldout_validation", "model": MODEL_ID,
              "source_sha256": source_hash, "g32_sha256": digest(args.g32), "g64_sha256": digest(args.g64),
              "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
              "manifest_sha256": digest(checkpoint.with_suffix(".json")), "dataset": "sentence-transformers/stsb",
              "dataset_revision": STSB_REVISION, "split": "train", "dataset_fingerprint": ds._fingerprint,
              "indices": indices, "seed": args.seed, "batch": args.batch, "max_length": args.max_length,
              "gpu_idle_gate_samples_percent": gpu_idle_gate,
              "free_gpu_bytes_before_calibration": int(free_bytes),
              "g32_tensor_bytes": bytes32, "g64_tensor_bytes": bytes64, "extra_budget_bytes": budget,
              "candidate_extra_tensor_bytes": costs, "chosen": chosen, "first_order_control": first_order,
              "predicted_total_tensor_bytes": bytes64 + chosen["extra_tensor_bytes"],
              "actual_converted_model_tensor_bytes": actual_tensor_bytes,
              "g32_checkpoint_manifest_bytes": g32_file_bytes, "chosen_checkpoint_manifest_bytes": actual_file_bytes,
              "fits_g32_checkpoint_bytes": actual_file_bytes <= g32_file_bytes,
              "g64_train_score_mae_vs_fp32": float(np.abs(base_error).mean()),
              "chosen_train_score_mae_vs_fp32": float(np.abs(actual_scores-reference_scores).mean()),
              "base_error": base_error.tolist(), "single_effects": {k:v.tolist() for k,v in effects.items()},
              "interaction_effects": {a+"|"+b:v.tolist() for (a,b),v in interactions.items()},
              "checkpoint_conversion": stats,
              "limitations": "Training score fidelity is not task quality; interactions are measured only among six query layers. Actual held-out quality, runtime, and GPU memory are required."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("chosen", "first_order_control", "g32_tensor_bytes", "predicted_total_tensor_bytes", "g32_checkpoint_manifest_bytes", "chosen_checkpoint_manifest_bytes", "fits_g32_checkpoint_bytes", "g64_train_score_mae_vs_fp32", "chosen_train_score_mae_vs_fp32")}, indent=2))


if __name__ == "__main__":
    main()
