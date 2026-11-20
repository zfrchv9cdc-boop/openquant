"""External SICK-R evaluation of equal-size packed INT4 clipping variants.

Activation importance is calibrated only on the pinned STS-B training split.
The SICK-R test split is used once, in full (apart from exact sentence overlap).
This remains an exploratory research harness, not a production quantizer.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, load_fp32_reference
from openquant.research_clipping import quantize_clipped
from openquant.research_sensitivity import bootstrap_mean_interval, pair_drift
from research_minilm_sensitivity import get_embeddings, sampled_rows
from research_clipping_minilm import collect_importance, normal
from research_packed_plan import tensor_bytes


STSB_REVISION = "ab7a5ac0e35aa22088bdcf23e7fd99b220e53308"
SICKR_REVISION = "b93b4e08b707e9c9bc478e543495c3ced0b9d81e"
DEFAULT_LAYERS = [f"encoder.layer.{i}.intermediate.dense" for i in (0, 2, 4, 5)]


@contextmanager
def replace_packed(model, quantized):
    """Install packed layers temporarily and restore them on every exit."""
    originals = []
    try:
        for name, q in quantized.items():
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if type(original) is not torch.nn.Linear:
                raise TypeError("expected standard Linear layer: " + name)
            replacement = PackedInt4Linear(
                original, q.data, q.scales, q.shape, q.group_size
            ).to(original.weight.device).eval()
            originals.append((parent, attr, original))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(originals):
            setattr(parent, attr, original)


def task_metrics(rows, embeddings):
    """Return official-style Pearson plus a secondary Spearman correlation."""
    if embeddings.ndim != 2 or embeddings.shape[0] != 2 * len(rows):
        raise ValueError("embedding rows must contain two vectors per pair")
    scores = (embeddings[0::2] * embeddings[1::2]).sum(dim=1).double().cpu().numpy()
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if len(rows) < 3 or not np.isfinite(scores).all() or not np.isfinite(labels).all():
        raise ValueError("need at least three pairs with finite scores")
    if np.ptp(scores) == 0 or np.ptp(labels) == 0:
        raise ValueError("correlation is undefined for constant values")
    return {"pearson": float(pearsonr(labels, scores).statistic),
            "spearman": float(spearmanr(labels, scores).statistic),
            "cosine_scores": scores}


def paired_pearson_delta_interval(labels, baseline, candidate, seed=42, draws=1000,
                                 chunk_draws=32):
    """Chunked paired bootstrap CI for candidate-minus-baseline Pearson r.

    Chunking bounds temporary memory to O(chunk_draws * pair_count), rather
    than allocating every bootstrap resample at once.
    """
    arrays = [np.asarray(x, dtype=np.float64) for x in (labels, baseline, candidate)]
    if any(x.ndim != 1 or len(x) < 3 or x.shape != arrays[0].shape or not np.isfinite(x).all()
           for x in arrays):
        raise ValueError("expected matching finite one-dimensional scores")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    if isinstance(chunk_draws, bool) or not isinstance(chunk_draws, int) or chunk_draws < 1:
        raise ValueError("chunk_draws must be a positive integer")
    gold, base, cand = arrays
    if np.ptp(gold) == 0 or np.ptp(base) == 0 or np.ptp(cand) == 0:
        raise ValueError("Pearson correlation is undefined for constant values")
    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, chunk_draws):
        count = min(chunk_draws, draws - start)
        indices = rng.integers(0, len(gold), size=(count, len(gold)))
        y = gold[indices]
        b = base[indices]
        c = cand[indices]
        yc = y - y.mean(axis=1, keepdims=True)
        bc = b - b.mean(axis=1, keepdims=True)
        cc = c - c.mean(axis=1, keepdims=True)
        y_norm = np.sqrt(np.sum(yc * yc, axis=1))
        b_norm = np.sqrt(np.sum(bc * bc, axis=1))
        c_norm = np.sqrt(np.sum(cc * cc, axis=1))
        base_r = np.sum(yc * bc, axis=1) / (y_norm * b_norm)
        candidate_r = np.sum(yc * cc, axis=1) / (y_norm * c_norm)
        if not np.isfinite(base_r).all() or not np.isfinite(candidate_r).all():
            raise ValueError("a bootstrap resample has undefined Pearson correlation")
        deltas[start:start + count] = candidate_r - base_r
    return [float(v) for v in np.quantile(deltas, [0.025, 0.975])]


def exclude_exact_calibration_overlap(calibration, evaluation):
    """Drop evaluation pairs containing a normalized calibration sentence."""
    seen = {normal(row[key]) for row in calibration for key in ("sentence1", "sentence2")}
    kept = [row for row in evaluation
            if normal(row["sentence1"]) not in seen and normal(row["sentence2"]) not in seen]
    return kept, len(evaluation) - len(kept)


def build_variants(model, layer_names, importance, group_size):
    """Build baseline and activation-weighted arrays with identical storage."""
    variants = {"baseline": {}, "activation_weighted_clipping": {}}
    for name in layer_names:
        weight = model.get_submodule(name).weight.detach().float().cpu().numpy()
        variants["baseline"][name] = quantize_int4_groupwise(weight, group_size)
        variants["activation_weighted_clipping"][name] = quantize_clipped(
            weight, importance[name], group_size
        )
    byte_counts = {
        method: sum(q.data.nbytes + q.scales.nbytes for q in quantized.values())
        for method, quantized in variants.items()
    }
    if byte_counts["baseline"] != byte_counts["activation_weighted_clipping"]:
        raise AssertionError("clipping variants must have identical array storage")
    return variants, byte_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--calibration-pairs", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    args = parser.parse_args()
    if args.calibration_pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512:
        parser.error("invalid calibration pair count, batch, or maximum length")
    if args.group_size < 2 or args.group_size % 2:
        parser.error("group size must be even and at least two")
    if len(set(args.layers)) != len(args.layers):
        parser.error("layer names must be unique")
    if not torch.cuda.is_available():
        parser.error("CUDA required for real packed execution")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    source = Path(args.source)
    if not source.is_file():
        parser.error("checkpoint missing: " + str(source))

    # Calibration and held-out evaluation come from different datasets and pinned revisions.
    train = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    sick = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
    if not {"sentence1", "sentence2", "score"}.issubset(sick.column_names):
        raise ValueError("unexpected SICK-R dataset schema")
    calibration_indices, calibration = sampled_rows(train, args.calibration_pairs, args.seed)
    evaluation, overlap_count = exclude_exact_calibration_overlap(calibration, list(sick))
    if len(evaluation) < 3:
        raise ValueError("too few SICK-R pairs remain after overlap exclusion")
    sentence_counts = {}
    for row in evaluation:
        for key in ("sentence1", "sentence2"):
            sentence = normal(row[key])
            sentence_counts[sentence] = sentence_counts.get(sentence, 0) + 1
    repeated_sentences = {sentence for sentence, count in sentence_counts.items() if count > 1}
    pairs_with_repeated_sentence = sum(
        normal(row["sentence1"]) in repeated_sentences or normal(row["sentence2"]) in repeated_sentences
        for row in evaluation
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    for name in args.layers:
        if type(model.get_submodule(name)) is not torch.nn.Linear:
            raise ValueError("selected layer is not a standard Linear: " + name)

    started = time.perf_counter()
    importance = collect_importance(
        model, tokenizer, calibration, args.layers, args.batch, args.max_length
    )
    calibration_seconds = time.perf_counter() - started
    variants, byte_counts = build_variants(model, args.layers, importance, args.group_size)

    reference = get_embeddings(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
    reference_scores = task_metrics(evaluation, reference)
    results = {}
    drifts = {}
    cosine_scores = {}
    for method, quantized in variants.items():
        with replace_packed(model, quantized):
            packed_bytes = tensor_bytes(model)
            embeddings = get_embeddings(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
            metrics = task_metrics(evaluation, embeddings)
        drift = pair_drift(reference, embeddings)
        results[method] = {
            "task_metrics": {k: v for k, v in metrics.items() if k != "cosine_scores"},
            "pair_score_mae_vs_fp32": float(drift.mean()),
            "pair_score_mae_bootstrap_95pct": bootstrap_mean_interval(drift, seed=args.seed),
            "model_tensor_storage_bytes": packed_bytes,
        }
        drifts[method] = drift
        cosine_scores[method] = metrics["cosine_scores"]

    reduction = drifts["baseline"] - drifts["activation_weighted_clipping"]
    labels = np.asarray([float(row["score"]) for row in evaluation], dtype=np.float64)
    pearson_delta = results["activation_weighted_clipping"]["task_metrics"]["pearson"] - results["baseline"]["task_metrics"]["pearson"]
    report = {
        "status": "experimental_external_task_packed_int4_evaluation",
        "model": MODEL_ID,
        "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "calibration_dataset": "sentence-transformers/stsb",
        "calibration_revision": STSB_REVISION,
        "calibration_split": "train",
        "calibration_fingerprint": train._fingerprint,
        "calibration_indices": calibration_indices,
        "evaluation_dataset": "mteb/sickr-sts",
        "evaluation_revision": SICKR_REVISION,
        "evaluation_split": "test",
        "evaluation_fingerprint": sick._fingerprint,
        "evaluation_pairs_before_exact_overlap_filter": len(sick),
        "evaluation_pairs": len(evaluation),
        "exact_sentence_overlap_pairs_removed": overlap_count,
        "unique_normalized_sentence_count": len(sentence_counts),
        "repeated_normalized_sentence_count": len(repeated_sentences),
        "pairs_containing_repeated_sentences": int(pairs_with_repeated_sentence),
        "seed": args.seed,
        "layers": args.layers,
        "batch": args.batch,
        "max_length": args.max_length,
        "group_size": args.group_size,
        "ratios": [1.0, 0.95, 0.90, 0.85, 0.80, 0.75],
        "equal_weight_array_bytes": byte_counts,
        "calibration_seconds": calibration_seconds,
        "reference_task_metrics": {k: v for k, v in reference_scores.items() if k != "cosine_scores"},
        "results": results,
        "paired_absolute_drift_reduction_baseline_minus_activation_weighted": {
            "mean": float(reduction.mean()),
            "bootstrap_95pct": bootstrap_mean_interval(reduction, seed=args.seed),
        },
        "paired_pearson_delta_activation_weighted_minus_baseline": {
            "mean": float(pearson_delta),
            "bootstrap_95pct": paired_pearson_delta_interval(
                labels, cosine_scores["baseline"], cosine_scores["activation_weighted_clipping"],
                seed=args.seed,
            ),
            "bootstrap_draws": 1000,
            "bootstrap_chunk_draws": 32,
        },
        "caveat": (
            "SICK-R test is external to calibration but has one available split; exact sentence filtering "
            "does not remove paraphrases. Many SICK-R pairs reuse sentences, so pair-level bootstrap "
            "intervals violate independence and are descriptive only. This is one model, one calibration "
            "sample, and one GPU. Timing is not measured."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"results": results, "paired_drift_reduction": report["paired_absolute_drift_reduction_baseline_minus_activation_weighted"]}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
