"""External SICK-R evaluation of g32, g64, and rank-8 g64 residual recovery.

Calibration uses pinned STS-B train data; the pinned SICK-R test split is
evaluated in full after exact sentence overlap filtering. All variants execute
through the existing packed modules. Research-only; no checkpoint is written.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, load_fp32_reference
from openquant.research_residual import low_rank_residual
from openquant.research_sensitivity import pair_drift
from research_clipping_minilm import collect_importance, normal
from research_minilm_sensitivity import sampled_rows, get_embeddings
from research_packed_plan import tensor_bytes
from research_residual_minilm import replace_modules, spec_bytes
from research_task_eval import STSB_REVISION, SICKR_REVISION, task_metrics


DEFAULT_LAYERS = [f"encoder.layer.{i}.intermediate.dense" for i in (0, 2, 4, 5)]


def filter_exact_calibration_overlap(calibration, evaluation):
    used = {normal(row[key]) for row in calibration for key in ("sentence1", "sentence2")}
    kept = [row for row in evaluation
            if normal(row["sentence1"]) not in used and normal(row["sentence2"]) not in used]
    return kept, len(evaluation) - len(kept)


def sentence_reuse_summary(rows):
    counts = {}
    for row in rows:
        for key in ("sentence1", "sentence2"):
            value = normal(row[key])
            counts[value] = counts.get(value, 0) + 1
    repeated = {sentence for sentence, count in counts.items() if count > 1}
    affected_pairs = sum(
        normal(row["sentence1"]) in repeated or normal(row["sentence2"]) in repeated
        for row in rows
    )
    components = sentence_components(rows)
    component_sizes = sorted((len(group) for group in components), reverse=True)
    return {
        "unique_normalized_sentence_count": len(counts),
        "repeated_normalized_sentence_count": len(repeated),
        "pairs_containing_repeated_sentences": int(affected_pairs),
        "sentence_connected_component_count": len(components),
        "largest_sentence_component_pairs": component_sizes[0] if component_sizes else 0,
        "largest_sentence_component_pair_share": (component_sizes[0] / len(rows)) if rows and component_sizes else 0.0,
    }


def sentence_components(rows):
    """Return pair-index clusters connected by exact normalized sentence reuse."""
    parent = {}
    rank = {}

    def find(item):
        if item not in parent:
            parent[item] = item
            rank[item] = 0
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left, right):
        left, right = find(left), find(right)
        if left == right:
            return
        if rank[left] < rank[right]:
            left, right = right, left
        parent[right] = left
        if rank[left] == rank[right]:
            rank[left] += 1

    for row in rows:
        union(normal(row["sentence1"]), normal(row["sentence2"]))
    groups = {}
    for index, row in enumerate(rows):
        root = find(normal(row["sentence1"]))
        groups.setdefault(root, []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in groups.values()]


def assert_within_g32_budget(array_bytes, model_bytes=None):
    """Require each candidate's selected storage to be no greater than g32."""
    if "int4_g32" not in array_bytes or array_bytes["int4_g32"] <= 0:
        raise ValueError("positive int4_g32 byte budget is required")
    if any(value > array_bytes["int4_g32"] for value in array_bytes.values()):
        raise ValueError("candidate selected-weight bytes exceed g32 budget")
    if model_bytes is not None:
        if "int4_g32" not in model_bytes or model_bytes["int4_g32"] <= 0:
            raise ValueError("positive int4_g32 model storage is required")
        if any(value > model_bytes["int4_g32"] for value in model_bytes.values()):
            raise ValueError("candidate model tensor storage exceeds g32")


def component_pearson_delta_interval(labels, baseline, candidate, components, *,
                                     seed=42, draws=1000, chunk_draws=128):
    """Cluster bootstrap Pearson delta using per-component sufficient statistics.

    Each resample draws connected sentence components, then pools their six
    sums (n, sum(y), sum(y²), sum(x), sum(x²), sum(y*x)). This preserves exact
    sentence reuse within a component without materializing sentence rows.
    """
    arrays = [np.asarray(v, dtype=np.float64) for v in (labels, baseline, candidate)]
    if any(v.ndim != 1 or len(v) < 3 or v.shape != arrays[0].shape or not np.isfinite(v).all()
           for v in arrays):
        raise ValueError("expected matching finite one-dimensional arrays")
    if not components or any(len(g) == 0 for g in components):
        raise ValueError("need nonempty sentence components")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    if isinstance(chunk_draws, bool) or not isinstance(chunk_draws, int) or chunk_draws < 1:
        raise ValueError("chunk_draws must be a positive integer")
    y, base, cand = arrays
    all_indices = np.concatenate(components)
    if len(all_indices) != len(y) or not np.array_equal(np.sort(all_indices), np.arange(len(y))):
        raise ValueError("sentence components must partition every pair index exactly once")

    def stats(x, idx):
        yy, xx = y[idx], x[idx]
        return np.asarray([len(idx), yy.sum(), np.square(yy).sum(), xx.sum(),
                           np.square(xx).sum(), (yy * xx).sum()], dtype=np.float64)

    base_stats = np.stack([stats(base, group) for group in components])
    candidate_stats = np.stack([stats(cand, group) for group in components])

    def corr(total):
        n, sy, sy2, sx, sx2, syx = total.T
        cov = syx - sy * sx / n
        vy = sy2 - sy * sy / n
        vx = sx2 - sx * sx / n
        denom = np.sqrt(np.maximum(vy, 0) * np.maximum(vx, 0))
        return np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom > 0)

    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, chunk_draws):
        count = min(chunk_draws, draws - start)
        chosen = rng.integers(0, len(components), size=(count, len(components)))
        base_total = base_stats[chosen].sum(axis=1)
        cand_total = candidate_stats[chosen].sum(axis=1)
        base_r, cand_r = corr(base_total), corr(cand_total)
        if not np.isfinite(base_r).all() or not np.isfinite(cand_r).all():
            raise ValueError("a component bootstrap resample has undefined Pearson correlation")
        deltas[start:start + count] = cand_r - base_r
    return [float(v) for v in np.quantile(deltas, [0.025, 0.975])]


def component_mean_interval(values, components, *, seed=42, draws=1000, chunk_draws=128):
    """Cluster bootstrap interval for a per-pair mean over sentence components."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite one-dimensional vector")
    all_indices = np.concatenate(components) if components else np.asarray([], dtype=np.int64)
    if len(all_indices) != len(values) or not np.array_equal(np.sort(all_indices), np.arange(len(values))):
        raise ValueError("sentence components must partition every pair index exactly once")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    sums = np.asarray([values[group].sum() for group in components], dtype=np.float64)
    sizes = np.asarray([len(group) for group in components], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, chunk_draws):
        count = min(chunk_draws, draws - start)
        chosen = rng.integers(0, len(components), size=(count, len(components)))
        means[start:start + count] = sums[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def make_variants(model, layer_names, importance, rank):
    variants = {"int4_g32": {}, "int4_g64": {},
                "g64_unweighted_residual": {}, "g64_weighted_residual": {}}
    for name in layer_names:
        weight = model.get_submodule(name).weight.detach()
        array = weight.float().cpu().numpy()
        q32 = quantize_int4_groupwise(array, 32)
        q64 = quantize_int4_groupwise(array, 64)
        residual = weight.float() - torch.from_numpy(dequantize_int4_groupwise(q64).copy()).to(weight.device)
        unweighted = low_rank_residual(residual, torch.ones(residual.shape[1], device=residual.device), rank)
        weighted = low_rank_residual(
            residual, torch.from_numpy(importance[name]).to(residual.device), rank
        )
        variants["int4_g32"][name] = (q32, None)
        variants["int4_g64"][name] = (q64, None)
        variants["g64_unweighted_residual"][name] = (q64, tuple(x.cpu() for x in unweighted))
        variants["g64_weighted_residual"][name] = (q64, tuple(x.cpu() for x in weighted))
    byte_counts = {
        method: sum(spec_bytes(q, factors) for q, factors in specs.values())
        for method, specs in variants.items()
    }
    assert_within_g32_budget(byte_counts)
    return variants, byte_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--calibration-pairs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    args = parser.parse_args()
    if args.calibration_pairs < 3 or args.batch < 1 or args.rank < 1 or not 4 <= args.max_length <= 512:
        parser.error("invalid calibration count, batch, rank, or maximum length")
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

    train = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    sick = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
    if not {"sentence1", "sentence2", "score"}.issubset(sick.column_names):
        raise ValueError("unexpected SICK-R schema")
    calibration_indices, calibration = sampled_rows(train, args.calibration_pairs, args.seed)
    evaluation, overlap_count = filter_exact_calibration_overlap(calibration, list(sick))
    if len(evaluation) < 3:
        raise ValueError("too few SICK-R pairs remain after overlap filtering")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    for name in args.layers:
        layer = model.get_submodule(name)
        if type(layer) is not torch.nn.Linear or args.rank > min(layer.weight.shape):
            raise ValueError("selected layer must be Linear with rank-compatible shape: " + name)
    importance = collect_importance(model, tokenizer, calibration, args.layers, args.batch, args.max_length)
    variants, array_bytes = make_variants(model, args.layers, importance, args.rank)
    reference = get_embeddings(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
    reference_metrics = task_metrics(evaluation, reference)
    reference_storage = tensor_bytes(model)
    results, drifts, scores, storage = {}, {}, {}, {}
    for method, specs in variants.items():
        with replace_modules(model, specs):
            embeddings = get_embeddings(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
            storage[method] = tensor_bytes(model)
        metrics = task_metrics(evaluation, embeddings)
        drift = pair_drift(reference, embeddings)
        scores[method] = metrics["cosine_scores"]
        drifts[method] = drift
        results[method] = {
            "pearson": metrics["pearson"],
            "spearman": metrics["spearman"],
            "pair_score_mae_vs_fp32": float(drift.mean()),
            "selected_weight_and_factor_bytes": array_bytes[method],
            "model_tensor_storage_bytes": storage[method],
        }
    assert_within_g32_budget(array_bytes, storage)

    labels = np.asarray([float(row["score"]) for row in evaluation], dtype=np.float64)
    components = sentence_components(evaluation)
    comparisons = {}
    for method in ("int4_g64", "g64_unweighted_residual", "g64_weighted_residual"):
        drift_reduction = drifts["int4_g32"] - drifts[method]
        comparisons[method] = {
            "pearson_delta_vs_g32": results[method]["pearson"] - results["int4_g32"]["pearson"],
            "pearson_delta_sentence_component_bootstrap_95pct": component_pearson_delta_interval(
                labels, scores["int4_g32"], scores[method], components, seed=args.seed,
            ),
            "spearman_delta_vs_g32": results[method]["spearman"] - results["int4_g32"]["spearman"],
            "mean_drift_reduction_vs_g32": float(drift_reduction.mean()),
            "drift_reduction_sentence_component_bootstrap_95pct": component_mean_interval(
                drift_reduction, components, seed=args.seed,
            ),
        }
    report = {
        "status": "experimental_packed_residual_external_task_evaluation",
        "model": MODEL_ID,
        "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "calibration_dataset": "sentence-transformers/stsb",
        "calibration_revision": STSB_REVISION,
        "calibration_split": "train",
        "calibration_fingerprint": train._fingerprint,
        "calibration_indices": calibration_indices,
        "evaluation_dataset": "mteb/sickr-sts",
        "evaluation_revision": SICKR_REVISION,
        "evaluation_split": "test",
        "evaluation_fingerprint": sick._fingerprint,
        "evaluation_pairs_before_filter": len(sick),
        "evaluation_pairs": len(evaluation),
        "exact_sentence_overlap_pairs_removed": overlap_count,
        **sentence_reuse_summary(evaluation),
        "seed": args.seed,
        "layers": args.layers,
        "rank": args.rank,
        "group_sizes": [32, 64],
        "batch": args.batch,
        "max_length": args.max_length,
        "array_byte_budget_reference": "int4_g32",
        "selected_weight_and_factor_bytes": array_bytes,
        "fp32_model_tensor_storage_bytes": reference_storage,
        "results": results,
        "reference_pearson": reference_metrics["pearson"],
        "reference_spearman": reference_metrics["spearman"],
        "comparisons_vs_g32": comparisons,
        "bootstrap": {"draws": 1000, "component_chunk_draws": 128,
                      "correlation_interval_unit": "connected components of exact normalized sentence reuse"},
        "caveat": (
            "SICK-R test is external to STS-B calibration, but sentence reuse is pervasive. Component "
            "bootstrap preserves exact reuse clusters, yet cannot remove semantic/paraphrase dependence; "
            "the large largest component makes intervals descriptive, not generalization guarantees. "
            "Exact overlap filtering does not remove paraphrases. The residual branch is unfused and is "
            "not a deployable checkpoint or speed claim; one model, one calibration sample, and one GPU."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"bytes": array_bytes, "results": results, "comparisons_vs_g32": comparisons}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
