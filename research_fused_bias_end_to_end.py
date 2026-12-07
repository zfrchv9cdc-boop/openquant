"""End-to-end eager and CUDA Graph comparison for experimental fused-bias INT4."""

import argparse
from copy import deepcopy
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Linear,
    encode_sentences,
    load_fp32_reference,
    load_packed_model,
)
from openquant.research_fused_bias import int4_linear_fused_bias
from research_minilm_sensitivity import sampled_rows
from research_packed_plan import tensor_bytes


DEFAULT_SHAPES = ("1x16", "4x32", "8x64")


class ResearchFusedInt4Linear(nn.Module):
    """Local experimental Linear wrapper; no checkpoint or public API changes."""

    def __init__(self, original, group_size=32):
        super().__init__()
        if isinstance(original, PackedInt4Linear):
            self.in_features = original.in_features
            self.out_features = original.out_features
            self.group_size = original.group_size
            packed = original.packed.detach().clone()
            scales = original.scales.detach().clone()
            bias = None if original.bias is None else original.bias.detach().clone()
        elif type(original) is nn.Linear:
            weights = original.weight.detach().float().cpu().numpy()
            quantized = quantize_int4_groupwise(weights, group_size)
            self.in_features = original.in_features
            self.out_features = original.out_features
            self.group_size = group_size
            packed = torch.from_numpy(quantized.data.copy()).reshape(-1)
            scales = torch.from_numpy(quantized.scales.copy())
            bias = None if original.bias is None else original.bias.detach().clone()
        else:
            raise TypeError("expected PackedInt4Linear or standard Linear")
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("Linear input dimension mismatch")
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_features).to(torch.float16).contiguous()
        output = int4_linear_fused_bias(
            flat, self.packed, self.scales, self.out_features,
            self.group_size, self.bias,
        )
        return output.reshape(*shape, self.out_features).to(x.dtype)


def parse_shape(spec):
    try:
        batch_text, sequence_text = spec.lower().split("x", maxsplit=1)
        batch, sequence = int(batch_text), int(sequence_text)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("shape must be BATCHxSEQUENCE, e.g. 4x32") from error
    if batch < 1 or sequence < 4 or batch > 128 or sequence > 512:
        raise ValueError("shape dimensions are outside supported bounds")
    return batch, sequence


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_archive_source(source, archive):
    source = Path(source)
    archive = Path(archive)
    manifest_path = archive.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    actual_source_sha = file_sha256(source)
    expected_source_sha = manifest.get("source_sha256")
    if not isinstance(expected_source_sha, str) or actual_source_sha != expected_source_sha:
        raise ValueError("packed archive manifest source_sha256 does not match FP32 source")
    return {
        "source_sha256": actual_source_sha,
        "archive_sha256": file_sha256(archive),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "manifest_source_sha256": expected_source_sha,
        "manifest_source_bytes": manifest.get("source_bytes"),
    }


def linear_paths(model):
    return tuple(name for name, module in model.named_modules() if type(module) is nn.Linear)


def replace_linears(model, group_size=32, fused=False):
    """Replace every Linear in-place; return stable path/count coverage evidence."""
    paths = linear_paths(model)
    for name in paths:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        original = getattr(parent, attr)
        if fused:
            replacement = ResearchFusedInt4Linear(original, group_size)
        else:
            quantized = quantize_int4_groupwise(
                original.weight.detach().float().cpu().numpy(), group_size
            )
            replacement = PackedInt4Linear(
                original, quantized.data, quantized.scales, quantized.shape, group_size
            )
        setattr(parent, attr, replacement)
    return {"linear_count": len(paths), "linear_paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest()}


def packed_int4_paths(model):
    return tuple(name for name, module in model.named_modules() if isinstance(module, PackedInt4Linear))


def fuse_packed_linears(model):
    """Replace only packed Linear modules and preserve their existing codes/scales."""
    paths = packed_int4_paths(model)
    if not paths:
        raise ValueError("model contains no PackedInt4Linear modules")
    for name in paths:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, ResearchFusedInt4Linear(getattr(parent, attr)))
    return {"linear_count": len(paths), "linear_paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest()}


def relative_l2(actual, reference):
    if actual.shape != reference.shape or actual.numel() == 0:
        raise ValueError("outputs must have matching nonempty shapes")
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("outputs must be finite")
    denominator = torch.linalg.vector_norm(reference.float()).item()
    numerator = torch.linalg.vector_norm((actual - reference).float()).item()
    return numerator / denominator if denominator else (0.0 if numerator == 0 else None)


def median_interval(values, seed, draws=2000):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("need at least two finite timings")
    rng = np.random.default_rng(seed)
    samples = x[rng.integers(0, x.size, size=(draws, x.size))]
    return [float(v) for v in np.quantile(np.median(samples, axis=1), [.025, .975])]


def paired_delta_stats(reference, candidate, seed):
    if len(reference) != len(candidate) or len(reference) < 2:
        raise ValueError("paired timing samples must have equal length >= 2")
    delta = [float(right - left) for left, right in zip(reference, candidate)]
    return {"candidate_minus_reference_median_ms": statistics.median(delta),
            "paired_median_bootstrap_95pct_ms": median_interval(delta, seed),
            "paired_delta_samples_ms": delta}


def pair_similarities(embeddings):
    if embeddings.ndim != 2 or embeddings.shape[0] < 6 or embeddings.shape[0] % 2:
        raise ValueError("need an even [2*pairs, dim] embedding tensor with at least 3 pairs")
    return (embeddings[0::2] * embeddings[1::2]).sum(dim=1)


def labeled_similarity_metrics(gold_scores, predictions):
    gold = np.asarray(gold_scores, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if gold.ndim != 1 or predicted.ndim != 1 or gold.shape != predicted.shape or gold.size < 3:
        raise ValueError("gold and predicted scores must be matching vectors with >= 3 pairs")
    if not np.isfinite(gold).all() or not np.isfinite(predicted).all():
        raise ValueError("similarity scores must be finite")
    if np.unique(gold).size < 2 or np.unique(predicted).size < 2:
        raise ValueError("similarity scores must not be constant")
    return {"pearson": float(pearsonr(gold, predicted).statistic),
            "spearman": float(spearmanr(gold, predicted).statistic)}


def evaluate_gates(shapes, storage_bytes, quality_pairs):
    fp16_bytes = storage_bytes.get("fp16_reference")
    fused_bytes = storage_bytes.get("fused_bias_int4")
    if fp16_bytes and fused_bytes:
        ratio = fused_bytes / fp16_bytes
        storage_gate = {"status": "pass" if ratio <= .70 else "fail",
                        "fused_to_fp16_tensor_bytes_ratio": ratio,
                        "maximum_ratio": .70}
    else:
        storage_gate = {"status": "inconclusive", "reason": "model storage bytes unavailable"}

    rows = []
    for shape in shapes:
        quality = shape.get("labeled_stsb_quality")
        if quality is None:
            quality_gate = {"status": "inconclusive", "reason": "labeled STS-B quality was not requested"}
        else:
            spearman_f16 = quality["metrics_vs_stsb_labels"]["fp16_reference"]["spearman"]
            spearman_fused = quality["metrics_vs_stsb_labels"]["fused_bias_int4"]["spearman"]
            gap = spearman_f16 - spearman_fused
            quality_gate = {"status": "pass" if gap <= .01 else "fail",
                            "fp16_minus_fused_spearman": gap,
                            "maximum_gap": .01}

        graph = shape.get("cuda_graph", {})
        fused_graph = graph.get("fused_bias_int4", {})
        fp16_graph = graph.get("fp16_reference", {})
        if fused_graph.get("status") != "captured" or fp16_graph.get("status") != "captured":
            graph_gate = {"status": "inconclusive", "reason": "fused and FP16 CUDA Graph timings are not both available"}
        else:
            fused_ms, fp16_ms = fused_graph["median_ms"], fp16_graph["median_ms"]
            if not np.isfinite(fused_ms) or not np.isfinite(fp16_ms) or fused_ms <= 0 or fp16_ms <= 0:
                graph_gate = {"status": "inconclusive", "reason": "invalid CUDA Graph timing"}
            else:
                ratio = fused_ms / fp16_ms
                graph_gate = {"status": "pass" if ratio <= 1.10 else "fail",
                              "fused_to_fp16_graph_median_ratio": ratio,
                              "maximum_ratio": 1.10}
        rows.append({"shape": shape["shape"], "quality_spearman_gate": quality_gate,
                     "storage_gate": dict(storage_gate), "graph_latency_gate": graph_gate})
    return rows


def eager_measure(operations, repeats, seed):
    with torch.inference_mode():
        for fn in operations.values():
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        rng = random.Random(seed)
        events = []
        for _ in range(repeats):
            names = list(operations)
            rng.shuffle(names)
            for name in names:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                operations[name]()
                end.record()
                events.append((name, start, end))
        torch.cuda.synchronize()
    values = {name: [] for name in operations}
    for name, start, end in events:
        values[name].append(float(start.elapsed_time(end)))
    return values


def capture_graph(model, tokens, min_free_bytes, *, reference_output=None):
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < min_free_bytes:
        return {"status": "skipped_low_free_memory", "free_bytes": free_bytes,
                "required_free_bytes": min_free_bytes, "total_bytes": total_bytes}
    if reference_output is None:
        with torch.inference_mode():
            eager_reference = encode_sentences(model, tokens).detach().clone()
            torch.cuda.synchronize()
        reference_kind = "same_model_eager"
    else:
        if not isinstance(reference_output, torch.Tensor):
            raise TypeError("reference_output must be a torch.Tensor")
        eager_reference = reference_output.detach().clone()
        reference_kind = "caller_supplied"
    try:
        static_tokens = {key: value.clone() for key, value in tokens.items()}
        with torch.inference_mode():
            for _ in range(3):
                encode_sentences(model, static_tokens)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_output = encode_sentences(model, static_tokens)
            graph.replay()
            torch.cuda.synchronize()
    except Exception as error:
        return {"status": "capture_failed", "reason": f"{type(error).__name__}: {error}",
                "free_bytes_before_capture": free_bytes, "total_bytes": total_bytes}
    # Correctness failures are raised, not downgraded to a capture warning.
    torch.testing.assert_close(captured_output, eager_reference, rtol=1e-5, atol=1e-5)
    graph_error = (captured_output.float() - eager_reference.float()).abs()
    return {"status": "captured", "graph": graph, "output": captured_output,
            "static_tokens": static_tokens, "free_bytes_before_capture": free_bytes,
            "total_bytes": total_bytes,
            "replay_validation": {
                "status": "passed",
                "reference_kind": reference_kind,
                "relative_l2_vs_reference": relative_l2(captured_output, eager_reference),
                # Preserve the existing report key for older consumers.
                "relative_l2_vs_eager": relative_l2(captured_output, eager_reference),
                "max_abs_error": float(graph_error.max().item()),
            }}


def graph_measure_interleaved(captures, repeats, seed):
    active = {name: capture for name, capture in captures.items()
              if capture.get("status") == "captured"}
    events = []
    rng = random.Random(seed)
    with torch.inference_mode():
        for _ in range(repeats):
            names = list(active)
            rng.shuffle(names)
            for name in names:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                active[name]["graph"].replay()
                end.record()
                events.append((name, start, end))
        torch.cuda.synchronize()
    samples = {name: [] for name in active}
    for name, start, end in events:
        samples[name].append(float(start.elapsed_time(end)))
    results = {}
    for name, capture in captures.items():
        if capture.get("status") != "captured":
            results[name] = {key: value for key, value in capture.items()
                             if key not in ("graph", "output", "static_tokens")}
            continue
        values = samples[name]
        results[name] = {"status": "captured", "median_ms": statistics.median(values),
                         "median_bootstrap_95pct_ms": median_interval(values, seed),
                         "samples_ms": values,
                         "free_bytes_before_capture": capture["free_bytes_before_capture"],
                         "replay_validation": capture["replay_validation"]}
    return results


def tokenize_shape(tokenizer, texts, batch, sequence, device):
    selected = [texts[index % len(texts)] for index in range(batch)]
    tokens = tokenizer(selected, padding="max_length", truncation=True,
                       max_length=sequence, return_tensors="pt")
    return {key: value.to(device).contiguous() for key, value in tokens.items()}


def evaluate_quality_pairs(models, tokenizer, rows, sequence, batch_size):
    pair_texts = [sentence for row in rows
                  for sentence in (row["sentence1"], row["sentence2"])]
    gold = [float(row["score"]) for row in rows]
    predictions = {}
    for name, model in models.items():
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(pair_texts), batch_size):
                tokens = tokenizer(pair_texts[start:start + batch_size],
                                   padding="max_length", truncation=True,
                                   max_length=sequence, return_tensors="pt")
                tokens = {key: value.to("cuda").contiguous() for key, value in tokens.items()}
                chunks.append(encode_sentences(model, tokens).detach().cpu())
        embeddings = torch.cat(chunks, dim=0)
        predictions[name] = pair_similarities(embeddings).numpy()

    existing = torch.from_numpy(predictions["existing_int4"])
    fused = torch.from_numpy(predictions["fused_bias_int4"])
    torch.testing.assert_close(fused, existing, rtol=1e-6, atol=1e-6)
    score_delta = np.abs(predictions["fused_bias_int4"] - predictions["existing_int4"])
    return {
        "pairs": len(rows),
        "sequence_length": sequence,
        "inference_batch_size": batch_size,
        "gold_scores": gold,
        "predicted_cosine_similarities": {
            name: values.tolist() for name, values in predictions.items()
        },
        "metrics_vs_stsb_labels": {
            name: labeled_similarity_metrics(gold, values)
            for name, values in predictions.items()
        },
        "fused_vs_existing_score_equivalence": {
            "status": "passed",
            "atol": 1e-6,
            "rtol": 1e-6,
            "mean_absolute_score_difference": float(score_delta.mean()),
            "max_absolute_score_difference": float(score_delta.max()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--archive", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--quality-pairs", type=int, default=0,
                        help="evaluate labeled STS-B correlations on N sampled pairs (0 disables)")
    parser.add_argument("--quality-batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--min-free-mb", type=int, default=1024)
    parser.add_argument("--skip-graphs", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    if (args.pairs < 3 or args.quality_pairs < 0 or (0 < args.quality_pairs < 3)
            or args.quality_batch < 1
            or args.repeats < 2 or args.min_free_mb < 0):
        parser.error("invalid pairs, quality-pairs, quality-batch, repeats, or memory threshold")
    try:
        shapes = [parse_shape(item) for item in args.shapes]
    except ValueError as error:
        parser.error(str(error))
    if len(set(shapes)) != len(shapes):
        parser.error("shape specifications must be unique")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new file")

    source = Path(args.source)
    archive = Path(args.archive)
    provenance = verify_archive_source(source, archive)
    dataset = load_dataset("sentence-transformers/stsb", split="validation")
    max_batch = max(batch for batch, _ in shapes)
    pair_count = max(args.pairs, args.quality_pairs, (max_batch + 1) // 2)
    indices, rows = sampled_rows(dataset, pair_count, args.seed)
    texts = [sentence for row in rows for sentence in (row["sentence1"], row["sentence2"])]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    fp32_cpu = load_fp32_reference(source).eval()
    fp32_inventory = linear_paths(fp32_cpu)
    fp16_model = deepcopy(fp32_cpu).half().eval()
    if linear_paths(fp16_model) != fp32_inventory:
        raise RuntimeError("FP16 reference does not preserve the FP32 Linear inventory")
    baseline_int4, archive_counts = load_packed_model(archive)
    baseline_paths = packed_int4_paths(baseline_int4)
    checkpoint_group_sizes = sorted({module.group_size for module in baseline_int4.modules()
                                     if isinstance(module, PackedInt4Linear)})
    baseline_coverage = {"linear_count": len(baseline_paths),
                         "linear_paths_sha256": hashlib.sha256("\n".join(baseline_paths).encode()).hexdigest(),
                         "packed_checkpoint_counts": archive_counts}
    if baseline_paths != fp32_inventory:
        raise RuntimeError("packed archive Linear coverage differs from the FP32 model")
    fused_int4 = deepcopy(baseline_int4)
    fused_coverage = fuse_packed_linears(fused_int4)
    fp32_model = fp32_cpu.cuda().eval()
    baseline_int4 = baseline_int4.cuda().eval()
    fused_int4 = fused_int4.cuda().eval()
    fp16_model = fp16_model.cuda().eval()
    del fp32_cpu

    models = {"existing_int4": baseline_int4, "fused_bias_int4": fused_int4,
              "fp16_reference": fp16_model, "fp32_reference": fp32_model}
    model_bytes = {name: tensor_bytes(model) for name, model in models.items()}
    if (baseline_coverage["linear_count"] != fused_coverage["linear_count"]
            or baseline_coverage["linear_paths_sha256"] != fused_coverage["linear_paths_sha256"]
            or baseline_coverage["linear_count"] != len(fp32_inventory)):
        raise RuntimeError("INT4 variants do not cover the same FP32 Linear inventory")

    min_free_bytes = args.min_free_mb * 1024 * 1024
    torch.cuda.reset_peak_memory_stats()
    results = []
    for shape_index, (batch, sequence) in enumerate(shapes):
        tokens = tokenize_shape(tokenizer, texts, batch, sequence, "cuda")
        with torch.inference_mode():
            reference = encode_sentences(fp32_model, tokens).detach().clone()
            outputs = {name: encode_sentences(model, tokens).detach().clone()
                       for name, model in models.items() if name != "fp32_reference"}
        quality = {name: {"relative_l2": relative_l2(value, reference),
                          "max_abs": float((value.float() - reference.float()).abs().max().item())}
                   for name, value in outputs.items()}
        operations = {name: (lambda model=model: encode_sentences(model, tokens))
                      for name, model in models.items()}
        eager = eager_measure(operations, args.repeats, args.seed + shape_index)
        eager_stats = {
            name: {"median_ms": statistics.median(values),
                   "median_bootstrap_95pct_ms": median_interval(values, args.seed + shape_index),
                   "samples_ms": values}
            for name, values in eager.items()
        }
        eager_paired_deltas = {
            name: paired_delta_stats(eager["existing_int4"], eager[name], args.seed + shape_index)
            for name in ("fused_bias_int4", "fp16_reference", "fp32_reference")
        }
        graph_stats = {}
        graph_paired_deltas = {}
        if not args.skip_graphs:
            captures = {model_name: capture_graph(model, tokens, min_free_bytes)
                        for model_name, model in models.items()}
            graph_stats = graph_measure_interleaved(captures, args.repeats, args.seed + shape_index)
            if graph_stats["existing_int4"].get("status") == "captured":
                for name in ("fused_bias_int4", "fp16_reference", "fp32_reference"):
                    if graph_stats[name].get("status") == "captured":
                        graph_paired_deltas[name] = paired_delta_stats(
                            graph_stats["existing_int4"]["samples_ms"],
                            graph_stats[name]["samples_ms"], args.seed + shape_index,
                        )
                    else:
                        graph_paired_deltas[name] = {
                            "status": "unavailable",
                            "reason": graph_stats[name].get("reason", graph_stats[name].get("status")),
                        }
            else:
                for name in ("fused_bias_int4", "fp16_reference", "fp32_reference"):
                    graph_paired_deltas[name] = {
                        "status": "unavailable",
                        "reason": "existing INT4 CUDA Graph was not captured",
                    }
            del captures
        quality_evaluation = None
        if args.quality_pairs:
            quality_evaluation = evaluate_quality_pairs(
                models, tokenizer, rows[:args.quality_pairs], sequence, args.quality_batch
            )
        results.append({
            "shape": {"batch": batch, "sequence": sequence,
                      "input_ids": list(tokens["input_ids"].shape)},
            "quality_vs_fp32": quality,
            "eager": eager_stats,
            "eager_paired_deltas_vs_existing_int4": eager_paired_deltas,
            "cuda_graph": graph_stats,
            "cuda_graph_paired_deltas_vs_existing_int4": graph_paired_deltas,
            "labeled_stsb_quality": quality_evaluation,
        })
        print(f"{batch}x{sequence}", {
            name: round(value["median_ms"], 5) for name, value in eager_stats.items()
        }, flush=True)

    report = {
        "status": "experimental_end_to_end_fused_bias_int4_shapes",
        "model": MODEL_ID,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "packed_archive": str(archive),
        "packed_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "checkpoint_provenance": provenance,
        "dataset": "sentence-transformers/stsb",
        "split": "validation",
        "dataset_fingerprint": dataset._fingerprint,
        "sample_indices": indices,
        "quality_pair_count": args.quality_pairs,
        "quality_sample_indices": indices[:args.quality_pairs],
        "seed": args.seed,
        "packed_checkpoint_group_sizes": checkpoint_group_sizes,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "linear_coverage": {
            "fp32_linear_count": len(fp32_inventory),
            "existing_int4_full_archive": baseline_coverage,
            "fused_bias_int4": fused_coverage,
            "fp16_linear_count": len(linear_paths(fp16_model)),
            "fp16_linear_paths_sha256": hashlib.sha256("\n".join(linear_paths(fp16_model)).encode()).hexdigest(),
            "all_linear_path_sets_equal": True,
        },
        "unique_model_tensor_storage_bytes": model_bytes,
        "repeats": args.repeats,
        "graph_memory_gate_min_free_bytes": min_free_bytes,
        "peak_allocated_bytes_including_all_models": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes_including_all_models": torch.cuda.max_memory_reserved(),
        "timing": "whole encode_sentences eager or graph replay; fixed STS text inputs; CUDA events; variants randomized/interleaved each iteration; paired deltas use same iteration samples; one sync after event batch",
        "graph_policy": "Each variant/shape is captured into PyTorch's default private graph pool after a free-VRAM preflight; captures remain alive together for randomized paired replay timing, then are released by dropping local references. No pools are shared and no process/application cleanup is performed.",
        "caveat": "Experimental only. Existing INT4 loads the full packed checkpoint including compressed embeddings; fused INT4 swaps only its packed Linear modules and preserves their codes/scales. FP16/FP32 reference uses the same 37 Linear paths. Correlations are descriptive on the requested STS-B sample; they are not a broad model-quality acceptance. Shape-level timing does not establish general serving throughput or a speedup.",
        "shapes": results,
        "preregistered_screening_gates": evaluate_gates(results, model_bytes, args.quality_pairs),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("Report:", output)


if __name__ == "__main__":
    main()
