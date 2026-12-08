"""Held-out quality, storage, VRAM, and latency audit for G64 budget plans.

This is a research evaluator, not a production API. It compares the executable
planned checkpoint with FP32, FP16, uniform INT4-G32, and uniform INT4-G64 on
the pinned STS12 test split after removing exact calibration sentence overlap.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences
from research_bnb_baseline import (
    STSB_REVISION,
    component_correlation_deltas,
    pair_scores,
    sentence_components,
    tokenize_batches,
)
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph,
    eager_measure,
    graph_measure_interleaved,
    median_interval,
    paired_delta_stats,
    tokenize_shape,
)
from research_mixed_checkpoint_eval import (
    evaluate_quality_and_memory,
    interleaved_text_wall,
    load_variant,
    sha256_file,
)
from research_mixed_sts12_eval import (
    STS12_NAME,
    STS12_REVISION,
    prepare_test_rows,
)
from research_packed_plan import tensor_bytes


def validate_archive(path, source_sha256, *, group_size, quantized_count,
                     preserved_raw_names=()):
    """Verify source identity and the exact packed/raw inventory."""
    archive = Path(path)
    manifest_path = archive.with_suffix(".json")
    if not archive.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("checkpoint and sidecar manifest are both required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("format") != "openquant-int4-checkpoint-v1":
        raise ValueError("unrecognized OpenQuant checkpoint format")
    if manifest.get("source_sha256") != source_sha256:
        raise ValueError("checkpoint source hash differs from the FP32 source")
    packed = [entry for entry in manifest.get("entries", [])
              if entry.get("mode") == "int4_groupwise"]
    if len(packed) != quantized_count:
        raise ValueError("checkpoint has an unexpected packed tensor count")
    if any(entry.get("group_size") != group_size for entry in packed):
        raise ValueError("checkpoint has an unexpected group size")
    actual_raw = manifest.get("preserved_raw_names", [])
    expected_raw = sorted(preserved_raw_names)
    if sorted(actual_raw) != expected_raw:
        raise ValueError("checkpoint preserved-weight list differs from the plan")
    return {
        "archive_sha256": sha256_file(archive),
        "manifest_sha256": sha256_file(manifest_path),
        "archive_bytes": archive.stat().st_size,
        "manifest_bytes": manifest_path.stat().st_size,
        "total_checkpoint_manifest_bytes": archive.stat().st_size + manifest_path.stat().st_size,
        "group_size": group_size,
        "quantized_tensor_count": len(packed),
        "preserved_raw_names": sorted(actual_raw),
    }


def validate_candidate_report(report, source, candidate):
    """Tie the packed artifact to the exact source and calibration decision."""
    source_sha256 = sha256_file(source)
    if report.get("source_sha256") != source_sha256:
        raise ValueError("calibration report belongs to a different FP32 source")
    candidate_path = Path(candidate)
    if report.get("checkpoint_sha256") != sha256_file(candidate_path):
        raise ValueError("candidate checkpoint hash differs from calibration report")
    manifest_path = candidate_path.with_suffix(".json")
    if report.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("candidate manifest hash differs from calibration report")
    if report.get("dataset") != "sentence-transformers/stsb" or report.get("split") != "train":
        raise ValueError("planner must have calibrated on the pinned STS-B train split")
    if report.get("dataset_revision") != STSB_REVISION:
        raise ValueError("planner STS-B revision differs from the pinned revision")
    chosen = report.get("chosen", {})
    layers = chosen.get("preserved_layers")
    if not isinstance(layers, list) or len(layers) != len(set(layers)):
        raise ValueError("planner report lacks a valid preserved-layer decision")
    expected_raw = [name + ".weight" for name in layers]
    if sorted(expected_raw) != sorted(json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                                      .get("preserved_raw_names", [])):
        raise ValueError("candidate raw weights do not match the selected plan")
    return source_sha256, expected_raw


def evaluate_quality(name, archive, source, batches, rows, draws, seed):
    measured = evaluate_quality_and_memory(name, archive, source, batches, rows, "cuda")
    scores = np.asarray(measured["pair_scores"], dtype=np.float64)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise RuntimeError(name + " produced invalid pair scores")
    measured["pair_scores"] = scores
    measured.pop("embeddings", None)
    measured["quality_vs_labels"]["pair_count"] = len(rows)
    return measured


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-report", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--uniform-int4", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--uniform-g64", default="reports/research_g64_calibration_baseline.safetensors")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quality-batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--shapes", nargs="+", default=("1x16", "4x32", "8x64"))
    parser.add_argument("--graph-repeats", type=int, default=30)
    parser.add_argument("--text-repeats", type=int, default=20)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=8127)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--max-gpu-utilization", type=int, default=20)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for executable mixed-model evaluation")
    if (args.quality_batch < 1 or not 4 <= args.max_length <= 512
            or args.graph_repeats < 2 or args.text_repeats < 3
            or args.draws < 1 or args.min_free_mb < 0
            or not 0 <= args.max_gpu_utilization <= 100):
        parser.error("invalid batch, length, repeat, draw, or GPU gate settings")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")

    source = Path(args.source)
    candidate = Path(args.candidate)
    calibration_path = Path(args.calibration_report)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    source_sha256, expected_raw = validate_candidate_report(calibration, source, candidate)
    if calibration.get("status") != "experimental_train_calibration_no_heldout_validation":
        parser.error("planner report is not the expected train-only research report")
    calibration_indices = calibration.get("indices")
    if not isinstance(calibration_indices, list) or not calibration_indices:
        raise ValueError("calibration report lacks exact STS-B train indices")

    g32_info = validate_archive(
        args.uniform_int4, source_sha256, group_size=32, quantized_count=39)
    g64_info = validate_archive(
        args.uniform_g64, source_sha256, group_size=64, quantized_count=39)
    candidate_info = validate_archive(
        candidate, source_sha256, group_size=64,
        quantized_count=39 - len(expected_raw), preserved_raw_names=expected_raw)
    if candidate_info["total_checkpoint_manifest_bytes"] > g32_info["total_checkpoint_manifest_bytes"]:
        raise ValueError("candidate exceeds the matched G32 checkpoint-plus-manifest budget")
    if (candidate_info["archive_sha256"] != calibration.get("checkpoint_sha256")
            or candidate_info["manifest_sha256"] != calibration.get("manifest_sha256")):
        raise ValueError("candidate artifact changed after calibration")

    # Fail closed before model allocation, then repeat the checks before timing.
    check_no_known_game()
    idle_samples = check_idle_gpu(args.max_gpu_utilization)
    free_before, total_gpu = torch.cuda.mem_get_info()
    if free_before < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    calibration_dataset = load_dataset(
        "sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    if any(isinstance(i, bool) or not isinstance(i, int)
           or i < 0 or i >= len(calibration_dataset) for i in calibration_indices):
        raise ValueError("calibration report contains invalid STS-B train indices")
    calibration_rows = [calibration_dataset[i] for i in calibration_indices]
    dataset = load_dataset(STS12_NAME, revision=STS12_REVISION, split="test")
    if not {"sentence1", "sentence2", "score"}.issubset(dataset.column_names):
        raise ValueError("unexpected pinned STS12 dataset schema")
    rows, overlap_removed = prepare_test_rows(calibration_rows, list(dataset))
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    components = sentence_components(rows)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.quality_batch, args.max_length)

    paths = {
        "fp32": None,
        "fp16": None,
        "uniform_int4_g32": Path(args.uniform_int4),
        "uniform_int4_g64": Path(args.uniform_g64),
        "budgeted_g64_mixed": candidate,
    }
    expected_counts = {
        "fp32": None,
        "fp16": None,
        "uniform_int4_g32": {"linear": 37, "embedding": 2},
        "uniform_int4_g64": {"linear": 37, "embedding": 2},
        "budgeted_g64_mixed": {"linear": 37 - len(expected_raw), "embedding": 2},
    }
    measured = {}
    for name, archive in paths.items():
        check_no_known_game()
        measured[name] = evaluate_quality(
            name, archive, source, batches, rows, args.draws, args.seed)
        if measured[name]["loader_counts"] != expected_counts[name]:
            raise RuntimeError(name + " checkpoint loader inventory changed")
        print("completed full STS12 test", name, flush=True)

    reference_scores = measured["fp32"]["pair_scores"]
    baseline_scores = measured["uniform_int4_g32"]["pair_scores"]
    g64_scores = measured["uniform_int4_g64"]["pair_scores"]
    quality = {}
    for name, result in measured.items():
        scores = result["pair_scores"]
        quality[name] = {
            **result["quality_vs_labels"],
            "delta_vs_fp32": component_correlation_deltas(
                labels, reference_scores, scores, components,
                seed=args.seed, draws=args.draws),
        }
        if name != "uniform_int4_g32":
            quality[name]["delta_vs_uniform_int4_g32"] = component_correlation_deltas(
                labels, baseline_scores, scores, components,
                seed=args.seed, draws=args.draws)
        if name != "uniform_int4_g64":
            quality[name]["delta_vs_uniform_int4_g64"] = component_correlation_deltas(
                labels, g64_scores, scores, components,
                seed=args.seed, draws=args.draws)

    # Keep measurements paired: all models are resident, each round randomizes
    # model order, and CUDA event and graph results remain separate.
    gpu_models = {}
    for name, archive in paths.items():
        model, counts = load_variant(name, archive, source)
        model = model.cuda().eval()
        if counts != expected_counts[name]:
            raise RuntimeError(name + " model inventory changed before timing")
        gpu_models[name] = model

    shape_results = []
    for shape_index, item in enumerate(args.shapes):
        try:
            batch, sequence = (int(part) for part in item.lower().split("x", 1))
        except (TypeError, ValueError) as error:
            raise ValueError("shape must be written as BATCHxSEQUENCE") from error
        if batch < 1 or not 1 <= sequence <= 512:
            raise ValueError("shape dimensions must be positive and sequence <= 512")
        check_no_known_game()
        idle = check_idle_gpu(args.max_gpu_utilization)
        texts = [sentence for row in rows[:max(1, (batch + 1) // 2)]
                 for sentence in (row["sentence1"], row["sentence2"])]
        tokens = tokenize_shape(tokenizer, texts, batch, sequence, "cuda")
        operations = {
            name: (lambda model=model, tokens=tokens: encode_sentences(model, tokens))
            for name, model in gpu_models.items()
        }
        eager_samples = eager_measure(operations, args.graph_repeats, args.seed + shape_index)
        eager = {
            name: {"median_ms": statistics.median(values),
                   "median_bootstrap_95pct_ms": median_interval(values, args.seed + shape_index),
                   "samples_ms": values}
            for name, values in eager_samples.items()
        }
        eager_deltas = {
            name: paired_delta_stats(
                eager_samples["uniform_int4_g32"], eager_samples[name],
                args.seed + shape_index)
            for name in paths if name != "uniform_int4_g32"
        }
        graph_tokens = {key: value.clone() for key, value in tokens.items()}
        graph_captures = {}
        capture_seconds = {}
        for name, model in gpu_models.items():
            torch.cuda.synchronize()
            started = time.perf_counter()
            graph_captures[name] = capture_graph(
                model, graph_tokens, args.min_free_mb * 1024 * 1024)
            torch.cuda.synchronize()
            capture_seconds[name] = (time.perf_counter() - started) * 1000.0
        graph = graph_measure_interleaved(
            graph_captures, args.graph_repeats, args.seed + shape_index)
        graph_deltas = {}
        if graph.get("uniform_int4_g32", {}).get("status") == "captured":
            for name in paths:
                if name == "uniform_int4_g32":
                    continue
                if graph.get(name, {}).get("status") == "captured":
                    graph_deltas[name] = paired_delta_stats(
                        graph["uniform_int4_g32"]["samples_ms"],
                        graph[name]["samples_ms"], args.seed + shape_index)
                else:
                    graph_deltas[name] = {
                        "status": "unavailable",
                        "reason": graph[name].get("reason", graph[name].get("status")),
                    }
        else:
            graph_deltas = {
                name: {"status": "unavailable", "reason": "G32 graph was not captured"}
                for name in paths if name != "uniform_int4_g32"
            }
        shape_results.append({
            "shape": [batch, sequence],
            "gpu_idle_samples_percent": idle,
            "eager_cuda_event": eager,
            "eager_paired_deltas_vs_g32": eager_deltas,
            "cuda_graph_replay": graph,
            "graph_capture_wall_ms_including_warmup": capture_seconds,
            "graph_paired_deltas_vs_g32": graph_deltas,
        })
        print("completed latency shape", item, {
            name: round(value["median_ms"], 5) for name, value in eager.items()
        }, flush=True)
        del graph_captures, graph_tokens, tokens, operations
        gc.collect()
        torch.cuda.synchronize()

    text_batch = [sentence for row in rows[:max(1, args.quality_batch // 2)]
                  for sentence in (row["sentence1"], row["sentence2"])]
    text_wall = interleaved_text_wall(
        gpu_models, tokenizer, text_batch, args.max_length,
        args.text_repeats, args.seed)
    text_deltas = {
        name: paired_delta_stats(
            text_wall["uniform_int4_g32"]["samples_ms"],
            text_wall[name]["samples_ms"], args.seed)
        for name in paths if name != "uniform_int4_g32"
    }
    tensor_storage = {
        name: measured[name]["model_unique_tensor_storage_bytes"] for name in paths
    }
    checkpoint_storage = {
        "uniform_int4_g32": g32_info["total_checkpoint_manifest_bytes"],
        "uniform_int4_g64": g64_info["total_checkpoint_manifest_bytes"],
        "budgeted_g64_mixed": candidate_info["total_checkpoint_manifest_bytes"],
        "fp16": None,
        "fp32": None,
    }

    report = {
        "status": "experimental_full_sts12_heldout_quality_memory_latency",
        "model": MODEL_ID,
        "source_sha256": source_sha256,
        "calibration_report": str(calibration_path),
        "calibration_report_sha256": sha256_file(calibration_path),
        "calibration_dataset": "sentence-transformers/stsb",
        "calibration_revision": STSB_REVISION,
        "calibration_split": "train",
        "calibration_indices": calibration_indices,
        "calibration_seed": calibration.get("seed"),
        "evaluation_dataset": STS12_NAME,
        "evaluation_revision": STS12_REVISION,
        "evaluation_split": "test",
        "dataset_fingerprint": dataset._fingerprint,
        "evaluation_pairs_before_overlap_filter": len(dataset),
        "evaluation_pairs": len(rows),
        "exact_calibration_sentence_overlap_pairs_removed": overlap_removed,
        "sentence_component_count": len(components),
        "bootstrap_unit": "connected components of exact normalized sentence reuse",
        "evaluation_seed": args.seed,
        "bootstrap_draws": args.draws,
        "quality_batch_sentences": args.quality_batch,
        "max_sequence_length": args.max_length,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "gpu_total_bytes": int(total_gpu),
        "free_gpu_bytes_before_quality": int(free_before),
        "gpu_idle_gate_samples_percent": idle_samples,
        "candidate_plan": calibration["chosen"],
        "candidate_checkpoint": candidate_info,
        "g32_checkpoint": g32_info,
        "g64_checkpoint": g64_info,
        "actual_model_tensor_storage_bytes": tensor_storage,
        "actual_checkpoint_manifest_storage_bytes": checkpoint_storage,
        "variants": {
            name: {
                "archive": str(path) if path is not None else str(source),
                "archive_sha256": measured[name]["archive_sha256"],
                "model_unique_tensor_storage_bytes": tensor_storage[name],
                "loader_counts": measured[name]["loader_counts"],
                "load_seconds_including_checkpoint_read": measured[name]["load_seconds_including_checkpoint_read"],
                "peak_torch_allocated_bytes_one_model_resident": measured[name]["peak_torch_allocated_bytes_one_model_resident"],
                "peak_increment_bytes": measured[name]["peak_increment_bytes"],
                "full_test_forward_wall_seconds": measured[name]["full_heldout_forward_wall_seconds"],
                "quality": quality[name],
            }
            for name, path in paths.items()
        },
        "latency": {
            "scope": "encode_sentences; CUDA events and CUDA Graph replay reported separately; randomized interleaved model order",
            "shapes": shape_results,
            "text_to_ready_embedding_wall": {
                "request_sentence_count": len(text_batch),
                "results": text_wall,
                "paired_deltas_vs_g32": text_deltas,
            },
        },
        "limitations": (
            "The planner is calibrated on 128 sampled STS-B train pairs and is tested here on the pinned STS12 test split after exact sentence-overlap removal. "
            "STS12 remains one external task and does not establish generalization across model families. The plan preserves full FP32 query matrices, so this is mixed precision rather than a new packed kernel. "
            "Cold-process Triton compilation is not isolated: graph capture wall time includes capture warmup and any remaining compilation, while eager event samples are warmed. "
            "All reported results are experimental; no breakthrough or production status is asserted."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "evaluation_pairs": len(rows),
        "overlap_removed": overlap_removed,
        "spearman": {name: value["quality"]["spearman"] for name, value in report["variants"].items()},
        "tensor_storage_bytes": tensor_storage,
        "checkpoint_plus_manifest_bytes": checkpoint_storage,
        "graph_median_ms": {
            f"{row['shape'][0]}x{row['shape'][1]}": {
                name: values.get("median_ms") for name, values in row["cuda_graph_replay"].items()
            } for row in shape_results
        },
        "report": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
