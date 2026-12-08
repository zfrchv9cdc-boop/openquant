"""Benchmark an opt-in G64 Triton scale-reuse kernel on real MiniLM inputs."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences, load_packed_model
from openquant.research_g64_scale_reuse import install_g64_scale_reuse
from research_bnb_baseline import (
    SICKR_REVISION,
    component_correlation_deltas,
    pair_scores,
    sentence_components,
    tokenize_batches,
)
from research_bnb_full_encoder import encode_batches
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph,
    eager_measure,
    graph_measure_interleaved,
    median_interval,
    paired_delta_stats,
    tokenize_shape,
)
from research_mixed_checkpoint_eval import interleaved_text_wall
from research_packed_plan import tensor_bytes


DEFAULT_SHAPES = ("1x16", "4x32", "8x64")


def correlations(rows, embeddings):
    scores = pair_scores(embeddings)
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    return {
        "spearman": float(spearmanr(labels, scores).statistic),
        "pearson": float(pearsonr(labels, scores).statistic),
        "pair_count": len(rows),
        "pair_scores": scores,
    }


def single_model_quality(name, archive, batches, rows):
    started = time.perf_counter()
    model, counts = load_packed_model(archive)
    if name == "g64_scale_reuse":
        installed = install_g64_scale_reuse(model)
    else:
        installed = []
    model = model.cuda().eval()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    load_seconds = time.perf_counter() - started
    embeddings = encode_batches(model, batches)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    values = correlations(rows, embeddings)
    result = {
        "loader_counts": counts,
        "model_tensor_bytes": tensor_bytes(model),
        "peak_allocated_bytes_one_model_resident": int(peak),
        "peak_increment_bytes": int(max(0, peak - allocated_before)),
        "load_and_cuda_initialization_seconds": load_seconds,
        "scale_reuse_linears": installed,
        "task_metrics": {key: value for key, value in values.items() if key != "pair_scores"},
        "embeddings": embeddings,
        "pair_scores": values["pair_scores"],
    }
    del model
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _validate_shape(text):
    try:
        batch, sequence = (int(part) for part in text.lower().split("x", 1))
    except (TypeError, ValueError) as error:
        raise ValueError("shape must be BATCHxSEQUENCE") from error
    if batch < 1 or not 1 <= sequence <= 512:
        raise ValueError("shape dimensions must be positive and sequence <= 512")
    return batch, sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g32", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--g64", default="reports/research_g64_calibration_baseline.safetensors")
    parser.add_argument("--dataset-name", default="mteb/sickr-sts")
    parser.add_argument("--dataset-revision", default=SICKR_REVISION)
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--graph-repeats", type=int, default=40)
    parser.add_argument("--text-repeats", type=int, default=20)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=6481)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--max-gpu-utilization", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if (args.batch_size < 1 or not 4 <= args.max_length <= 512
            or args.graph_repeats < 2 or args.text_repeats < 3
            or args.bootstrap_draws < 1
            or args.min_free_mb < 0 or not 0 <= args.max_gpu_utilization <= 100):
        parser.error("invalid batch, sequence length, repeats, or GPU gate")
    shapes = [_validate_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes):
        parser.error("shape specifications must be unique")
    output = Path(args.output)
    if output.exists():
        parser.error("output already exists; choose a new report path")

    check_no_known_game()
    idle_samples = check_idle_gpu(args.max_gpu_utilization)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    dataset = load_dataset(args.dataset_name, revision=args.dataset_revision,
                           split=args.dataset_split)
    rows = list(dataset)
    if len(rows) < 3 or not {"sentence1", "sentence2", "score"}.issubset(dataset.column_names):
        raise ValueError("unexpected pinned SICK-R dataset")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch_size, args.max_length)
    g32, g32_counts = load_packed_model(args.g32)
    g64, g64_counts = load_packed_model(args.g64)
    if g32_counts != {"linear": 37, "embedding": 2} or g64_counts != g32_counts:
        raise ValueError("G32/G64 MiniLM packed inventory changed")
    del g32, g64

    quality = {
        "uniform_g32": single_model_quality("g32", args.g32, batches, rows),
        "uniform_g64": single_model_quality("g64", args.g64, batches, rows),
        "uniform_g64_scale_reuse": single_model_quality("g64_scale_reuse", args.g64, batches, rows),
    }
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    components = sentence_components(rows)
    score_vectors = {name: values["pair_scores"] for name, values in quality.items()}
    quality_deltas = {
        "uniform_g64_vs_uniform_g32": component_correlation_deltas(
            labels, score_vectors["uniform_g32"], score_vectors["uniform_g64"],
            components, seed=args.seed, draws=args.bootstrap_draws),
        "scale_reuse_vs_uniform_g64": component_correlation_deltas(
            labels, score_vectors["uniform_g64"], score_vectors["uniform_g64_scale_reuse"],
            components, seed=args.seed, draws=args.bootstrap_draws),
        "scale_reuse_vs_uniform_g32": component_correlation_deltas(
            labels, score_vectors["uniform_g32"], score_vectors["uniform_g64_scale_reuse"],
            components, seed=args.seed, draws=args.bootstrap_draws),
    }
    ref_embeddings = quality["uniform_g64"]["embeddings"]
    fused_embeddings = quality["uniform_g64_scale_reuse"]["embeddings"]
    torch.testing.assert_close(fused_embeddings, ref_embeddings, rtol=1e-5, atol=1e-5)
    embedding_error = (fused_embeddings - ref_embeddings).abs()
    equivalence = {
        "status": "passed",
        "relative_l2": float(torch.linalg.vector_norm(embedding_error)
                              / torch.linalg.vector_norm(ref_embeddings).clamp_min(1e-12)),
        "max_abs_error": float(embedding_error.max().item()),
        "mean_abs_error": float(embedding_error.mean().item()),
    }
    for name in quality:
        quality[name].pop("embeddings")

    models = {}
    for name, archive, scale_reuse in (
        ("uniform_g32", args.g32, False),
        ("uniform_g64", args.g64, False),
        ("uniform_g64_scale_reuse", args.g64, True),
    ):
        model, counts = load_packed_model(archive)
        if counts != {"linear": 37, "embedding": 2}:
            raise ValueError(name + " model inventory changed before timing")
        if scale_reuse:
            installed = install_g64_scale_reuse(model)
            if len(installed) != 37:
                raise ValueError("scale-reuse path did not wrap all 37 G64 linears")
        models[name] = model.cuda().eval()

    latency_shapes = []
    text_examples = [text for row in rows[:8]
                     for text in (row["sentence1"], row["sentence2"])]
    for shape_index, (batch, sequence) in enumerate(shapes):
        check_no_known_game()
        shape_idle = check_idle_gpu(args.max_gpu_utilization)
        tokens = tokenize_shape(tokenizer, text_examples, batch, sequence, "cuda")
        operations = {
            name: (lambda model=model, tokens=tokens: encode_sentences(model, tokens))
            for name, model in models.items()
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
                eager_samples["uniform_g64"], eager_samples[name], args.seed + shape_index)
            for name in models if name != "uniform_g64"
        }
        eager_deltas_vs_g32 = {
            name: paired_delta_stats(
                eager_samples["uniform_g32"], eager_samples[name], args.seed + shape_index)
            for name in models if name != "uniform_g32"
        }
        captures = {}
        capture_wall = {}
        for name, model in models.items():
            torch.cuda.synchronize()
            started = time.perf_counter()
            captures[name] = capture_graph(model, tokens, args.min_free_mb * 1024 * 1024)
            torch.cuda.synchronize()
            capture_wall[name] = (time.perf_counter() - started) * 1000.0
        graph = graph_measure_interleaved(captures, args.graph_repeats, args.seed + shape_index)
        graph_deltas = {}
        graph_deltas_vs_g32 = {}
        if graph.get("uniform_g32", {}).get("status") == "captured":
            for name in models:
                if name == "uniform_g32":
                    continue
                if graph.get(name, {}).get("status") == "captured":
                    graph_deltas_vs_g32[name] = paired_delta_stats(
                        graph["uniform_g32"]["samples_ms"],
                        graph[name]["samples_ms"], args.seed + shape_index)
                else:
                    graph_deltas_vs_g32[name] = {
                        "status": "unavailable",
                        "reason": graph[name].get("reason", graph[name].get("status")),
                    }
        else:
            graph_deltas_vs_g32 = {
                name: {"status": "unavailable", "reason": "G32 graph unavailable"}
                for name in models if name != "uniform_g32"
            }
        if graph.get("uniform_g64", {}).get("status") == "captured":
            for name in models:
                if name == "uniform_g64":
                    continue
                if graph.get(name, {}).get("status") == "captured":
                    graph_deltas[name] = paired_delta_stats(
                        graph["uniform_g64"]["samples_ms"],
                        graph[name]["samples_ms"], args.seed + shape_index)
                else:
                    graph_deltas[name] = {"status": "unavailable",
                                          "reason": graph[name].get("reason", graph[name].get("status"))}
        else:
            graph_deltas = {name: {"status": "unavailable", "reason": "G64 graph unavailable"}
                            for name in models if name != "uniform_g64"}
        latency_shapes.append({
            "shape": [batch, sequence],
            "gpu_idle_gate_samples_percent": shape_idle,
            "eager_cuda_event": eager,
            "eager_paired_deltas_vs_uniform_g64": eager_deltas,
            "eager_paired_deltas_vs_uniform_g32": eager_deltas_vs_g32,
            "cuda_graph_replay": graph,
            "graph_capture_wall_ms_including_warmup": capture_wall,
            "graph_paired_deltas_vs_uniform_g64": graph_deltas,
            "graph_paired_deltas_vs_uniform_g32": graph_deltas_vs_g32,
        })
        print("completed real-model shape", f"{batch}x{sequence}",
              {name: round(value["median_ms"], 5) for name, value in eager.items()}, flush=True)
        del captures, tokens, operations
        gc.collect()
        torch.cuda.synchronize()

    text_wall = interleaved_text_wall(
        models, tokenizer, text_examples[:args.batch_size], args.max_length,
        args.text_repeats, args.seed)
    text_deltas = {
        name: paired_delta_stats(
            text_wall["uniform_g64"]["samples_ms"], text_wall[name]["samples_ms"], args.seed)
        for name in models if name != "uniform_g64"
    }
    tensor_storage = {name: tensor_bytes(model) for name, model in models.items()}
    del models
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "status": "experimental_g64_scale_reuse_real_minilm_benchmark",
        "dataset": args.dataset_name,
        "dataset_revision": args.dataset_revision,
        "dataset_split": args.dataset_split,
        "dataset_fingerprint": dataset._fingerprint,
        "pair_count": len(rows),
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "g32_archive": str(args.g32),
        "g64_archive": str(args.g64),
        "gpu_total_bytes": int(total_bytes),
        "free_gpu_bytes_before_run": int(free_bytes),
        "gpu_idle_gate_samples_percent": idle_samples,
        "seed": args.seed,
        "graph_repeats": args.graph_repeats,
        "text_repeats": args.text_repeats,
        "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_unit": "connected components of exact normalized sentence reuse",
        "quality_and_memory": {
            name: {**values, "pair_scores": values["pair_scores"].tolist()}
            for name, values in quality.items()
        },
        "paired_task_quality_deltas": quality_deltas,
        "g64_numerical_equivalence_on_full_test_split": equivalence,
        "model_tensor_storage_bytes_during_timing": tensor_storage,
        "latency": {
            "shapes": latency_shapes,
            "text_to_ready_embedding_wall": {"results": text_wall,
                                              "paired_deltas_vs_uniform_g64": text_deltas},
        },
        "kernel_hypothesis": (
            "The G64 kernel expressed one scale pointer per decoded weight pair even though a 64-value tile shares one scale. "
            "The experimental path loads one scale per output and K tile, then broadcasts it. Hardware transaction reduction is not assumed; measured latency decides."
        ),
        "limitations": (
            "The experimental specialization is fixed to group_size=64 and 64x64x64 tiles. "
            "The comparison uses one pinned SICK-R workload on MiniLM-L6; no generic speedup or novelty claim follows from it. "
            "Eager events and CUDA Graph replay are separate. Capture wall time includes warmup and any remaining Triton compilation; process-cold compilation is not isolated."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "task_spearman": {name: value["task_metrics"]["spearman"]
                          for name, value in quality.items()},
        "numerical_equivalence": equivalence,
        "tensor_storage_bytes": tensor_storage,
        "graph_medians_ms": {
            f"{row['shape'][0]}x{row['shape'][1]}": {
                name: values.get("median_ms")
                for name, values in row["cuda_graph_replay"].items()
            } for row in latency_shapes
        },
        "report": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
