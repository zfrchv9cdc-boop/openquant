"""Evaluate executable matched-storage MiniLM precision allocations."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID,
    encode_sentences,
    load_fp32_reference,
    load_packed_model,
)
from research_bnb_baseline import (
    component_correlation_deltas,
    pair_scores,
    sentence_components,
    tokenize_batches,
)
from research_fused_bias_end_to_end import (
    capture_graph,
    eager_measure,
    graph_measure_interleaved,
    median_interval,
    paired_delta_stats,
    tokenize_shape,
)
from research_bnb_full_encoder import encode_batches
from research_heldout_biosses import load_heldout, validate_frozen_audit
from research_packed_plan import tensor_bytes


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_variant(name, path, source):
    if name == "fp32":
        return load_fp32_reference(source).eval(), None
    if name == "fp16":
        return load_fp32_reference(source).half().eval(), None
    return load_packed_model(path)


def spearman_and_pearson(labels, scores):
    return {
        "spearman": float(spearmanr(labels, scores).statistic),
        "pearson": float(pearsonr(labels, scores).statistic),
    }


def evaluate_quality_and_memory(name, path, source, batches, rows, device):
    started = time.perf_counter()
    model, counts = load_variant(name, path, source)
    load_seconds = time.perf_counter() - started
    model = model.to(device).eval()
    torch.cuda.synchronize()
    storage_bytes = tensor_bytes(model)
    baseline_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    embeddings = encode_batches(model, batches)
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated()
    if not torch.isfinite(embeddings).all().item():
        raise RuntimeError(name + " generated nonfinite embeddings")
    norms = torch.linalg.vector_norm(embeddings, dim=1)
    norm_tolerance = 2e-3 if name == "fp16" else 1e-4
    if not torch.allclose(norms, torch.ones_like(norms),
                          rtol=norm_tolerance, atol=norm_tolerance):
        raise RuntimeError(name + " returned embeddings outside the normalization tolerance")
    scores = pair_scores(embeddings)
    result = {
        "archive": str(path) if name not in ("fp32", "fp16") else str(source),
        "archive_sha256": sha256_file(path) if name not in ("fp32", "fp16") else None,
        "loader_counts": counts,
        "model_unique_tensor_storage_bytes": storage_bytes,
        "load_seconds_including_checkpoint_read": load_seconds,
        "full_heldout_forward_wall_seconds": forward_seconds,
        "peak_torch_allocated_bytes_one_model_resident": int(peak_allocated),
        "allocated_before_forward_bytes": int(baseline_allocated),
        "peak_increment_bytes": int(max(0, peak_allocated - baseline_allocated)),
        "quality_vs_labels": spearman_and_pearson(
            [float(row["score"]) for row in rows], scores),
        "pair_scores": scores,
        "embeddings": embeddings,
    }
    del model
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def text_request_wall_ms(model, tokenizer, texts, max_length):
    started = time.perf_counter()
    tokens = tokenizer(texts, padding="max_length", truncation=True,
                       max_length=max_length, return_tensors="pt")
    tokens = {key: value.cuda().contiguous() for key, value in tokens.items()}
    with torch.inference_mode():
        output = encode_sentences(model, tokens)
    torch.cuda.synchronize()
    output = output.cpu()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000.0


def interleaved_text_wall(models, tokenizer, texts, max_length, repeats, seed):
    names = list(models)
    samples = {name: [] for name in names}
    rng = random.Random(seed)
    for _ in range(repeats):
        order = list(names)
        rng.shuffle(order)
        for name in order:
            samples[name].append(text_request_wall_ms(
                models[name], tokenizer, texts, max_length))
    return {
        name: {
            "median_ms": statistics.median(values),
            "median_bootstrap_95pct_ms": median_interval(values, seed),
            "samples_ms": values,
            "scope": "tokenize_text + host_to_device + encoder + synchronization + output_to_cpu",
        }
        for name, values in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-report", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--uniform-int4", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--pairwise-checkpoint", required=True)
    parser.add_argument("--independent-checkpoint", required=True)
    parser.add_argument("--unmeasured-checkpoint", required=True)
    parser.add_argument("--biosses-audit", default="reports/research_biosses_sample_audit_20261120.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--graph-repeats", type=int, default=40)
    parser.add_argument("--text-repeats", type=int, default=25)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=445)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for executable mixed-model evaluation")
    if (args.batch_size < 1 or not 4 <= args.max_length <= 512
            or args.graph_repeats < 2 or args.text_repeats < 3
            or args.draws < 1 or args.min_free_mb < 0):
        parser.error("invalid batch, length, repeat, draw, or GPU memory settings")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    source = Path(args.source)
    validation_path = Path(args.validation_report)
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("status") != "heldout_dense_fp32_intervention_not_packed_runtime":
        parser.error("validation report status is not the expected frozen calibration report")
    if sha256_file(source) != validation["checkpoint_sha256"]:
        raise ValueError("source checkpoint differs from the calibration report")

    biosses, eligible, protocol = load_heldout()
    if protocol != validation["evaluation_protocol"]:
        raise ValueError("frozen BIOSSES evaluation protocol changed")
    audit_sha = validate_frozen_audit(args.biosses_audit, protocol)
    if audit_sha != validation["evaluation_audit_sha256"]:
        raise ValueError("BIOSSES audit digest differs from the previous validation")
    indices = validation["evaluation_indices"]
    if any(index not in set(eligible) for index in indices):
        raise ValueError("validation report contains an ineligible BIOSSES index")
    rows = [biosses[index] for index in indices]
    if biosses._fingerprint != validation["evaluation_fingerprint"]:
        raise ValueError("BIOSSES dataset fingerprint changed")

    variants = {
        "fp32": None,
        "fp16": None,
        "uniform_int4": Path(args.uniform_int4),
        "pairwise_planned": Path(args.pairwise_checkpoint),
        "independent_absolute_sum": Path(args.independent_checkpoint),
        "unmeasured_query3": Path(args.unmeasured_checkpoint),
    }
    for name, archive in variants.items():
        if archive is None:
            continue
        manifest = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest.get("source_sha256") != validation["checkpoint_sha256"]:
            raise ValueError(name + " archive has a different source checkpoint")
        if name != "uniform_int4":
            research_path = archive.with_name(archive.stem + ".research.json")
            research = json.loads(research_path.read_text(encoding="utf-8"))
            if research.get("variant") != name:
                raise ValueError(name + " checkpoint does not match its conversion report")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch_size, args.max_length)
    components = sentence_components(rows)
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if torch.cuda.mem_get_info()[0] < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    measured = {}
    for name, archive in variants.items():
        measured[name] = evaluate_quality_and_memory(
            name, archive, source, batches, rows, args.device)
        print("completed quality and memory", name, flush=True)

    fp32_scores = measured["fp32"]["pair_scores"]
    uniform_scores = measured["uniform_int4"]["pair_scores"]
    quality = {}
    for name, result in measured.items():
        scores = result["pair_scores"]
        quality[name] = {
            **result["quality_vs_labels"],
            "delta_vs_fp32": component_correlation_deltas(
                labels, fp32_scores, scores, components,
                seed=args.seed, draws=args.draws),
        }
        if name != "uniform_int4":
            quality[name]["delta_vs_uniform_int4"] = component_correlation_deltas(
                labels, uniform_scores, scores, components,
                seed=args.seed, draws=args.draws)

    graph_tokens = tokenize_shape(
        tokenizer,
        [text for row in rows[:4] for text in (row["sentence1"], row["sentence2"])],
        args.batch_size, args.max_length, "cuda")
    gpu_models = {}
    for name, archive in variants.items():
        model, counts = load_variant(name, archive, source)
        model = model.cuda().eval()
        if name == "uniform_int4" and counts != {"linear": 37, "embedding": 2}:
            raise ValueError("uniform INT4 model inventory changed: " + str(counts))
        if name in ("pairwise_planned", "independent_absolute_sum", "unmeasured_query3") \
                and counts != {"linear": 36, "embedding": 2}:
            raise ValueError(name + " model has an unexpected mixed precision inventory: " + str(counts))
        gpu_models[name] = model

    operations = {
        name: (lambda model=model: encode_sentences(model, graph_tokens))
        for name, model in gpu_models.items()
    }
    eager_samples = eager_measure(operations, args.graph_repeats, args.seed)
    eager = {
        name: {"median_ms": statistics.median(values),
               "median_bootstrap_95pct_ms": median_interval(values, args.seed),
               "samples_ms": values}
        for name, values in eager_samples.items()
    }
    captures = {
        name: capture_graph(model, graph_tokens, args.min_free_mb * 1024 * 1024)
        for name, model in gpu_models.items()
    }
    graph = graph_measure_interleaved(captures, args.graph_repeats, args.seed)
    text_batch = [
        text for row in rows[: args.batch_size // 2]
        for text in (row["sentence1"], row["sentence2"])
    ]
    text_wall = interleaved_text_wall(
        gpu_models, tokenizer, text_batch, args.max_length,
        args.text_repeats, args.seed)
    latency_deltas = {}
    for name in variants:
        if name == "uniform_int4":
            continue
        row = {"text_to_ready_embedding_wall_vs_uniform_int4": paired_delta_stats(
            text_wall["uniform_int4"]["samples_ms"],
            text_wall[name]["samples_ms"], args.seed)}
        row["eager_cuda_event_vs_uniform_int4"] = paired_delta_stats(
            eager["uniform_int4"]["samples_ms"], eager[name]["samples_ms"], args.seed)
        if (graph.get("uniform_int4", {}).get("status") == "captured"
                and graph.get(name, {}).get("status") == "captured"):
            row["cuda_graph_vs_uniform_int4"] = paired_delta_stats(
                graph["uniform_int4"]["samples_ms"], graph[name]["samples_ms"], args.seed)
        latency_deltas[name] = row
    storage = {name: measured[name]["model_unique_tensor_storage_bytes"]
               for name in variants}
    checkpoint_storage = {
        name: (Path(archive).stat().st_size + Path(archive).with_suffix(".json").stat().st_size
               if archive is not None else None)
        for name, archive in variants.items()
    }

    del gpu_models, captures, graph_tokens
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    report = {
        "status": "experimental_executable_mixed_precision_biosses_validation",
        "model": MODEL_ID,
        "source_sha256": sha256_file(source),
        "calibration_report": str(validation_path),
        "calibration_report_sha256": sha256_file(validation_path),
        "calibration_split": validation["calibration_split"],
        "evaluation_dataset": protocol,
        "evaluation_audit_sha256": audit_sha,
        "evaluation_indices": indices,
        "evaluation_pair_count": len(rows),
        "dataset_fingerprint": biosses._fingerprint,
        "seed": args.seed,
        "batch_size_sentences": args.batch_size,
        "sequence_length": args.max_length,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "variants": {
            name: {
                "archive": str(path) if path is not None else None,
                "archive_sha256": sha256_file(path) if path is not None else None,
                "model_unique_tensor_storage_bytes": storage[name],
                "checkpoint_and_manifest_bytes": checkpoint_storage[name],
                "loader_counts": measured[name]["loader_counts"],
                "load_seconds": measured[name]["load_seconds_including_checkpoint_read"],
                "full_heldout_forward_wall_seconds": measured[name]["full_heldout_forward_wall_seconds"],
                "peak_torch_allocated_bytes_one_model_resident": measured[name]["peak_torch_allocated_bytes_one_model_resident"],
                "peak_increment_bytes": measured[name]["peak_increment_bytes"],
                "quality": quality[name],
            }
            for name, path in variants.items()
        },
        "latency_forward_only_cuda_event": {"shape": [args.batch_size, args.max_length], "results": eager},
        "latency_forward_only_cuda_graph": {"shape": [args.batch_size, args.max_length], "results": graph},
        "latency_text_to_ready_embedding_wall": {
            "request_sentence_count": len(text_batch),
            "results": text_wall,
        },
        "paired_latency_deltas_vs_uniform_int4": latency_deltas,
        "limitations": (
            "This is a repeat of the previously explored frozen 100-pair BIOSSES sample, not untouched confirmation. "
            "The pairwise planner interval-labeling bug is fixed in the evaluator; calibration uses STS-B train. "
            "The precision candidates differ in one retained FP32 query matrix. The unmeasured query-3 variant is "
            "an equal-shape control. CUDA Graph timing excludes tokenization and transfers; text-to-ready latency "
            "includes both plus output copy. Per-model peak allocation was measured with one model resident; "
            "timing comparisons use all variants resident and are reported separately."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "quality_spearman": {name: values["quality_vs_labels"]["spearman"]
                             for name, values in measured.items()},
        "tensor_storage_bytes": storage,
        "graph_medians_ms": {name: values.get("median_ms")
                             for name, values in graph.items()},
        "text_wall_medians_ms": {name: values["median_ms"]
                                 for name, values in text_wall.items()},
    }, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
