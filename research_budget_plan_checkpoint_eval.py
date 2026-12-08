"""Evaluate executable mixed-INT4 MiniLM checkpoints on frozen held-out STS13."""
import argparse, gc, hashlib, json, random, statistics, time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences, load_fp32_reference, load_packed_model
from research_bnb_baseline import component_correlation_deltas, pair_scores, sentence_components, tokenize_batches
from research_bnb_full_encoder import encode_batches
from research_bnb_interleaved import check_idle_gpu
from research_evaluate_plan import component_mean_interval
from research_fused_bias_end_to_end import (
    capture_graph, eager_measure, graph_measure_interleaved, median_interval,
    paired_delta_stats, tokenize_shape,
)
from research_heldout_sts13 import load_heldout, validate_frozen_audit
from research_packed_plan import tensor_bytes


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_checkpoint(path, source_hash, mixed=False):
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("checkpoint and adjacent manifest required: " + str(path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != source_hash:
        raise ValueError("checkpoint source hash does not match the FP32 model")
    if not mixed:
        return
    sidecar = path.with_name(path.stem + ".research.json")
    report = json.loads(sidecar.read_text(encoding="utf-8"))
    if (report.get("status") != "experimental_mixed_budget_checkpoint"
            or report.get("source_checkpoint_sha256") != source_hash):
        raise ValueError("mixed-checkpoint report does not match the source model")
    return report


def validate_equal_storage(planned, control):
    """Require equal model tensor storage and report file/header overhead exactly."""
    if planned.get("model_unique_tensor_storage_bytes") != control.get(
            "model_unique_tensor_storage_bytes"):
        raise ValueError("planned and equal-size control differ in model tensor storage")
    return {
        "model_tensor_storage_bytes_equal": True,
        "planned_checkpoint_file_bytes": int(planned["checkpoint_file_bytes"]),
        "control_checkpoint_file_bytes": int(control["checkpoint_file_bytes"]),
        "checkpoint_file_bytes_delta_planned_minus_control": (
            int(planned["checkpoint_file_bytes"]) - int(control["checkpoint_file_bytes"])),
        "planned_manifest_bytes": int(planned["manifest_bytes"]),
        "control_manifest_bytes": int(control["manifest_bytes"]),
        "manifest_bytes_delta_planned_minus_control": (
            int(planned["manifest_bytes"]) - int(control["manifest_bytes"])),
        "checkpoint_and_manifest_bytes_delta_planned_minus_control": (
            int(planned["checkpoint_and_manifest_bytes"])
            - int(control["checkpoint_and_manifest_bytes"])),
    }


def task_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if (labels.ndim != 1 or labels.shape != scores.shape or len(labels) < 3
            or not np.isfinite(labels).all() or not np.isfinite(scores).all()
            or np.ptp(labels) == 0 or np.ptp(scores) == 0):
        raise ValueError("task labels and scores must be finite, matching, nonconstant vectors")
    return {"spearman": float(spearmanr(labels, scores).statistic),
            "pearson": float(pearsonr(labels, scores).statistic)}


def compare_quality(labels, reference, baseline, candidate, components, *, seed, draws):
    arrays = [np.asarray(x, dtype=np.float64)
              for x in (labels, reference, baseline, candidate)]
    if any(x.ndim != 1 or x.shape != arrays[0].shape or not np.isfinite(x).all()
           for x in arrays):
        raise ValueError("quality score vectors must be matching and finite")
    labels, reference, baseline, candidate = arrays
    base_error = np.abs(baseline - reference)
    candidate_error = np.abs(candidate - reference)
    delta = candidate_error - base_error
    ci = component_mean_interval(delta, components, seed=seed + 1, draws=draws)
    task = component_correlation_deltas(
        labels, baseline, candidate, components, seed=seed, draws=draws)
    decision = ("lower_pair_score_error" if ci[1] < 0 else
                "higher_pair_score_error" if ci[0] > 0 else "unresolved")
    return {
        "direction": "candidate_minus_baseline",
        "baseline_pair_score_mae_vs_fp32": float(base_error.mean()),
        "candidate_pair_score_mae_vs_fp32": float(candidate_error.mean()),
        "pair_score_mae_delta": float(delta.mean()),
        "pair_score_mae_delta_component_bootstrap_95pct": ci,
        "pair_error_decision": decision,
        "task_spearman_delta": task["spearman_delta"],
        "task_spearman_delta_component_bootstrap_95pct": task[
            "spearman_delta_component_bootstrap_95pct"],
        "task_pearson_delta": task["pearson_delta"],
        "task_pearson_delta_component_bootstrap_95pct": task[
            "pearson_delta_component_bootstrap_95pct"],
        "pair_count": len(labels), "component_count": len(components),
        "bootstrap_draws": draws,
        "bootstrap_resampling_unit": task["resampling_unit"],
    }


def load_variant(name, path, source):
    if name == "fp32":
        return load_fp32_reference(source).eval(), None
    if name == "fp16":
        return load_fp32_reference(source).half().eval(), None
    return load_packed_model(path)


def measure_quality(name, path, source, batches, labels):
    started = time.perf_counter()
    model, counts = load_variant(name, path, source)
    model = model.cuda().eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    model_bytes = tensor_bytes(model)
    allocated_before, reserved_before = int(torch.cuda.memory_allocated()), int(torch.cuda.memory_reserved())
    free_before, total_bytes = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()

    first = {key: val.cuda().contiguous() for key, val in batches[0].items()}
    started = time.perf_counter()
    with torch.inference_mode():
        first_output = encode_sentences(model, first)
    torch.cuda.synchronize()
    first_ms = (time.perf_counter() - started) * 1000
    del first, first_output

    started = time.perf_counter()
    embeddings = encode_batches(model, batches)
    torch.cuda.synchronize()
    all_forward_seconds = time.perf_counter() - started
    scores = pair_scores(embeddings)
    result = {
        "pair_scores": scores.tolist(),
        "task_quality_vs_labels": task_metrics(labels, scores),
        "archive": str(path) if path is not None else str(source),
        "archive_sha256": sha256_file(path) if path is not None else None,
        "manifest_sha256": sha256_file(Path(path).with_suffix(".json")) if path else None,
        "checkpoint_and_manifest_bytes": (
            Path(path).stat().st_size + Path(path).with_suffix(".json").stat().st_size
            if path else None),
        "loader_counts": counts, "model_unique_tensor_storage_bytes": int(model_bytes),
        "load_and_cuda_transfer_seconds": load_seconds,
        "first_forward_after_load_ms": first_ms,
        "full_heldout_forward_wall_seconds": all_forward_seconds,
        "peak_torch_allocated_bytes_one_model_resident": int(torch.cuda.max_memory_allocated()),
        "peak_torch_reserved_bytes_one_model_resident": int(torch.cuda.max_memory_reserved()),
        "allocated_before_forward_bytes": allocated_before,
        "reserved_before_forward_bytes": reserved_before,
        "free_gpu_bytes_before_forward": int(free_before),
        "total_gpu_bytes": int(total_bytes),
    }
    del embeddings, model
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def full_pass_ms(model, batches):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in batches:
            tokens = {key: value.cuda().contiguous() for key, value in batch.items()}
            encode_sentences(model, tokens)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def interleaved_full_pass(models, batches, pair_count, repeats, seed):
    rng = random.Random(seed)
    samples = {name: [] for name in models}
    for _ in range(repeats):
        order = list(models)
        rng.shuffle(order)
        for name in order:
            samples[name].append(full_pass_ms(models[name], batches))
    return {
        name: {
            "median_ms": float(statistics.median(values)),
            "median_bootstrap_95pct_ms": median_interval(values, seed),
            "samples_ms": values,
            "pairs_per_second": float(pair_count * 1000 / statistics.median(values)),
            "scope": "full held-out forwards with cached CPU tokens; includes H2D and synchronization",
        }
        for name, values in samples.items()
    }


def request_ms(model, tokenizer, texts, max_length):
    start = time.perf_counter()
    tokens = tokenizer(texts, padding="max_length", truncation=True,
                       max_length=max_length, return_tensors="pt")
    tokens = {key: value.cuda().contiguous() for key, value in tokens.items()}
    with torch.inference_mode():
        output = encode_sentences(model, tokens)
    torch.cuda.synchronize()
    output = output.cpu()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def interleaved_requests(models, tokenizer, texts, max_length, repeats, seed):
    rng = random.Random(seed)
    samples = {name: [] for name in models}
    for _ in range(repeats):
        order = list(models)
        rng.shuffle(order)
        for name in order:
            samples[name].append(request_ms(models[name], tokenizer, texts, max_length))
    return {
        name: {
            "median_ms": float(statistics.median(values)),
            "median_bootstrap_95pct_ms": median_interval(values, seed),
            "samples_ms": values,
            "scope": "tokenization + H2D + encoder + synchronization + D2H for one pair",
        }
        for name, values in samples.items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--uniform-int4", default="models/minilm/minilm_int4_g32.safetensors")
    p.add_argument("--planned-checkpoint", required=True)
    p.add_argument("--equal-byte-checkpoint", required=True)
    p.add_argument("--sts13-audit", default="research_results/sts13_overlap_audit_20261208.json")
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--forward-repeats", type=int, default=5)
    p.add_argument("--event-repeats", type=int, default=30)
    p.add_argument("--request-repeats", type=int, default=25)
    p.add_argument("--bootstrap-draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--min-free-mb", type=int, default=2048)
    p.add_argument("--max-gpu-utilization", type=int, default=20)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        p.error("CUDA is required")
    if (a.batch_size < 2 or not 4 <= a.max_length <= 512 or a.forward_repeats < 3
            or a.event_repeats < 2 or a.request_repeats < 3
            or a.bootstrap_draws < 100 or a.min_free_mb < 0
            or not 0 <= a.max_gpu_utilization <= 100):
        p.error("invalid batch, sequence, repeat, bootstrap, or GPU limit")
    out = Path(a.output)
    if out.exists():
        p.error("output exists; select a new report path")
    gpu_util = check_idle_gpu(a.max_gpu_utilization)
    free, total_gpu = torch.cuda.mem_get_info()
    if free < a.min_free_mb * 1024 * 1024:
        p.error("insufficient free GPU memory")

    source = Path(a.source)
    source_hash = sha256_file(source)
    archives = {
        "fp32": None, "fp16": None,
        "uniform_int4": Path(a.uniform_int4),
        "adaptive_planned": Path(a.planned_checkpoint),
        "equal_byte_layer_swap": Path(a.equal_byte_checkpoint),
    }
    validate_checkpoint(archives["uniform_int4"], source_hash)
    planned_report = validate_checkpoint(archives["adaptive_planned"], source_hash, mixed=True)
    control_report = validate_checkpoint(archives["equal_byte_layer_swap"], source_hash, mixed=True)
    if planned_report.get("equal_byte_control") or not control_report.get("equal_byte_control"):
        raise ValueError("planned and equal-byte checkpoint roles do not match conversion reports")
    storage_audit = validate_equal_storage(planned_report, control_report)

    dataset, indices, actual_audit = load_heldout()
    audit_hash = validate_frozen_audit(a.sts13_audit, actual_audit)
    rows = [dataset[i] for i in indices]
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    components = sentence_components(rows)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, a.batch_size, a.max_length)
    measured = {}
    for name, path in archives.items():
        measured[name] = measure_quality(name, path, source, batches, labels)
        print("completed held-out quality and one-model memory:", name, flush=True)
    scores = {name: np.asarray(row["pair_scores"], dtype=np.float64)
              for name, row in measured.items()}

    comparisons = {}
    for candidate in ("fp32", "fp16", "adaptive_planned", "equal_byte_layer_swap"):
        comparisons[candidate + "_vs_uniform_int4"] = compare_quality(
            labels, scores["fp32"], scores["uniform_int4"], scores[candidate],
            components, seed=a.seed + len(comparisons), draws=a.bootstrap_draws)
    comparisons["adaptive_planned_vs_equal_byte_layer_swap"] = compare_quality(
        labels, scores["fp32"], scores["equal_byte_layer_swap"],
        scores["adaptive_planned"], components, seed=a.seed + 100, draws=a.bootstrap_draws)

    models = {}
    for name, path in archives.items():
        model, counts = load_variant(name, path, source)
        model = model.cuda().eval()
        if name == "uniform_int4" and counts != {"linear": 37, "embedding": 2}:
            raise ValueError("uniform INT4 model inventory changed: " + str(counts))
        if name in ("adaptive_planned", "equal_byte_layer_swap") and counts != {"linear": 36, "embedding": 2}:
            raise ValueError(name + " inventory changed: " + str(counts))
        models[name] = model
    torch.cuda.synchronize()
    graph_tokens = tokenize_shape(
        tokenizer, [text for row in rows[:4] for text in (row["sentence1"], row["sentence2"])],
        a.batch_size, a.max_length, "cuda")
    operations = {name: (lambda model=model: encode_sentences(model, graph_tokens))
                  for name, model in models.items()}
    eager_samples = eager_measure(operations, a.event_repeats, a.seed)
    eager = {
        name: {"median_ms": float(statistics.median(values)),
               "median_bootstrap_95pct_ms": median_interval(values, a.seed),
               "samples_ms": values,
               "scope": "CUDA event elapsed for fixed-shape eager encoder call; no tokenization"}
        for name, values in eager_samples.items()
    }
    captures = {name: capture_graph(model, graph_tokens, a.min_free_mb * 1024 * 1024)
                for name, model in models.items()}
    graph = graph_measure_interleaved(captures, a.event_repeats, a.seed)
    request = interleaved_requests(
        models, tokenizer, [rows[0]["sentence1"], rows[0]["sentence2"]],
        a.max_length, a.request_repeats, a.seed)
    full = interleaved_full_pass(
        models, batches, len(rows), a.forward_repeats, a.seed)

    latency_delta = {}
    for name in archives:
        if name == "uniform_int4":
            continue
        entry = {
            "single_pair_wall_vs_uniform_int4": paired_delta_stats(
                request["uniform_int4"]["samples_ms"], request[name]["samples_ms"], a.seed),
            "full_heldout_wall_vs_uniform_int4": paired_delta_stats(
                full["uniform_int4"]["samples_ms"], full[name]["samples_ms"], a.seed),
            "eager_cuda_event_vs_uniform_int4": paired_delta_stats(
                eager["uniform_int4"]["samples_ms"], eager[name]["samples_ms"], a.seed),
        }
        if (graph.get("uniform_int4", {}).get("status") == "captured"
                and graph.get(name, {}).get("status") == "captured"):
            entry["cuda_graph_vs_uniform_int4"] = paired_delta_stats(
                graph["uniform_int4"]["samples_ms"], graph[name]["samples_ms"], a.seed)
        latency_delta[name] = entry

    planned_control = comparisons["adaptive_planned_vs_equal_byte_layer_swap"]
    report = {
        "status": "experimental_executable_mixed_budget_sts13",
        "model": MODEL_ID, "source_sha256": source_hash,
        "planner_report": planned_report.get("plan_path"),
        "planned_checkpoint_report_sha256": sha256_file(
            archives["adaptive_planned"].with_name(""
                + archives["adaptive_planned"].stem + ".research.json")),
        "equal_byte_control_report_sha256": sha256_file(
            archives["equal_byte_layer_swap"].with_name(""
                + archives["equal_byte_layer_swap"].stem + ".research.json")),
        "dataset": actual_audit["dataset"], "revision": actual_audit["revision"],
        "split": "test, exact-overlap filtered",
        "fingerprint": actual_audit["fingerprint"],
        "eligible_index_sha256": actual_audit["eligible_indices_sha256"],
        "overlap_audit_sha256": audit_hash,
        "pair_count": len(rows), "sentence_component_count": len(components),
        "seed": a.seed, "bootstrap_draws": a.bootstrap_draws,
        "batch_size_sentences": a.batch_size, "max_length": a.max_length,
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": int(total_gpu),
        "gpu_utilization_samples_percent": gpu_util, "torch_version": torch.__version__,
        "variants": {
            name: {
                **{key: value for key, value in measured[name].items() if key != "pair_scores"},
                "pair_score_mae_vs_fp32": float(np.mean(np.abs(scores[name] - scores["fp32"]))),
            } for name in archives
        },
        "paired_quality_comparisons": comparisons,
        "heldout_pair_scores": {
            "task_labels": labels.tolist(),
            **{name: score.tolist() for name, score in scores.items()},
        },
        "latency": {
            "fixed_shape": [a.batch_size, a.max_length],
            "eager_cuda_event": eager, "cuda_graph": graph,
            "single_pair_text_to_ready_embedding": request,
            "full_heldout_cached_tokens": full,
            "paired_deltas_vs_uniform_int4": latency_delta,
        },
        "decision_checks": {
            **storage_audit,
            "planned_and_control_tensor_storage_equal": (
                measured["adaptive_planned"]["model_unique_tensor_storage_bytes"]
                == measured["equal_byte_layer_swap"]["model_unique_tensor_storage_bytes"]),
            "planned_pair_error_beats_equal_byte_control": (
                planned_control["pair_error_decision"] == "lower_pair_score_error"),
            "planned_task_spearman_delta_ci_vs_equal_byte_control":
                planned_control["task_spearman_delta_component_bootstrap_95pct"],
            "deployment_status": "research_only",
        },
        "limitations": [
            "The filtered STS13 set was used in earlier dense-intervention plan evaluations; this packed run is not an untouched holdout or independent confirmation.",
            "One MiniLM model, group size, GPU, batch/sequence shape, and held-out task.",
            "The equal-byte control tests matrix identity at the same storage; prior BIOSSES and STS12 runs found weak or negative planner transfer.",
            "Exact overlap filtering cannot remove paraphrase overlap, benchmark contamination, or pretraining exposure.",
            "CUDA event, graph, request wall, and full-task wall timings have distinct scopes.",
            "PyTorch peak allocator values omit CUDA context and non-PyTorch allocations.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "spearman": {name: measured[name]["task_quality_vs_labels"]["spearman"] for name in archives},
        "pair_score_mae_vs_fp32": {name: report["variants"][name]["pair_score_mae_vs_fp32"] for name in archives},
        "planned_vs_equal_byte": {
            "error_delta": planned_control["pair_score_mae_delta"],
            "error_ci": planned_control["pair_score_mae_delta_component_bootstrap_95pct"],
            "spearman_delta": planned_control["task_spearman_delta"],
            "spearman_ci": planned_control["task_spearman_delta_component_bootstrap_95pct"],
        },
        "tensor_bytes": {name: measured[name]["model_unique_tensor_storage_bytes"] for name in archives},
        "cuda_graph_median_ms": {name: graph.get(name, {}).get("median_ms") for name in archives},
        "report": str(out),
    }, indent=2))
    print("Report:", out)
    del models, captures, graph_tokens, operations
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
