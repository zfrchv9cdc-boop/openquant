"""Real MiniLM screen for the opt-in fused INT4 activation/bias path.

This is an experimental, game-aware GPU benchmark. It compares identical packed
weights and real STS-B sentence pairs against ordinary OpenQuant, FP16, and an
FP32 quality reference. It never changes checkpoint contents.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Linear,
    encode_sentences,
    load_fp32_reference,
    load_packed_model,
)
from research_bnb_baseline import (
    STSB_REVISION,
    component_correlation_deltas,
    paired_metrics,
    pair_scores,
    sentence_components,
    tokenize_batches,
)
from research_bnb_full_encoder import encode_batches, sha256_file, validate_openquant_manifest
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph,
    eager_measure,
    graph_measure_interleaved,
    median_interval,
    paired_delta_stats,
    parse_shape,
    tokenize_shape,
)
from research_packed_plan import tensor_bytes


def enable_fused_io(model, *, fuse_output=True, fuse_activation_cast=True):
    """Set one fusion treatment on every packed Linear; require full coverage."""
    paths = [name for name, module in model.named_modules()
             if name and isinstance(module, PackedInt4Linear)]
    if len(paths) != 37 or len(paths) != len(set(paths)):
        raise ValueError(f"expected 37 unique packed Linear layers, found {len(paths)}")
    for name in paths:
        module = model.get_submodule(name)
        module.fuse_output = bool(fuse_output)
        module.fuse_activation_cast = bool(fuse_activation_cast)
    return paths


def configure_unfused_openquant_baseline(model):
    """Restore the pre-fusion execution flags on every packed Linear."""
    return enable_fused_io(
        model, fuse_output=False, fuse_activation_cast=False)


def evaluate_fused_io_screen(results, quality_delta, candidate_name="fused_int4_io"):
    """Apply fixed latency/quality gates; missing evidence fails closed."""
    required = {(1, 16), (4, 32), (8, 64)}
    if len(results) != 3 or {tuple(row.get("shape", ())) for row in results} != required:
        return {"status": "inconclusive", "reason": "required three shape measurements are missing"}
    quality_interval = quality_delta.get("spearman_delta_component_bootstrap_95pct")
    if (not isinstance(quality_interval, list) or len(quality_interval) != 2
            or not all(isinstance(value, (int, float)) and math.isfinite(value)
                       for value in quality_interval)):
        return {"status": "inconclusive", "reason": "quality confidence interval is missing"}
    if quality_interval[0] < -0.01:
        return {"status": "fail", "reason": "quality noninferiority gate failed",
                "quality_interval": quality_interval, "minimum_delta": -0.01}
    ratios = {}
    significant_gain = False
    for row in results:
        graphs = row.get("cuda_graph", {})
        base, candidate = graphs.get("openquant", {}), graphs.get(candidate_name, {})
        delta = row.get("graph_delta_vs_openquant", {}).get(candidate_name, {})
        if any(value.get("status") != "captured"
               or value.get("replay_validation", {}).get("status") != "passed"
               for value in (base, candidate)):
            return {"status": "inconclusive", "reason": "validated CUDA Graph timings are missing"}
        base_ms, candidate_ms = base.get("median_ms"), candidate.get("median_ms")
        interval = delta.get("paired_median_bootstrap_95pct_ms")
        if (not isinstance(base_ms, (int, float)) or not isinstance(candidate_ms, (int, float))
                or not math.isfinite(base_ms) or not math.isfinite(candidate_ms)
                or base_ms <= 0 or candidate_ms <= 0 or not isinstance(interval, list)
                or len(interval) != 2 or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                                  for value in interval)):
            return {"status": "inconclusive", "reason": "invalid graph timing evidence"}
        key = "x".join(str(value) for value in row["shape"])
        ratios[key] = candidate_ms / base_ms
        significant_gain |= ratios[key] <= 0.90 and interval[1] < 0
    passed = max(ratios.values()) <= 1.05 and significant_gain
    return {
        "status": "pass" if passed else "fail",
        "fused_to_openquant_graph_median_ratios": ratios,
        "at_least_one_shape_10pct_faster_with_negative_interval": significant_gain,
        "quality_spearman_delta_component_bootstrap_95pct": quality_interval,
        "quality_minimum_delta": -0.01,
        "meaning": "single-session exploratory screen; not independent validation or production approval",
    }


def summary(samples, seed):
    return {name: {"median_ms": statistics.median(values),
                   "median_bootstrap_95pct_ms": median_interval(values, seed),
                   "samples_ms": values}
            for name, values in samples.items()}


def first_call(model, tokens):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = encode_sentences(model, tokens)
    torch.cuda.synchronize()
    return output, (time.perf_counter() - start) * 1000.0


def peak_inference_memory(model, tokens):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result = encode_sentences(model, tokens)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    return {"baseline_allocated_bytes": int(baseline),
            "peak_allocated_bytes": int(peak),
            "peak_increment_bytes": int(max(0, peak - baseline))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--archive", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--shapes", nargs="+", default=["1x16", "4x32", "8x64"])
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    if (args.pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512
            or args.draws < 1 or args.repeats < 2 or args.min_free_mb < 0):
        parser.error("invalid pairs, batch, length, draws, repeats or memory limit")
    shapes = [parse_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes):
        parser.error("duplicate shapes")
    if set(shapes) != {(1, 16), (4, 32), (8, 64)}:
        parser.error("the frozen screen requires exactly 1x16, 4x32 and 8x64")
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    try:
        utilization = check_idle_gpu(20)
    except (RuntimeError, subprocess.SubprocessError, OSError) as error:
        parser.error(str(error))
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    source, archive = Path(args.source), Path(args.archive)
    source_hash = sha256_file(source)
    manifest = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8-sig"))
    inventory = validate_openquant_manifest(manifest, source_hash)
    dataset = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="validation")
    if args.pairs > len(dataset):
        parser.error("requested pairs exceed the validation split")
    indices = sorted(random.Random(args.seed).sample(range(len(dataset)), args.pairs))
    rows = [dataset[index] for index in indices]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch, args.max_length)

    openquant, counts = load_packed_model(archive)
    if counts != {"linear": 37, "embedding": 2}:
        raise ValueError(f"unexpected packed model inventory: {counts}")
    baseline_paths = configure_unfused_openquant_baseline(openquant)
    treatments = {}
    for name, fuse_output, fuse_activation_cast in (
            ("fused_bias_only", True, False),
            ("fused_cast_only", False, True),
            ("fused_int4_io", True, True)):
        model = deepcopy(openquant)
        enabled_paths = enable_fused_io(
            model, fuse_output=fuse_output,
            fuse_activation_cast=fuse_activation_cast)
        treatments[name] = model
    fp32 = load_fp32_reference(source).eval()
    fp16 = load_fp32_reference(source).half().eval()
    models = {"openquant": openquant.cuda().eval(),
              **{name: model.cuda().eval() for name, model in treatments.items()},
              "fp16": fp16.cuda().eval()}
    quality_models = {"fp32": fp32.cuda().eval(), **models}
    storage = {name: tensor_bytes(model) for name, model in quality_models.items()}
    check_no_known_game()
    embeddings = {name: encode_batches(model, batches)
                  for name, model in quality_models.items()}
    labels = [float(row["score"]) for row in rows]
    quality = {name: paired_metrics(labels, embeddings["fp32"], embeddings[name],
                                    seed=args.seed, draws=args.draws)
               for name in models}
    components = sentence_components(rows)
    quality_deltas = {
        name: component_correlation_deltas(
            labels, pair_scores(embeddings["openquant"]), pair_scores(embeddings[name]),
            components, seed=args.seed, draws=args.draws)
        for name in treatments
    }
    for name in treatments:
        torch.testing.assert_close(embeddings[name], embeddings["openquant"],
                                   rtol=1e-5, atol=1e-6)

    texts = [row["sentence1"] for row in rows]
    results = []
    for number, shape in enumerate(shapes):
        check_no_known_game()
        batch, sequence = shape
        tokens = tokenize_shape(tokenizer, texts, batch, sequence, "cuda")
        first_calls, memory = {}, {}
        for name in models:
            output_value, wall_ms = first_call(models[name], tokens)
            first_calls[name] = {"wall_ms_including_sync_and_possible_compile": wall_ms}
            del output_value
            memory[name] = peak_inference_memory(models[name], tokens)
        operations = {name: (lambda model=model: encode_sentences(model, tokens))
                      for name, model in models.items()}
        eager = summary(eager_measure(operations, args.repeats, args.seed + number), args.seed + number)
        captures = {name: capture_graph(model, tokens, args.min_free_mb * 1024 * 1024)
                    for name, model in models.items()}
        graphs = graph_measure_interleaved(captures, args.repeats, args.seed + number)
        deltas = {name: paired_delta_stats(graphs["openquant"]["samples_ms"],
                                           graphs[name]["samples_ms"], args.seed + number)
                  for name in [*treatments, "fp16"]
                  if graphs["openquant"].get("status") == "captured"
                  and graphs[name].get("status") == "captured"}
        results.append({"shape": list(shape), "first_call": first_calls,
                        "peak_inference_memory": memory, "eager": eager,
                        "eager_delta_vs_openquant": {
                            name: paired_delta_stats(eager["openquant"]["samples_ms"],
                                                     eager[name]["samples_ms"], args.seed + number)
                            for name in [*treatments, "fp16"]},
                        "cuda_graph": graphs, "graph_delta_vs_openquant": deltas})
        del captures
        print("completed shape", batch, sequence, flush=True)
    check_no_known_game()
    report = {
        "status": "experimental_real_minilm_fused_int4_io",
        "model": MODEL_ID,
        "source_sha256": source_hash,
        "archive_sha256": sha256_file(archive),
        "inventory": inventory,
        "fused_linear_paths": enabled_paths,
        "openquant_baseline_execution": {
            "fuse_output": False,
            "fuse_activation_cast": False,
            "explicitly_configured_layer_count": len(baseline_paths),
        },
        "treatments": {"fused_bias_only": {"fuse_output": True, "fuse_activation_cast": False},
                       "fused_cast_only": {"fuse_output": False, "fuse_activation_cast": True},
                       "fused_int4_io": {"fuse_output": True, "fuse_activation_cast": True}},
        "dataset": "sentence-transformers/stsb",
        "split": "validation",
        "dataset_revision": STSB_REVISION,
        "dataset_fingerprint": dataset._fingerprint,
        "sample_indices": indices,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "preflight_utilization_percent": utilization,
        "preflight_free_and_total_bytes": [int(free_bytes), int(total_bytes)],
        "model_tensor_storage_bytes": storage,
        "quality_vs_fp32": quality,
        "fused_minus_openquant_task_delta": quality_deltas,
        "results": results,
        "exploratory_screen": {
            name: evaluate_fused_io_screen(results, quality_deltas[name], name)
            for name in treatments
        },
        "limitations": (
            "Single-session STS-B validation screen; no independent task is included. "
            "Tensor storage excludes allocator overhead. Memory measurements are per-forward "
            "increment while all variants remain resident. CUDA Graph and eager results are "
            "reported separately. No speed or quality improvement is assumed."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"screen": report["exploratory_screen"],
                      "quality_delta": quality_deltas}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
