"""Measure equal-size INT4/INT8 layer choices on real MiniLM workloads.

This experiment combines existing OpenQuant quantizers and kernels. It does
not claim a new algorithm and does not write a production checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID, encode_sentences, load_fp32_reference, load_packed_model,
)
from openquant.research_mixed_precision import mixed_int4_int8_copy
from research_bnb_baseline import (
    STSB_REVISION, component_correlation_deltas, pair_scores,
    sentence_components, tokenize_batches,
)
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph, eager_measure, graph_measure_interleaved, median_interval,
    paired_delta_stats, tokenize_shape,
)
from research_mixed_checkpoint_eval import interleaved_text_wall
from research_packed_plan import tensor_bytes


SICKR_REVISION = "b93b4e08b707e9c9bc478e543495c3ced0b9d81e"
QUERY0 = "encoder.layer.0.attention.self.query"
QUERY5 = "encoder.layer.5.attention.self.query"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_batches(model, batches):
    outputs = []
    with torch.inference_mode():
        for batch in batches:
            moved = {key: value.cuda().contiguous() for key, value in batch.items()}
            outputs.append(encode_sentences(model, moved).float().cpu())
    result = torch.cat(outputs)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("model produced non-finite sentence embeddings")
    return result


def task_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be matching vectors")
    if not np.isfinite(labels).all() or not np.isfinite(scores).all():
        raise ValueError("labels and scores must be finite")
    return {"pearson": float(pearsonr(labels, scores).statistic),
            "spearman": float(spearmanr(labels, scores).statistic)}


def module_storage(module):
    values = {}
    for name in ("packed", "scales", "bias"):
        value = getattr(module, name, None)
        if value is not None:
            values[name + "_bytes"] = int(value.numel() * value.element_size())
    values["total_bytes"] = sum(values.values())
    return values


def layer_input_for_module(module, inputs):
    """Match a reference Linear's weight dtype without charging the kernel."""
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor):
        return inputs.to(dtype=weight.dtype)
    return inputs


def benchmark_real_layer(modules, inputs, repeats, seed):
    """Compare layer kernels using an actual activation captured from MiniLM."""
    outputs = {}
    first_call_wall = {}
    with torch.inference_mode():
        reference = modules["fp16"](
            layer_input_for_module(modules["fp16"], inputs)).detach()
        for name, module in modules.items():
            started = time.perf_counter()
            activation = layer_input_for_module(module, inputs)
            outputs[name] = module(activation).detach()
            torch.cuda.synchronize()
            first_call_wall[name] = time.perf_counter() - started
    errors = {}
    denominator = torch.linalg.vector_norm(reference.float()).item()
    for name, result in outputs.items():
        difference = result.float() - reference.float()
        errors[name] = {
            "mae_vs_fp16_layer": float(difference.abs().mean().item()),
            "relative_l2_vs_fp16_layer": float(
                torch.linalg.vector_norm(difference).item() / max(denominator, 1e-12)),
        }
    operations = {name: (lambda module=module,
                         activation=layer_input_for_module(module, inputs):
                         module(activation))
                  for name, module in modules.items()}
    samples = eager_measure(operations, repeats, seed)
    report = {
        name: {
            "median_ms": statistics.median(values),
            "median_bootstrap_95pct_ms": median_interval(values, seed),
            "samples_ms": values,
            "first_call_wall_seconds_after_full_model_warmup": first_call_wall[name],
            "output_error_vs_fp16_layer": errors[name],
            "storage": module_storage(modules[name]),
        }
        for name, values in samples.items()
    }
    del outputs, operations
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--uniform-int4", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--graph-repeats", type=int, default=40)
    parser.add_argument("--text-repeats", type=int, default=25)
    parser.add_argument("--kernel-repeats", type=int, default=40)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if (args.batch_size < 1 or not 4 <= args.max_length <= 512
            or min(args.graph_repeats, args.text_repeats, args.kernel_repeats) < 3
            or args.draws < 100 or args.min_free_mb < 0):
        parser.error("invalid batch, length, repeat, draw, or memory setting")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    utilization = check_idle_gpu(20)
    check_no_known_game()
    if torch.cuda.mem_get_info()[0] < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    source = Path(args.source)
    archive = Path(args.uniform_int4)
    source_sha = sha256_file(source)
    manifest = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8-sig"))
    if manifest.get("source_sha256") != source_sha:
        raise ValueError("uniform INT4 manifest does not match the source checkpoint")

    stsb = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION,
                        split="validation")
    sickr = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    datasets = {"stsb_validation": stsb, "sickr_test": sickr}
    rows = {name: list(dataset) for name, dataset in datasets.items()}
    batches = {
        name: tokenize_batches(tokenizer, data, args.batch_size, args.max_length)
        for name, data in rows.items()
    }
    components = {name: sentence_components(data) for name, data in rows.items()}
    labels = {name: [float(row["score"]) for row in data]
              for name, data in rows.items()}

    models = {}
    build_seconds = {}
    started = time.perf_counter()
    models["fp32"] = load_fp32_reference(source).eval()
    build_seconds["fp32"] = time.perf_counter() - started
    started = time.perf_counter()
    models["fp16"] = load_fp32_reference(source).half().eval()
    build_seconds["fp16"] = time.perf_counter() - started
    started = time.perf_counter()
    models["uniform_int4"], inventory = load_packed_model(archive)
    build_seconds["uniform_int4"] = time.perf_counter() - started
    if inventory != {"linear": 37, "embedding": 2}:
        raise ValueError("unexpected uniform INT4 model inventory: " + str(inventory))

    mixed_reports = {}
    for name, path in (("query0_int8", QUERY0), ("query5_int8", QUERY5)):
        started = time.perf_counter()
        models[name], mixed_reports[name] = mixed_int4_int8_copy(
            load_fp32_reference(source), [path], group_size=32, min_elements=4096)
        build_seconds[name] = time.perf_counter() - started
        if mixed_reports[name]["counts"] != {
                "int4_linear": 36, "int8_linear": 1, "int4_embedding": 2}:
            raise ValueError(name + " has unexpected mixed inventory")
    storage = {name: tensor_bytes(model) for name, model in models.items()}
    if storage["query0_int8"] != storage["query5_int8"]:
        raise ValueError("same-shape query candidates must use equal model storage")

    # Exact reference check: rebuilding the current all-INT4 conversion must
    # reproduce the established checkpoint before testing mixed precision.
    rebuilt, _ = mixed_int4_int8_copy(
        load_fp32_reference(source), (), group_size=32, min_elements=4096)
    probe_tokens = tokenizer(
        [stsb[0]["sentence1"], stsb[0]["sentence2"]],
        padding="max_length", truncation=True, max_length=64,
        return_tensors="pt")
    probe_tokens = {key: value.cuda().contiguous() for key, value in probe_tokens.items()}
    models["uniform_int4"].cuda().eval()
    rebuilt.cuda().eval()
    with torch.inference_mode():
        reference_probe = encode_sentences(models["uniform_int4"], probe_tokens)
        rebuilt_probe = encode_sentences(rebuilt, probe_tokens)
    torch.cuda.synchronize()
    torch.testing.assert_close(rebuilt_probe, reference_probe, rtol=0, atol=0)
    del rebuilt, probe_tokens, reference_probe, rebuilt_probe
    models["uniform_int4"].cpu()
    torch.cuda.empty_cache()

    # Quality and peak allocation are measured with one candidate resident.
    task_scores = {name: {} for name in datasets}
    memory = {}
    for name, model in models.items():
        check_no_known_game()
        model.cuda().eval()
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for dataset_name in datasets:
            task_scores[dataset_name][name] = pair_scores(
                run_batches(model, batches[dataset_name])).tolist()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        memory[name] = {
            "model_unique_tensor_storage_bytes": storage[name],
            "allocated_before_forward_bytes": int(allocated_before),
            "peak_torch_allocated_bytes_one_model_resident": int(peak),
            "peak_increment_bytes": int(max(0, peak - allocated_before)),
        }
        model.cpu()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print("completed quality", name, flush=True)

    quality = {}
    for dataset_name in datasets:
        gold = labels[dataset_name]
        baseline = task_scores[dataset_name]["uniform_int4"]
        fp32_scores = task_scores[dataset_name]["fp32"]
        quality[dataset_name] = {}
        for name, prediction in task_scores[dataset_name].items():
            quality[dataset_name][name] = {
                **task_metrics(gold, prediction),
                "delta_vs_uniform_int4": component_correlation_deltas(
                    gold, baseline, prediction, components[dataset_name],
                    seed=args.seed, draws=args.draws),
                "delta_vs_fp32": component_correlation_deltas(
                    gold, fp32_scores, prediction, components[dataset_name],
                    seed=args.seed, draws=args.draws),
            }
        quality[dataset_name]["query0_int8_minus_query5_int8"] = (
            component_correlation_deltas(
                gold, task_scores[dataset_name]["query5_int8"],
                task_scores[dataset_name]["query0_int8"], components[dataset_name],
                seed=args.seed + 1, draws=args.draws))

    # All variants stay resident only for interleaved latency comparisons.
    for model in models.values():
        model.cuda().eval()
    torch.cuda.synchronize()
    all_variants_allocated = int(torch.cuda.memory_allocated())
    texts = [row["sentence1"] for row in rows["stsb_validation"]]
    tokens_for_real_activations = tokenize_shape(tokenizer, texts, 8, 64, "cuda")
    real_activations = {}
    hooks = []
    for path in (QUERY0, QUERY5):
        module = models["fp16"].get_submodule(path)
        def save_input(_module, inputs, *, layer_path=path):
            real_activations[layer_path] = inputs[0].detach().clone().contiguous()
        hooks.append(module.register_forward_pre_hook(save_input))
    with torch.inference_mode():
        encode_sentences(models["fp16"], tokens_for_real_activations)
    torch.cuda.synchronize()
    for hook in hooks:
        hook.remove()
    if set(real_activations) != {QUERY0, QUERY5}:
        raise RuntimeError("MiniLM query activations were not captured")

    layer_microbenchmarks = {}
    for index, path in enumerate((QUERY0, QUERY5)):
        modules = {name: model.get_submodule(path) for name, model in models.items()}
        timings = benchmark_real_layer(
            modules, real_activations[path], args.kernel_repeats, args.seed + index)
        for candidate in ("query0_int8", "query5_int8"):
            timings[candidate]["paired_delta_vs_uniform_int4"] = paired_delta_stats(
                timings["uniform_int4"]["samples_ms"],
                timings[candidate]["samples_ms"], args.seed + index)
        layer_microbenchmarks[path] = {
            "activation_shape": list(real_activations[path].shape),
            "activation_source": "captured from real FP16 MiniLM STS-B validation inference",
            "variants": timings,
        }

    shape_rows = []
    capture_seconds = {}
    for index, (batch, sequence) in enumerate(((1, 16), (4, 32), (8, 64))):
        tokens = tokenize_shape(tokenizer, texts, batch, sequence, "cuda")
        operations = {
            name: (lambda model=model: encode_sentences(model, tokens))
            for name, model in models.items()
        }
        eager = eager_measure(operations, args.graph_repeats, args.seed + index)
        captures, per_model_capture_seconds = {}, {}
        for name, model in models.items():
            started = time.perf_counter()
            captures[name] = capture_graph(
                model, tokens, args.min_free_mb * 1024 * 1024)
            per_model_capture_seconds[name] = time.perf_counter() - started
        graphs = graph_measure_interleaved(
            captures, args.graph_repeats, args.seed + index)
        deltas = {}
        for name in models:
            if name == "uniform_int4":
                continue
            deltas[name] = {
                "eager": paired_delta_stats(
                    eager["uniform_int4"], eager[name], args.seed + index),
            }
            if (graphs["uniform_int4"].get("status") == "captured"
                    and graphs[name].get("status") == "captured"):
                deltas[name]["cuda_graph"] = paired_delta_stats(
                    graphs["uniform_int4"]["samples_ms"],
                    graphs[name]["samples_ms"], args.seed + index)
        shape_rows.append({
            "shape": [batch, sequence],
            "eager": {name: {"median_ms": statistics.median(values),
                             "samples_ms": values}
                      for name, values in eager.items()},
            "cuda_graph": graphs,
            "paired_deltas_vs_uniform_int4": deltas,
            "graph_capture_wall_seconds": per_model_capture_seconds,
        })
        capture_seconds[str([batch, sequence])] = per_model_capture_seconds
        del captures, operations, tokens
        print("completed latency shape", batch, sequence, flush=True)

    text_batch = [text for row in rows["stsb_validation"][:4]
                  for text in (row["sentence1"], row["sentence2"])]
    text_wall = interleaved_text_wall(
        models, tokenizer, text_batch, 64, args.text_repeats, args.seed)
    text_deltas = {
        name: paired_delta_stats(
            text_wall["uniform_int4"]["samples_ms"],
            text_wall[name]["samples_ms"], args.seed)
        for name in models if name != "uniform_int4"
    }

    memory_ok = all(storage[name] <= storage["uniform_int4"] * 1.005
                    for name in ("query0_int8", "query5_int8"))
    latency_ok = True
    for row in shape_rows:
        base = row["cuda_graph"]["uniform_int4"].get("median_ms")
        if base is None:
            latency_ok = False
            continue
        for name in ("query0_int8", "query5_int8"):
            candidate = row["cuda_graph"][name].get("median_ms")
            if candidate is None or candidate / base > 1.05:
                latency_ok = False
    task_gates = {}
    for dataset_name in datasets:
        selection = quality[dataset_name]["query0_int8_minus_query5_int8"]
        q0_vs_uniform = quality[dataset_name]["query0_int8"]["delta_vs_uniform_int4"]
        task_gates[dataset_name] = {
            "query0_beats_equal_bytes_query5": (
                selection["spearman_delta"] >= 0.003
                and selection["spearman_delta_component_bootstrap_95pct"][0] > 0),
            "query0_noninferior_to_uniform_int4": (
                q0_vs_uniform["spearman_delta_component_bootstrap_95pct"][0] >= -0.01),
        }
    quality_ok = (
        any(value["query0_beats_equal_bytes_query5"] for value in task_gates.values())
        and all(value["query0_noninferior_to_uniform_int4"]
                for value in task_gates.values()))
    screen = "pass" if memory_ok and latency_ok and quality_ok else "fail"
    variant_names = list(models)
    for model in models.values():
        model.cpu()
    torch.cuda.synchronize()
    del models, real_activations, tokens_for_real_activations
    report = {
        "status": "experimental_mixed_int4_int8_task_and_hardware_screen",
        "screen_status": screen,
        "screen_criteria": {
            "same_shape_query_candidates_equal_model_storage": True,
            "candidate_storage_at_most_0_5pct_over_uniform_int4": memory_ok,
            "candidate_graph_latency_at_most_5pct_slower_at_all_shapes": latency_ok,
            "query0_spearman_gain_at_least_0_003_and_positive_ci_vs_equal_bytes_query5": any(
                value["query0_beats_equal_bytes_query5"] for value in task_gates.values()),
            "query0_spearman_ci_lower_at_least_minus_0_01_vs_uniform_on_all_tasks": all(
                value["query0_noninferior_to_uniform_int4"] for value in task_gates.values()),
            "per_task": task_gates,
        },
        "model": MODEL_ID,
        "source_sha256": source_sha,
        "uniform_int4_archive_sha256": sha256_file(archive),
        "datasets": {
            "stsb_validation": {"dataset": "sentence-transformers/stsb",
                "revision": STSB_REVISION, "split": "validation",
                "fingerprint": stsb._fingerprint, "pairs": len(stsb)},
            "sickr_test": {"dataset": "mteb/sickr-sts",
                "revision": SICKR_REVISION, "split": "test",
                "fingerprint": sickr._fingerprint, "pairs": len(sickr)},
        },
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "preflight_gpu_utilization_percent": utilization,
        "batch_size_sentences": args.batch_size,
        "quality_max_length": args.max_length,
        "bootstrap_draws": args.draws,
        "seed": args.seed,
        "variants": {
            name: {"model_unique_tensor_storage_bytes": storage[name],
                   "gpu_memory_one_model_resident": memory[name],
                   "build_seconds": build_seconds[name]}
            for name in variant_names
        },
        "mixed_candidate_conversion": mixed_reports,
        "all_int4_reconstruction_matches_existing_checkpoint_bit_exactly": True,
        "quality": quality,
        "real_activation_layer_microbenchmarks": layer_microbenchmarks,
        "all_variants_resident_allocated_bytes_for_latency": all_variants_allocated,
        "end_to_end_shapes": shape_rows,
        "text_to_ready_request": {
            "sentence_count": len(text_batch),
            "results": text_wall,
            "paired_deltas_vs_uniform_int4": text_deltas,
        },
        "limitations": (
            "Exploratory MiniLM evaluation on previously used STS-B and SICK-R tasks. Per-layer INT4/INT8 "
            "allocation is established prior art; this experiment tests OpenQuant's existing INT8 kernel in "
            "a task-aware embedding workload. Mixed candidates are in-memory only, so checkpoint storage, "
            "serialization, and reloadable mixed-format support are not measured. CUDA Graph timing excludes "
            "tokenization and transfers; text-to-ready includes both. Layer microbenchmarks use real model "
            "activations, but do not establish full-model speed. No independent data domain is included."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "screen_status": screen,
        "tensor_storage_bytes": {
            name: value["model_unique_tensor_storage_bytes"]
            for name, value in report["variants"].items()},
        "spearman": {
            dataset_name: {name: value["spearman"]
                           for name, value in values.items()
                           if name != "query0_int8_minus_query5_int8"}
            for dataset_name, values in quality.items()},
        "graph_medians_ms": {
            str(row["shape"]): {
                name: value.get("median_ms")
                for name, value in row["cuda_graph"].items()}
            for row in shape_rows},
    }, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
