"""Test a shape-selected FP4/INT4 MiniLM configuration end to end.

The candidate uses MXFP4 only for the six 1536x384 FFN expansion matrices;
all other standard Linear layers use OpenQuant groupwise INT4. This remains an
isolated research runner and does not alter checkpoint formats or stable APIs.
"""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences, load_fp32_reference
from openquant.inference_v07 import PackedInt4Linear
from openquant.groupwise import quantize_int4_groupwise
from research_fp4_minilm import (
    NativeFP4Linear,
    bootstrap_median,
    encode_batches,
    file_sha256,
    make_batches,
    pair_scores,
    paired_score_delta,
    score_summary,
)
from research_minilm_sensitivity import sampled_rows


TARGETS = [f"encoder.layer.{i}.intermediate.dense" for i in range(6)]


def assign_submodule(model, name, replacement):
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, leaf, replacement)


def tensor_bytes(tensors):
    return sum(value.numel() * value.element_size() for value in tensors)


def model_array_bytes(model):
    return tensor_bytes(model.state_dict().values())


def compressed_linear_bytes(model):
    total = 0
    counts = {"int4": 0, "mxfp4": 0}
    for module in model.modules():
        if isinstance(module, PackedInt4Linear):
            total += module.packed.numel() * module.packed.element_size()
            total += module.scales.numel() * module.scales.element_size()
            if module.bias is not None:
                total += module.bias.numel() * module.bias.element_size()
            counts["int4"] += 1
        elif isinstance(module, NativeFP4Linear):
            total += module.packed.numel() * module.packed.element_size()
            total += module.scales_e8m0.numel() * module.scales_e8m0.element_size()
            if module.bias is not None:
                total += module.bias.numel() * module.bias.element_size()
            counts["mxfp4"] += 1
    return total, counts


def replace_linears(model, variant, device):
    if variant not in ("int4", "hybrid"):
        raise ValueError("unknown model variant")
    names = [name for name, module in model.named_modules()
             if type(module) is torch.nn.Linear]
    q4_bytes = 0
    fp4_bytes = 0
    fp4_names = []
    for name in names:
        original = model.get_submodule(name)
        if variant == "hybrid" and name in TARGETS:
            replacement = NativeFP4Linear(original, block_k=64)
            fp4_names.append(name)
            fp4_bytes += replacement.packed.numel() + replacement.scales_e8m0.numel()
        else:
            q4 = quantize_int4_groupwise(
                original.weight.detach().float().cpu().numpy(), group_size=32)
            replacement = PackedInt4Linear(
                original, q4.data, q4.scales, q4.shape, 32).to(device).eval()
            q4_bytes += q4.data.nbytes + q4.scales.nbytes
        assign_submodule(model, name, replacement)
    if variant == "hybrid" and set(fp4_names) != set(TARGETS):
        raise RuntimeError("the six requested MiniLM expansion layers were not all found")
    model.eval()
    return {
        "linear_layer_count": len(names),
        "mxfp4_layer_names": fp4_names,
        "int4_payload_and_scale_bytes_excluding_bias": int(q4_bytes),
        "mxfp4_payload_and_scale_bytes_excluding_bias": int(fp4_bytes),
    }


@torch.inference_mode()
def benchmark_eager(model, tokens, repeats, seed):
    for _ in range(3):
        encode_sentences(model, tokens)
    torch.cuda.synchronize()
    values_gpu = []
    values_wall = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall = time.perf_counter()
        start.record()
        encode_sentences(model, tokens)
        end.record()
        torch.cuda.synchronize()
        values_wall.append((time.perf_counter() - wall) * 1000.0)
        values_gpu.append(float(start.elapsed_time(end)))
    return {
        "mode": "eager single fixed token batch; synchronized per sample",
        "gpu_event_samples_ms": values_gpu,
        "gpu_event_median_ms": float(statistics.median(values_gpu)),
        "gpu_event_median_bootstrap_95pct_ms": bootstrap_median(values_gpu, seed + 1),
        "wall_samples_ms": values_wall,
        "wall_median_ms": float(statistics.median(values_wall)),
        "wall_median_bootstrap_95pct_ms": bootstrap_median(values_wall, seed + 2),
    }


@torch.inference_mode()
def benchmark_cuda_graph(model, tokens, repeats, seed, replays_per_sample=30):
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                encode_sentences(model, tokens)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = encode_sentences(model, tokens)
        graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays_per_sample):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(end)) / replays_per_sample)
        result = {
            "status": "passed",
            "mode": "CUDA Graph replay; static token batch; kernel outputs reused",
            "replays_per_sample": replays_per_sample,
            "samples_ms": samples,
            "median_ms": float(statistics.median(samples)),
            "median_bootstrap_95pct_ms": bootstrap_median(samples, seed + 3),
        }
        del static_output, graph
        return result
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:600]}"}


def run_variant(source, variant, tokens, batches, reference_embeddings,
                rows, repeats, seed):
    gc.collect()
    torch.cuda.empty_cache()
    process_allocated_before_variant = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    build_start = time.perf_counter()
    model = load_fp32_reference(source).cuda().eval()
    source_state_bytes = model_array_bytes(model)
    conversion_stats = replace_linears(model, variant, torch.device("cuda"))
    torch.cuda.synchronize()
    build_seconds = time.perf_counter() - build_start
    steady_allocated = int(torch.cuda.memory_allocated())
    peak_allocated = int(torch.cuda.max_memory_allocated())
    array_bytes = model_array_bytes(model)
    compressed_linear, inventory = compressed_linear_bytes(model)
    embeddings = encode_batches(model, batches)
    quality = score_summary(rows, reference_embeddings, embeddings, seed + 10)
    graph_latency = benchmark_cuda_graph(model, tokens, repeats, seed + 20)
    eager_latency = benchmark_eager(model, tokens, repeats, seed + 30)
    result = {
        "variant": variant,
        "conversion_wall_seconds": build_seconds,
        "source_fp32_model_array_bytes": source_state_bytes,
        "quantized_model_array_bytes": array_bytes,
        "quantized_model_array_reduction_pct_vs_fp32": 100.0 * (1.0 - array_bytes / source_state_bytes),
        "compressed_linear_array_bytes_including_bias": compressed_linear,
        "linear_storage_inventory": inventory,
        "process_cuda_allocated_before_variant_bytes": process_allocated_before_variant,
        "process_cuda_allocated_after_conversion_bytes": steady_allocated,
        "variant_cuda_allocated_delta_after_conversion_bytes": max(
            0, steady_allocated - process_allocated_before_variant),
        "process_cuda_peak_allocated_through_conversion_bytes": peak_allocated,
        "variant_cuda_peak_allocated_delta_from_start_bytes": max(
            0, peak_allocated - process_allocated_before_variant),
        "conversion_details": conversion_stats,
        "heldout_stsb_quality_vs_fp32": quality,
        "cuda_graph_latency": graph_latency,
        "eager_latency": eager_latency,
    }
    del model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return result, embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--output", required=True)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=207)
    args = parser.parse_args()
    if args.pairs < 16 or args.batch < 2 or args.repeats < 5:
        parser.error("pairs >= 16, batch >= 2 and repeats >= 5 are required")
    if args.max_length < 4 or args.max_length > 512:
        parser.error("max length must be between 4 and 512")
    source = Path(args.source)
    output = Path(args.output)
    if not source.is_file():
        parser.error("MiniLM checkpoint not found: " + str(source))
    if output.exists():
        parser.error("output already exists; choose a new report path")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 10:
        parser.error("Blackwell-class CUDA GPU is required")
    from research_bnb_interleaved import check_idle_gpu
    gpu_gate = check_idle_gpu(20)

    dataset = load_dataset("sentence-transformers/stsb", split="validation")
    sample_indices, rows = sampled_rows(dataset, args.pairs, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = make_batches(rows, tokenizer, args.batch, args.max_length,
                           "cuda", pad_to_max_length=True)
    tokens = batches[0]

    reference = load_fp32_reference(source).cuda().eval()
    reference_embeddings = encode_batches(reference, batches)
    reference_quality = {
        "spearman": float(spearmanr(
            [float(row["score"]) for row in rows], pair_scores(reference_embeddings)).statistic),
        "array_bytes": model_array_bytes(reference),
    }
    reference_latency = {
        "cuda_graph": benchmark_cuda_graph(reference, tokens, args.repeats, args.seed + 1),
        "eager": benchmark_eager(reference, tokens, args.repeats, args.seed + 2),
    }
    del reference
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    int4_result, int4_embeddings = run_variant(
        source, "int4", tokens, batches, reference_embeddings, rows,
        args.repeats, args.seed + 100)
    hybrid_result, hybrid_embeddings = run_variant(
        source, "hybrid", tokens, batches, reference_embeddings, rows,
        args.repeats, args.seed + 200)
    hybrid_vs_int4 = paired_score_delta(
        rows, hybrid_embeddings, int4_embeddings, args.seed + 300)
    int4_latency = int4_result["cuda_graph_latency"]
    hybrid_latency = hybrid_result["cuda_graph_latency"]
    graph_speedup_pct = None
    if int4_latency.get("status") == "passed" and hybrid_latency.get("status") == "passed":
        graph_speedup_pct = 100.0 * (
            1.0 - hybrid_latency["median_ms"] / int4_latency["median_ms"])

    report = {
        "status": "experimental_full_minilm_int4_vs_selective_mxfp4_hybrid",
        "model": MODEL_ID,
        "source_sha256": file_sha256(source),
        "dataset": "sentence-transformers/stsb validation split",
        "sample_indices": sample_indices,
        "pairs": args.pairs,
        "seed": args.seed,
        "batch": args.batch,
        "max_length": args.max_length,
        "padding": "fixed maximum length for both models",
        "token_shape": list(tokens["input_ids"].shape),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "gpu_idle_gate_samples_percent": gpu_gate,
        "quantization_policy": {
            "control": "All 37 standard Linear layers use OpenQuant groupwise INT4, group size 32.",
            "candidate": "The six encoder.layer.*.intermediate.dense (1536x384) layers use native MXFP4 E2M1 with E8M0 scales, group size 32 and BK=64; all other standard Linear layers use the same OpenQuant INT4 conversion.",
            "embeddings_and_normalization": "Left at original FP32 weights in both quantized variants.",
        },
        "reference_fp32": reference_quality,
        "reference_latency": reference_latency,
        "all_int4": int4_result,
        "six_layer_mxfp4_hybrid": hybrid_result,
        "hybrid_minus_all_int4_stsb": hybrid_vs_int4,
        "cuda_graph_end_to_end_latency_change_pct_hybrid_vs_int4": graph_speedup_pct,
        "limitations": [
            "This is one held-out STS-B sample and one RTX 5060 Ti shape profile.",
            "The candidate is shape-selected from measured single-layer kernels; no general planner or portable hardware model is established.",
            "The result is not production-integrated and does not establish a broad benchmark win.",
            "Absolute per-process CUDA allocation fields include graph-pool allocations left by earlier variants; compare the per-variant allocation deltas, or measure a variant in a fresh process.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "all_int4_graph_ms": int4_result["cuda_graph_latency"].get("median_ms"),
        "hybrid_graph_ms": hybrid_result["cuda_graph_latency"].get("median_ms"),
        "graph_speedup_pct": graph_speedup_pct,
        "int4_spearman": int4_result["heldout_stsb_quality_vs_fp32"]["spearman"],
        "hybrid_spearman": hybrid_result["heldout_stsb_quality_vs_fp32"]["spearman"],
        "hybrid_minus_int4": hybrid_vs_int4,
        "array_bytes_int4": int4_result["quantized_model_array_bytes"],
        "array_bytes_hybrid": hybrid_result["quantized_model_array_bytes"],
        "int4_variant_allocated_delta_bytes": int4_result["variant_cuda_allocated_delta_after_conversion_bytes"],
        "hybrid_variant_allocated_delta_bytes": hybrid_result["variant_cuda_allocated_delta_after_conversion_bytes"],
    }, indent=2), flush=True)
    print("Report:", output.resolve())


if __name__ == "__main__":
    main()
