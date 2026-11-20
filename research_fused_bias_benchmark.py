"""Compare existing INT4 plus bias against the experimental fused-bias kernel."""

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, int4_linear, load_fp32_reference
from openquant.research_fused_bias import int4_linear_fused_bias
from research_minilm_sensitivity import DEFAULT_LAYERS, sampled_rows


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


def event_measure(operations, repeats, seed):
    for fn in operations.values():
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    rng = random.Random(seed)
    events = []
    with torch.inference_mode():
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


def graph_measure(operation, repeats):
    """Capture and time one complete function; return failure text if unsupported."""
    try:
        for _ in range(3):
            operation()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_output = operation()
        graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            samples.append((start, end))
        torch.cuda.synchronize()
        durations = [float(a.elapsed_time(b)) for a, b in samples]
        return {"median_ms": statistics.median(durations),
                "median_bootstrap_95pct_ms": median_interval(durations, 101),
                "samples_ms": durations,
                "captured_output_shape": list(captured_output.shape)}
    except Exception as error:  # graph capture is an optional diagnostic
        torch.cuda.synchronize()
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}


def profile_layer(layer, inputs, group_size, repeats, seed, graph):
    if not inputs.is_cuda or type(layer) is not torch.nn.Linear or inputs.shape[-1] != layer.in_features:
        raise ValueError("expected CUDA input matching a standard Linear")
    q = quantize_int4_groupwise(layer.weight.detach().float().cpu().numpy(), group_size)
    packed = torch.from_numpy(q.data.copy()).to(inputs.device).reshape(-1)
    scales = torch.from_numpy(q.scales.copy()).to(inputs.device)
    bias = None if layer.bias is None else layer.bias.detach().float().contiguous()
    x32 = inputs.detach().float().contiguous().reshape(-1, layer.in_features)
    x16 = x32.to(torch.float16).contiguous()
    m = x16.shape[0]
    algorithm = "gemv" if m <= 4 and layer.in_features <= 8192 else "packed"

    def existing():
        value = int4_linear(x16, packed, scales, layer.out_features, group_size, algorithm=algorithm)
        return value if bias is None else value + bias.to(value.dtype)

    def fused():
        return int4_linear_fused_bias(
            x16, packed, scales, layer.out_features, group_size, bias,
        )

    half_weight = layer.weight.detach().half().contiguous()
    half_bias = None if bias is None else bias.half()

    def fp16_reference():
        return F.linear(x16, half_weight, half_bias).float()

    with torch.inference_mode():
        expected = existing()
        actual = fused()
        fp32_ref = layer(x32)
        fp16_ref = fp16_reference()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    times = event_measure({"existing_int4_plus_bias": existing, "fused_bias_int4": fused,
                           "fp16_reference": fp16_reference}, repeats, seed)
    result = {
        name: {"median_ms": statistics.median(samples),
               "median_bootstrap_95pct_ms": median_interval(samples, seed),
               "samples_ms": samples}
        for name, samples in times.items()
    }
    result["quality_relative_l2_vs_fp32"] = {
        "existing_int4_plus_bias": relative_l2(expected, fp32_ref),
        "fused_bias_int4": relative_l2(actual, fp32_ref),
        "fp16_reference": relative_l2(fp16_ref, fp32_ref),
    }
    result["fused_vs_existing_max_abs_error"] = float((actual - expected).abs().max().item())
    if graph:
        result["cuda_graph"] = {
            "existing_int4_plus_bias": graph_measure(existing, repeats),
            "fused_bias_int4": graph_measure(fused, repeats),
            "fp16_reference": graph_measure(fp16_reference, repeats),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or args.batch > 128 or args.repeats < 2 or not 4 <= args.max_length <= 512:
        parser.error("invalid batch, repeats, or maximum length")
    if args.group_size < 2 or args.group_size % 2:
        parser.error("group size must be an even integer >= 2")
    if len(set(args.layers)) != len(args.layers):
        parser.error("layer names must be unique")
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new file")
    source = Path(args.source)
    dataset = load_dataset("sentence-transformers/stsb", split="validation")
    indices, rows = sampled_rows(dataset, max(3, (args.batch + 1) // 2), args.seed)
    texts = [sentence for row in rows for sentence in (row["sentence1"], row["sentence2"])][:args.batch]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
    tokens = {key: value.cuda() for key, value in tokens.items()}
    model = load_fp32_reference(source).cuda().eval()
    captured = {}
    hooks = []
    for name in args.layers:
        module = model.get_submodule(name)
        if type(module) is not torch.nn.Linear:
            raise ValueError("not a standard Linear: " + name)

        def capture(_module, inputs, name=name):
            captured[name] = inputs[0].detach().contiguous()

        hooks.append(module.register_forward_pre_hook(capture))
    try:
        with torch.inference_mode():
            model(**tokens)
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()

    layers = []
    for index, name in enumerate(args.layers):
        started = time.perf_counter()
        result = profile_layer(model.get_submodule(name), captured[name], args.group_size,
                              args.repeats, args.seed + index, args.cuda_graph)
        layers.append({"layer": name, "input_shape": list(captured[name].shape),
                       "results": result, "profile_wall_seconds_including_setup": time.perf_counter() - started})
        print(name, {key: round(value["median_ms"], 6) for key, value in result.items()
                     if isinstance(value, dict) and "median_ms" in value}, flush=True)

    report = {
        "status": "experimental_real_layer_int4_fused_bias_comparison",
        "model": MODEL_ID,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dataset": "sentence-transformers/stsb",
        "split": "validation",
        "dataset_fingerprint": dataset._fingerprint,
        "sample_indices": indices,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "token_shape": list(tokens["input_ids"].shape),
        "group_size": args.group_size,
        "repeats": args.repeats,
        "timing": "CUDA events on current stream, randomized op order, one synchronization after samples; kernel+wrapper timing excludes input conversion; FP16 is preconverted and returns FP32",
        "caveat": "Experimental microbenchmarks on captured layers do not establish end-to-end encoder speed. Fused bias correctness is compared against existing INT4 plus FP32 bias and FP16 reference. CUDA Graph results are optional and reported only if capture succeeds.",
        "layers": layers,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("Report:", output)


if __name__ == "__main__":
    main()
