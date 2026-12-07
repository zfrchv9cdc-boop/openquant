"""Break packed MiniLM layer latency into conversion, kernel, and wrapper stages."""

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

from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Linear,
    int4_linear,
    load_fp32_reference,
)
from openquant.torch_int8 import PackedInt8Linear
from openquant.triton_int8 import int8_linear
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


def make_stages(x, kernel, bias, output_dtype):
    """Return independently callable wrapper stages and the composed path."""
    if not isinstance(x, torch.Tensor) or x.ndim < 2:
        raise ValueError("expected a tensor with batch and feature dimensions")
    flat = x.reshape(-1, x.shape[-1])

    def activation_cast():
        return flat.to(torch.float16).contiguous()

    def kernel_only():
        return kernel(activation_cast())

    def bias_only(raw_output):
        return raw_output if bias is None else raw_output + bias.to(raw_output.dtype)

    def output_cast(value):
        return value.to(output_dtype)

    def full_wrapper():
        return output_cast(bias_only(kernel(activation_cast())))

    return {
        "activation_cast_contiguous": activation_cast,
        "kernel_preconverted_input": lambda x16: kernel(x16),
        "bias_add_precomputed_output": bias_only,
        "output_cast_precomputed_output": output_cast,
        "full_wrapper": full_wrapper,
    }


def measure(operations, repeats, seed):
    """Measure CUDA stream elapsed time without synchronizing each individual sample."""
    if repeats < 2:
        raise ValueError("repeats must be >= 2")
    rng = random.Random(seed)
    events = []
    with torch.inference_mode():
        for name, fn in operations.items():
            for _ in range(5):
                fn()
        torch.cuda.synchronize()
        for _ in range(repeats):
            names = list(operations)
            rng.shuffle(names)
            for name in names:
                # Stages that accept precomputed values are timed below after inputs
                # and outputs are prepared once on the same stream.
                if name == "bias_add_precomputed_output":
                    continue
                if name == "output_cast_precomputed_output":
                    continue
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                operations[name]()
                end.record()
                events.append((name, start, end))
        torch.cuda.synchronize()
    measured = {name: [] for name in operations}
    for name, start, end in events:
        measured[name].append(float(start.elapsed_time(end)))
    return measured


def measure_single(fn, repeats, seed):
    return measure({"value": fn}, repeats, seed)["value"]


def profile_layer(layer, inputs, group_size, repeats, seed):
    if not inputs.is_cuda or type(layer) is not torch.nn.Linear or inputs.shape[-1] != layer.in_features:
        raise ValueError("expected CUDA input matching a standard Linear")

    source = layer.weight.detach().float().cpu().numpy()
    q4 = quantize_int4_groupwise(source, group_size)
    int4_module = PackedInt4Linear(layer, q4.data, q4.scales, q4.shape, group_size).cuda().eval()
    int8_module = PackedInt8Linear(layer).eval()
    fp16_weight = layer.weight.detach().half().contiguous()
    fp16_bias = None if layer.bias is None else layer.bias.detach().half().contiguous()
    x32 = inputs.detach().float().contiguous()
    flat32 = x32.reshape(-1, layer.in_features)
    x16 = flat32.to(torch.float16).contiguous()
    m = x16.shape[0]
    algorithm = "gemv" if m <= 4 and layer.in_features <= 8192 else "packed"

    def int4_kernel(x):
        return int4_linear(x, int4_module.packed, int4_module.scales,
                           int4_module.out_features, int4_module.group_size,
                           algorithm=algorithm)

    def int4_fused_kernel(x):
        fused_bias = (int4_module.bias.to(torch.float32).contiguous()
                      if int4_module.bias is not None else None)
        return int4_linear(x, int4_module.packed, int4_module.scales,
                           int4_module.out_features, int4_module.group_size,
                           algorithm=algorithm, bias=fused_bias,
                           output_dtype=torch.float32)

    def int4_fused_io_kernel(x):
        fused_bias = (int4_module.bias.to(torch.float32).contiguous()
                      if int4_module.bias is not None else None)
        return int4_linear(x, int4_module.packed, int4_module.scales,
                           int4_module.out_features, int4_module.group_size,
                           algorithm=algorithm, bias=fused_bias,
                           output_dtype=torch.float32)

    def int8_kernel(x):
        return int8_linear(x, int8_module.packed, int8_module.scales)

    stages4 = make_stages(x32, int4_kernel, int4_module.bias, x32.dtype)
    stages8 = make_stages(x32, int8_kernel, int8_module.bias, x32.dtype)

    def fp16_full():
        return F.linear(flat32.to(torch.float16).contiguous(), fp16_weight, fp16_bias).to(x32.dtype)

    def fp16_preconverted():
        return F.linear(x16, fp16_weight, fp16_bias).to(x32.dtype)

    def int4_fused_full():
        return int4_fused_kernel(flat32.to(torch.float16).contiguous())

    def int4_fused_preconverted():
        return int4_fused_kernel(x16)

    def int4_fused_io_full():
        return int4_fused_io_kernel(flat32.contiguous())

    def fp32_full():
        return layer(flat32)

    # Prepare outputs once to isolate the two post-kernel wrapper operations.
    with torch.inference_mode():
        raw4 = int4_kernel(x16)
        raw8 = int8_kernel(x16)
        wrappers = {"fp32_full_wrapper": fp32_full,
                    "fp16_full_wrapper": fp16_full,
                    "fp16_linear_preconverted": fp16_preconverted,
                    "int4_fused_output_full_wrapper": int4_fused_full,
                    "int4_fused_output_preconverted": int4_fused_preconverted,
                    "int4_fused_io_full_wrapper": int4_fused_io_full,
                    "int4_full_wrapper": stages4["full_wrapper"],
                    "int8_full_wrapper": stages8["full_wrapper"]}
        expected = {name: fn() for name, fn in wrappers.items()}
        module4 = int4_module(x32)
        module8 = int8_module(x32)
        decoded4 = torch.from_numpy(dequantize_int4_groupwise(q4).copy()).cuda()
        decoded8 = int8_module.packed.float() * int8_module.scales.float().unsqueeze(1)
        ref4 = F.linear(flat32, decoded4, layer.bias)
        ref8 = F.linear(flat32, decoded8, layer.bias)
        torch.testing.assert_close(expected["int4_full_wrapper"], ref4, rtol=.03, atol=.03)
        torch.testing.assert_close(expected["int8_full_wrapper"], ref8, rtol=.03, atol=.03)
        torch.testing.assert_close(expected["int4_full_wrapper"], module4.reshape(-1, layer.out_features), rtol=0, atol=0)
        torch.testing.assert_close(expected["int4_fused_output_full_wrapper"],
                                   expected["int4_full_wrapper"], rtol=0, atol=1e-6)
        torch.testing.assert_close(expected["int4_fused_io_full_wrapper"],
                                   expected["int4_full_wrapper"], rtol=0, atol=1e-6)
        torch.testing.assert_close(expected["int8_full_wrapper"], module8.reshape(-1, layer.out_features), rtol=0, atol=0)

    results = {}
    operations = {
        "fp32_full_wrapper": fp32_full,
        "fp16_full_wrapper": fp16_full,
        "fp16_linear_preconverted": fp16_preconverted,
        "fp16_activation_cast": lambda: flat32.to(torch.float16).contiguous(),
        "int4_activation_cast": stages4["activation_cast_contiguous"],
        "int4_kernel_preconverted": lambda: stages4["kernel_preconverted_input"](x16),
        "int4_bias_add_precomputed": lambda: stages4["bias_add_precomputed_output"](raw4),
        "int4_output_cast_precomputed": lambda: stages4["output_cast_precomputed_output"](raw4),
        "int4_full_wrapper": stages4["full_wrapper"],
        "int4_fused_output_full_wrapper": int4_fused_full,
        "int4_fused_output_preconverted": int4_fused_preconverted,
        "int4_fused_io_full_wrapper": int4_fused_io_full,
        "int8_activation_cast": stages8["activation_cast_contiguous"],
        "int8_kernel_preconverted": lambda: stages8["kernel_preconverted_input"](x16),
        "int8_bias_add_precomputed": lambda: stages8["bias_add_precomputed_output"](raw8),
        "int8_output_cast_precomputed": lambda: stages8["output_cast_precomputed_output"](raw8),
        "int8_full_wrapper": stages8["full_wrapper"],
    }
    measured = measure(operations, repeats, seed)
    for name, values in measured.items():
        results[name] = {
            "median_ms": statistics.median(values),
            "median_bootstrap_95pct_ms": median_interval(values, seed),
            "samples_ms": values,
        }
    results["quality_vs_fp32"] = {
        name: relative_l2(output, expected["fp32_full_wrapper"])
        for name, output in expected.items()
    }
    results["relative_l2_vs_decoded"] = {
        "int4": relative_l2(expected["int4_full_wrapper"], ref4),
        "int8": relative_l2(expected["int8_full_wrapper"], ref8),
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    args = parser.parse_args()
    if args.batch < 1 or args.batch > 128 or args.repeats < 2 or not 4 <= args.max_length <= 512:
        parser.error("invalid batch, repeats or maximum length")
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

    layer_results = []
    for index, name in enumerate(args.layers):
        start = time.perf_counter()
        values = profile_layer(model.get_submodule(name), captured[name], args.group_size,
                              args.repeats, args.seed + index)
        layer_results.append({"layer": name, "input_shape": list(captured[name].shape), "results": values,
                              "profile_wall_seconds_including_setup": time.perf_counter() - start})
        print(name, {key: round(value["median_ms"], 6) for key, value in values.items()
                     if isinstance(value, dict) and "median_ms" in value}, flush=True)

    report = {
        "status": "experimental_real_layer_kernel_wrapper_breakdown",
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
        "timing": "CUDA events on current stream; randomized operation order; one synchronization after all samples; eager; fixed captured inputs",
        "caveat": "Component timings are isolated, not additive because launches and allocator state differ. Kernel timings include output allocation but exclude activation cast and bias. Full wrappers match the packed module forward contract. Small sampled layer microbenchmarks do not establish end-to-end encoder speed.",
        "layers": layer_results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("Report:", output)


if __name__ == "__main__":
    main()
