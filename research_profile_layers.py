"""Profile real MiniLM layers with captured STS-B activations; experimental."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, load_fp32_reference
from openquant.torch_int8 import PackedInt8Linear
from research_minilm_sensitivity import DEFAULT_LAYERS, sampled_rows
from research_packed_plan import tensor_bytes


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


def profile_layer(layer, inputs, group, repeats, seed):
    if not inputs.is_cuda or type(layer) is not torch.nn.Linear or inputs.shape[-1] != layer.in_features:
        raise ValueError("expected CUDA input matching a standard Linear")
    source = layer.weight.detach().float().cpu().numpy()
    q4 = quantize_int4_groupwise(source, group)
    int4 = PackedInt4Linear(layer, q4.data, q4.scales, q4.shape, group).cuda().eval()
    int8 = PackedInt8Linear(layer).eval()
    fp16 = deepcopy(layer).half().eval()
    x32 = inputs.detach().float().contiguous()
    x16 = x32.half()
    operations = {"fp32": lambda: layer(x32), "fp16": lambda: fp16(x16).float(),
                  "int4": lambda: int4(x32), "int8": lambda: int8(x32)}
    decoded4 = torch.from_numpy(dequantize_int4_groupwise(q4).copy()).cuda()
    decoded8 = int8.packed.float() * int8.scales.float().unsqueeze(1)
    with torch.inference_mode():
        reference = operations["fp32"]()
        quant_refs = {"int4": F.linear(x32, decoded4, layer.bias),
                      "int8": F.linear(x32, decoded8, layer.bias)}
        outputs = {name: fn() for name, fn in operations.items()}
        for name in ("int4", "int8"):
            torch.testing.assert_close(outputs[name], quant_refs[name], rtol=.03, atol=.03)
        for fn in operations.values():
            for _ in range(5):
                fn()
        torch.cuda.synchronize()
        timings = {name: [] for name in operations}
        rng = random.Random(seed)
        for _ in range(repeats):
            names = list(operations)
            rng.shuffle(names)
            for name in names:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                operations[name]()
                end.record()
                end.synchronize()
                timings[name].append(start.elapsed_time(end))
    modules = {"fp32": layer, "fp16": fp16, "int4": int4, "int8": int8}
    results = {}
    for name in operations:
        values = timings[name]
        results[name] = {"median_ms": statistics.median(values),
                         "median_bootstrap_95pct_ms": median_interval(values, seed),
                         "samples_ms": values, "relative_l2_error_vs_fp32": relative_l2(outputs[name], reference),
                         "module_tensor_bytes": tensor_bytes(modules[name])}
        if name in quant_refs:
            results[name]["relative_l2_error_vs_decoded"] = relative_l2(outputs[name], quant_refs[name])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--seed", type=int, default=70)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    args = p.parse_args()
    if args.batch < 1 or args.batch > 128 or args.repeats < 2 or not 4 <= args.max_length <= 512 or args.group_size < 2 or args.group_size % 2:
        p.error("invalid batch, repeats, length or group size")
    if len(set(args.layers)) != len(args.layers):
        p.error("layer names must be unique")
    if not torch.cuda.is_available():
        p.error("CUDA required")
    out = Path(args.output)
    if out.exists():
        p.error("output exists; choose a new file")
    source = Path(args.source)
    ds = load_dataset("sentence-transformers/stsb", split="validation")
    indices, rows = sampled_rows(ds, max(3, (args.batch + 1) // 2), args.seed)
    texts = [s for row in rows for s in (row["sentence1"], row["sentence2"])][:args.batch]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
    tokens = {k: v.cuda() for k, v in tokens.items()}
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
    result = []
    for index, name in enumerate(args.layers):
        start = time.perf_counter()
        values = profile_layer(model.get_submodule(name), captured[name], args.group_size, args.repeats, args.seed + index)
        item = {"layer": name, "input_shape": list(captured[name].shape), "formats": values,
                "profile_wall_seconds_including_setup": time.perf_counter() - start}
        result.append(item)
        print(name, {k: round(v["median_ms"], 5) for k, v in values.items()}, flush=True)
    report = {"status": "experimental_real_layer_eager_microbenchmark", "model": MODEL_ID,
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "dataset": "sentence-transformers/stsb", "split": "validation", "dataset_fingerprint": ds._fingerprint,
              "sample_indices": indices, "seed": args.seed, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "token_shape": list(tokens["input_ids"].shape), "group_size": args.group_size, "repeats": args.repeats,
              "timing": "CUDA events, eager, fixed captured inputs, shuffled format order, conversion outside timing",
              "caveat": "Layer microbenchmarks, not end-to-end model speed. INT4/INT8 include layer wrapper, conversion and bias; FP16 receives preconverted input and returns FP32. Shared GPU, cache and adjacent samples affect intervals; no causal attribution or standalone VRAM measured.",
              "layers": result}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Report:", out)


if __name__ == "__main__":
    main()
