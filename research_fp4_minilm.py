"""Benchmark experimental block-scaled FP4 on real MiniLM layers and STS-B.

This research runner compares the native Triton MXFP4 dot against OpenQuant
INT4 and FP16 with actual captured MiniLM activations. It also checks a
single-layer replacement on held-out STS-B sentence pairs. It never changes
the stable loader or checkpoint format.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton.testing
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Linear,
    encode_sentences,
    load_fp32_reference,
)
from openquant.groupwise import quantize_int4_groupwise
from openquant.triton_int4 import int4_linear
from research_minilm_sensitivity import sampled_rows
from research_native_fp4_probe import (
    dequantize_mxfp4_groupwise,
    mxfp4_linear,
    quantize_mxfp4_groupwise,
)


DEFAULT_LAYERS = [
    "encoder.layer.0.intermediate.dense",
    "encoder.layer.5.output.dense",
]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_median(values, seed, draws=5000):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 3 or not np.isfinite(values).all():
        raise ValueError("need at least three finite benchmark samples")
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, values.size, (draws, values.size))]
    return [float(x) for x in np.quantile(np.median(samples, axis=1), [0.025, 0.975])]


def bootstrap_spearman_delta(labels, candidate, control, seed, draws=4000):
    labels = np.asarray(labels, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    if labels.shape != candidate.shape or labels.shape != control.shape or labels.size < 8:
        raise ValueError("Spearman bootstrap inputs must match and contain at least 8 pairs")
    rng = np.random.default_rng(seed)
    deltas = []
    for indices in rng.integers(0, labels.size, (draws, labels.size)):
        a = spearmanr(labels[indices], candidate[indices]).statistic
        b = spearmanr(labels[indices], control[indices]).statistic
        if np.isfinite(a) and np.isfinite(b):
            deltas.append(float(a - b))
    if len(deltas) < draws * 0.9:
        raise ValueError("too many degenerate bootstrap samples")
    return [float(x) for x in np.quantile(deltas, [0.025, 0.975])]


def pair_scores(embeddings):
    embeddings = embeddings.float()
    return (embeddings[0::2] * embeddings[1::2]).sum(dim=1).cpu().numpy()


def score_summary(rows, reference_embeddings, candidate_embeddings, seed):
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    reference_scores = pair_scores(reference_embeddings)
    candidate_scores = pair_scores(candidate_embeddings)
    reference_spearman = float(spearmanr(labels, reference_scores).statistic)
    candidate_spearman = float(spearmanr(labels, candidate_scores).statistic)
    return {
        "pair_score_mae_vs_fp32": float(np.mean(np.abs(candidate_scores - reference_scores))),
        "spearman": candidate_spearman,
        "spearman_delta_vs_fp32": candidate_spearman - reference_spearman,
        "spearman_delta_bootstrap_95pct": bootstrap_spearman_delta(
            labels, candidate_scores, reference_scores, seed),
    }


def paired_score_delta(rows, candidate_embeddings, control_embeddings, seed):
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    candidate_scores = pair_scores(candidate_embeddings)
    control_scores = pair_scores(control_embeddings)
    candidate_rho = float(spearmanr(labels, candidate_scores).statistic)
    control_rho = float(spearmanr(labels, control_scores).statistic)
    return {
        "candidate_minus_control_spearman": candidate_rho - control_rho,
        "paired_bootstrap_95pct": bootstrap_spearman_delta(
            labels, candidate_scores, control_scores, seed),
        "candidate_minus_control_pair_score_mae": float(np.mean(
            np.abs(candidate_scores - control_scores))),
    }


def make_batches(rows, tokenizer, batch_size, max_length, device, pad_to_max_length):
    texts = [text for row in rows for text in (row["sentence1"], row["sentence2"])]
    batches = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(
            texts[start:start + batch_size],
            padding="max_length" if pad_to_max_length else True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        batches.append({key: value.to(device) for key, value in tokens.items()})
    return batches


@torch.inference_mode()
def encode_batches(model, batches):
    return torch.cat([encode_sentences(model, tokens).float().cpu() for tokens in batches])


def capture_layer_inputs(model, tokens, names):
    captured = {}
    hooks = []
    for name in names:
        module = model.get_submodule(name)
        if type(module) is not nn.Linear:
            raise TypeError("expected a standard torch.nn.Linear at " + name)
        hooks.append(module.register_forward_pre_hook(
            lambda _module, inputs, layer_name=name:
                captured.__setitem__(layer_name, inputs[0].detach().contiguous())))
    try:
        with torch.inference_mode():
            model(**tokens)
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    if set(captured) != set(names):
        raise RuntimeError("did not capture every requested MiniLM layer input")
    return captured


class NativeFP4Linear(nn.Module):
    def __init__(self, original, block_k=256):
        super().__init__()
        weights = quantize_mxfp4_groupwise(original.weight.detach().float().cpu().numpy())
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.block_k = block_k
        self.register_buffer("packed", torch.from_numpy(weights.data).to(original.weight.device))
        self.register_buffer("scales_e8m0", torch.from_numpy(weights.scales_e8m0).to(original.weight.device))
        bias = None if original.bias is None else original.bias.detach().float().contiguous()
        self.register_buffer("bias", bias)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("MiniLM activation width does not match FP4 matrix")
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        output = mxfp4_linear(
            flat, (self.packed, self.scales_e8m0), bias=self.bias,
            block_k=self.block_k,
        )
        return output.reshape(*shape, self.out_features).to(x.dtype)


@contextmanager
def replace_submodule(model, name, replacement):
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    original = getattr(parent, leaf)
    setattr(parent, leaf, replacement)
    try:
        yield original
    finally:
        setattr(parent, leaf, original)


def benchmark_cudagraph(fn, repeats, seed, rep_ms=30):
    fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        value = triton.testing.do_bench_cudagraph(fn, rep=rep_ms, return_mode="median")
        values.append(float(value))
    return {
        "samples_ms": values,
        "median_ms": float(statistics.median(values)),
        "median_bootstrap_95pct_ms": bootstrap_median(values, seed + 1),
    }


def benchmark_encoder_eager(model, tokens, repeats, seed):
    with torch.inference_mode():
        for _ in range(3):
            encode_sentences(model, tokens)
    torch.cuda.synchronize()
    rng = random.Random(seed)
    wall_ms = []
    gpu_ms = []
    order = list(range(repeats))
    rng.shuffle(order)
    for _ in order:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_wall = time.perf_counter()
        start_event.record()
        with torch.inference_mode():
            encode_sentences(model, tokens)
        end_event.record()
        torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - start_wall) * 1000.0)
        gpu_ms.append(float(start_event.elapsed_time(end_event)))
    return {
        "mode": "eager fixed token batch; CUDA event GPU time plus synchronized wall time",
        "wall_samples_ms": wall_ms,
        "wall_median_ms": float(statistics.median(wall_ms)),
        "gpu_event_samples_ms": gpu_ms,
        "gpu_event_median_ms": float(statistics.median(gpu_ms)),
    }


@torch.inference_mode()
def profile_layer(model, name, captured_input, repeats, seed):
    layer = model.get_submodule(name)
    weights_np = layer.weight.detach().float().cpu().numpy()
    qfp4 = quantize_mxfp4_groupwise(weights_np)
    qint4 = quantize_int4_groupwise(weights_np, 32)
    device = layer.weight.device
    fp4_data = torch.from_numpy(qfp4.data).to(device)
    fp4_scales = torch.from_numpy(qfp4.scales_e8m0).to(device)
    int4_data = torch.from_numpy(qint4.data).to(device)
    int4_scales = torch.from_numpy(qint4.scales).to(device)
    x32 = captured_input.reshape(-1, layer.in_features).contiguous()
    x16 = x32.to(torch.float16).contiguous()
    bias32 = None if layer.bias is None else layer.bias.detach().float().contiguous()
    weight16 = layer.weight.detach().half().contiguous()
    bias16 = None if layer.bias is None else layer.bias.detach().half().contiguous()

    # Record compile plus first-call overhead separately from replay latency.
    compile_start = time.perf_counter()
    fp4_output = mxfp4_linear(x16, (fp4_data, fp4_scales), bias=bias32)
    torch.cuda.synchronize()
    first_call_seconds = time.perf_counter() - compile_start
    compile_start = time.perf_counter()
    fp4_output_bk128 = mxfp4_linear(
        x16, (fp4_data, fp4_scales), bias=bias32, block_k=128)
    torch.cuda.synchronize()
    first_bk128_call_seconds = time.perf_counter() - compile_start
    first_bk64_call_seconds = None
    bk64_failure = None
    try:
        compile_start = time.perf_counter()
        fp4_output_bk64 = mxfp4_linear(
            x16, (fp4_data, fp4_scales), bias=bias32, block_k=64)
        torch.cuda.synchronize()
        first_bk64_call_seconds = time.perf_counter() - compile_start
    except Exception as exc:
        fp4_output_bk64 = None
        bk64_failure = f"{type(exc).__name__}: {str(exc)[:500]}"
    int4_output = int4_linear(
        x16, int4_data, int4_scales, layer.out_features, 32,
        algorithm="packed", bias=bias32,
    )
    fp16_output = F.linear(x16, weight16, bias16).float()
    fp32_output = layer(x32).float()
    dense_fp4 = torch.from_numpy(dequantize_mxfp4_groupwise(qfp4)).to(device).half()
    fp4_dequant_ref = F.linear(x16, dense_fp4, bias16).float()
    torch.testing.assert_close(fp4_output, fp4_dequant_ref, rtol=0.02, atol=0.03)
    torch.testing.assert_close(fp4_output_bk128, fp4_dequant_ref, rtol=0.02, atol=0.03)
    if fp4_output_bk64 is not None:
        try:
            torch.testing.assert_close(fp4_output_bk64, fp4_dequant_ref,
                                       rtol=0.02, atol=0.03)
        except Exception as exc:
            fp4_output_bk64 = None
            bk64_failure = f"{type(exc).__name__}: {str(exc)[:500]}"
    for output in (int4_output, fp16_output, fp32_output):
        if not torch.isfinite(output).all().item():
            raise AssertionError(name + " produced non-finite output")

    def run_fp4():
        return mxfp4_linear(x16, (fp4_data, fp4_scales), bias=bias32)

    def run_int4():
        return int4_linear(
            x16, int4_data, int4_scales, layer.out_features, 32,
            algorithm="packed", bias=bias32,
        )

    def run_fp4_bk128():
        return mxfp4_linear(
            x16, (fp4_data, fp4_scales), bias=bias32, block_k=128)

    def run_fp4_bk64():
        return mxfp4_linear(
            x16, (fp4_data, fp4_scales), bias=bias32, block_k=64)

    def run_fp16():
        return F.linear(x16, weight16, bias16)

    memory = {
        "fp4_values_and_e8m0_scale_bytes": int(qfp4.data.nbytes + qfp4.scales_e8m0.nbytes),
        "openquant_int4_values_and_fp32_scale_bytes": int(qint4.data.nbytes + qint4.scales.nbytes),
        "fp16_weight_bytes": int(layer.weight.numel() * 2),
        "fp4_savings_vs_int4_percent": 100.0 * (
            1.0 - (qfp4.data.nbytes + qfp4.scales_e8m0.nbytes)
            / (qint4.data.nbytes + qint4.scales.nbytes)),
        "fp4_savings_vs_fp16_percent": 100.0 * (
            1.0 - (qfp4.data.nbytes + qfp4.scales_e8m0.nbytes)
            / (layer.weight.numel() * 2)),
    }
    latency = {
        "measurement": "CUDA Graph replay; fixed captured activation; wrapper and output allocation included",
        "native_mxfp4": benchmark_cudagraph(run_fp4, repeats, seed + 10),
        "native_mxfp4_bk128": benchmark_cudagraph(
            run_fp4_bk128, repeats, seed + 15),
        "native_mxfp4_bk64": (
            benchmark_cudagraph(run_fp4_bk64, repeats, seed + 17)
            if fp4_output_bk64 is not None
            else {"status": "failed", "error": bk64_failure}
        ),
        "openquant_packed_int4": benchmark_cudagraph(run_int4, repeats, seed + 20),
        "pytorch_fp16": benchmark_cudagraph(run_fp16, repeats, seed + 30),
    }
    tile_choices = {
        256: latency["native_mxfp4"]["median_ms"],
        128: latency["native_mxfp4_bk128"]["median_ms"],
    }
    if latency["native_mxfp4_bk64"].get("median_ms") is not None:
        tile_choices[64] = latency["native_mxfp4_bk64"]["median_ms"]
    best_block_k = min(tile_choices, key=tile_choices.get)
    quality = {
        "mxfp4_relative_l2_vs_fp32_layer_output": float(
            torch.linalg.vector_norm(fp4_output - fp32_output)
            / torch.linalg.vector_norm(fp32_output).clamp_min(1e-12)),
        "int4_relative_l2_vs_fp32_layer_output": float(
            torch.linalg.vector_norm(int4_output - fp32_output)
            / torch.linalg.vector_norm(fp32_output).clamp_min(1e-12)),
        "fp16_relative_l2_vs_fp32_layer_output": float(
            torch.linalg.vector_norm(fp16_output - fp32_output)
            / torch.linalg.vector_norm(fp32_output).clamp_min(1e-12)),
        "mxfp4_relative_l2_vs_dequantized_mxfp4_reference": float(
            torch.linalg.vector_norm(fp4_output - fp4_dequant_ref)
            / torch.linalg.vector_norm(fp4_dequant_ref).clamp_min(1e-12)),
        "mxfp4_max_abs_vs_dequantized_mxfp4_reference": float(
            (fp4_output - fp4_dequant_ref).abs().max().item()),
    }
    return {
        "layer": name,
        "weight_shape_out_in": list(weights_np.shape),
        "captured_activation_shape": list(captured_input.shape),
        "flattened_m": int(x16.shape[0]),
        "first_mxfp4_call_seconds_including_any_compile": first_call_seconds,
        "first_mxfp4_bk128_call_seconds_including_any_compile": first_bk128_call_seconds,
        "first_mxfp4_bk64_call_seconds_including_any_compile": first_bk64_call_seconds,
        "mxfp4_bk64_failure": bk64_failure,
        "fastest_measured_block_k": best_block_k,
        "memory": memory,
        "quality": quality,
        "latency": latency,
        "replacement": {
            "mxfp4": NativeFP4Linear(layer, block_k=best_block_k),
            "int4": PackedInt4Linear(layer, qint4.data, qint4.scales,
                                      qint4.shape, 32).to(device).eval(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--output", required=True)
    parser.add_argument("--pairs", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=204)
    parser.add_argument("--pad-to-max-length", action="store_true")
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    args = parser.parse_args()
    if args.pairs < 8 or args.batch < 2 or args.repeats < 3:
        parser.error("pairs >= 8, batch >= 2 and repeats >= 3 are required")
    if not 4 <= args.max_length <= 512 or len(set(args.layers)) != len(args.layers):
        parser.error("invalid max length or duplicate layer names")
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
    indices, rows = sampled_rows(dataset, args.pairs, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = make_batches(rows, tokenizer, args.batch, args.max_length, "cuda",
                           args.pad_to_max_length)
    model = load_fp32_reference(source).cuda().eval()
    reference_embeddings = encode_batches(model, batches)
    captured = capture_layer_inputs(model, batches[0], args.layers)
    token_batch = batches[0]

    results = []
    for index, name in enumerate(args.layers):
        layer_result = profile_layer(
            model, name, captured[name], args.repeats, args.seed + index * 100)
        fp4_module = layer_result["replacement"].pop("mxfp4")
        int4_module = layer_result["replacement"].pop("int4")
        entry = layer_result
        entry["end_to_end_encoder_eager"] = {
            "fp32_reference": benchmark_encoder_eager(
                model, token_batch, args.repeats, args.seed + index * 1000 + 1),
        }
        with replace_submodule(model, name, int4_module):
            int4_embeddings = encode_batches(model, batches)
            entry["end_to_end_encoder_eager"]["one_layer_openquant_int4"] = benchmark_encoder_eager(
                model, token_batch, args.repeats, args.seed + index * 1000 + 2)
        with replace_submodule(model, name, fp4_module):
            fp4_embeddings = encode_batches(model, batches)
            entry["end_to_end_encoder_eager"]["one_layer_native_mxfp4"] = benchmark_encoder_eager(
                model, token_batch, args.repeats, args.seed + index * 1000 + 3)
        entry["heldout_stsb_quality"] = {
            "reference_spearman": float(spearmanr(
                [float(row["score"]) for row in rows], pair_scores(reference_embeddings)).statistic),
            "one_layer_openquant_int4": score_summary(
                rows, reference_embeddings, int4_embeddings, args.seed + index * 2000 + 4),
            "one_layer_native_mxfp4": score_summary(
                rows, reference_embeddings, fp4_embeddings, args.seed + index * 2000 + 5),
            "native_mxfp4_minus_openquant_int4": paired_score_delta(
                rows, fp4_embeddings, int4_embeddings, args.seed + index * 2000 + 6),
        }
        del fp4_module, int4_module
        results.append(entry)
        print(json.dumps({
            "layer": name,
            "kernel_ms": {
                key: value["median_ms"]
                for key, value in entry["latency"].items()
                if isinstance(value, dict) and "median_ms" in value
            },
            "memory": entry["memory"],
            "spearman": {
                key: value["spearman"]
                for key, value in entry["heldout_stsb_quality"].items()
                if isinstance(value, dict) and "spearman" in value
            },
        }, indent=2), flush=True)

    report = {
        "status": "experimental_real_minilm_native_mxfp4_screen",
        "model": MODEL_ID,
        "source": str(source),
        "source_sha256": file_sha256(source),
        "dataset": "sentence-transformers/stsb",
        "split": "validation; sampled held-out pairs",
        "sample_indices": indices,
        "seed": args.seed,
        "pairs": args.pairs,
        "batch": args.batch,
        "max_length": args.max_length,
        "pad_to_max_length": args.pad_to_max_length,
        "layers": args.layers,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "gpu_idle_gate_samples_percent": gpu_gate,
        "kernel_timing": "CUDA Graph replay on fixed real captured activation; output allocation and wrapper included",
        "encoder_timing": "eager fixed-shape token batch; CUDA event and synchronized wall time both reported; no graph",
        "fp4_quantization": "E2M1 codes nearest to abs(weight/scale), per-32-element power-of-two E8M0 scale; tie rule matches triton.tools.mxfp.MXFP4Tensor",
        "prior_run_note": "The initial report reports/native_fp4_minilm_seed204_20261208.json is invalid: its prototype quantizer used signed values for magnitude selection. Corrected results are saved separately and supersede that report.",
        "limitations": [
            "Layer microbenchmarks and one-layer interventions do not prove a full-model Pareto win.",
            "MXFP4 output quality is checked against FP32 and equal group-size OpenQuant INT4 on STS-B only.",
            "The kernel experiment is enabled only by this research runner; stable APIs and checkpoint formats are unchanged.",
        ],
        "layers": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Report:", output.resolve())


if __name__ == "__main__":
    main()
