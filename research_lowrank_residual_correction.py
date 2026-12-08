"""Evaluate low-rank residual correction over packed MiniLM INT4.

The correction formulas are established quantization-error reconstruction
methods. This script tests their quality, storage, and latency in OpenQuant.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer

from openquant.groupwise import Groupwise4, dequantize_int4_groupwise
from openquant.inference_v07 import (
    MODEL_ID, PackedInt4Linear, encode_sentences, load_fp32_reference, load_packed_model,
)
from research_bnb_baseline import (
    STSB_REVISION, pair_scores, sentence_components, tokenize_batches,
)
from research_bnb_full_encoder import encode_batches
from research_bnb_interleaved import check_idle_gpu
from research_budget_plan_checkpoint_eval import (
    compare_quality, interleaved_full_pass, interleaved_requests, task_metrics,
)
from research_fused_bias_end_to_end import (
    capture_graph, eager_measure, graph_measure_interleaved, median_interval,
    paired_delta_stats, tokenize_shape,
)
from research_heldout_sts13 import load_heldout, validate_frozen_audit
from research_minilm_sensitivity import sampled_rows
from research_packed_plan import tensor_bytes


TARGET_LAYER = "encoder.layer.0.intermediate.dense"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_ranks(ranks, maximum):
    if not isinstance(ranks, (list, tuple)) or not ranks:
        raise ValueError("ranks must be a nonempty list")
    if any(isinstance(rank, bool) or not isinstance(rank, int)
           or rank < 1 or rank > maximum for rank in ranks):
        raise ValueError("each rank must be an integer within the matrix dimensions")
    if len(set(ranks)) != len(ranks):
        raise ValueError("ranks must be unique")
    return sorted(ranks)


def collect_activation_covariance(model, tokenizer, rows, layer_name, batch_size,
                                  max_length, device):
    """Accumulate covariance of non-padding FP32 inputs to one Linear layer."""
    module = model.get_submodule(layer_name)
    if not isinstance(module, nn.Linear):
        raise TypeError("calibration target must be a torch.nn.Linear")
    dimension = module.in_features
    covariance = torch.zeros((dimension, dimension), device=device, dtype=torch.float64)
    state = {"mask": None, "valid_tokens": 0}

    def hook(_module, inputs):
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise TypeError("target Linear did not receive a tensor input")
        values = inputs[0].reshape(-1, dimension)
        mask = state["mask"]
        if mask is None or mask.numel() != values.shape[0]:
            raise ValueError("attention mask and target activations have incompatible shapes")
        valid = values[mask.reshape(-1).bool()].to(torch.float64)
        if valid.numel() == 0:
            return
        covariance.addmm_(valid.transpose(0, 1), valid)
        state["valid_tokens"] += int(valid.shape[0])

    handle = module.register_forward_pre_hook(hook)
    batches = tokenize_batches(tokenizer, rows, batch_size, max_length)
    try:
        with torch.inference_mode():
            for batch in batches:
                tokens = {key: value.to(device).contiguous() for key, value in batch.items()}
                state["mask"] = tokens["attention_mask"]
                encode_sentences(model, tokens)
    finally:
        handle.remove()
    if state["valid_tokens"] < dimension:
        raise ValueError("too few valid calibration tokens to estimate an activation covariance")
    covariance = (covariance / state["valid_tokens"]).to(torch.float32)
    covariance = (covariance + covariance.transpose(0, 1)) * 0.5
    return covariance.detach(), state["valid_tokens"]


def unpack_checkpoint_weight(module):
    """Reconstruct one quantized matrix for error analysis, not inference."""
    if not isinstance(module, PackedInt4Linear):
        raise TypeError("selected checkpoint layer is not PackedInt4Linear")
    out_features, in_features = module.out_features, module.in_features
    padded = module.scales.shape[1] * module.group_size
    # Groupwise4's decoder takes the serialized packed bytes as a flat array.
    data = module.packed.detach().cpu().numpy().reshape(-1).copy()
    scales = module.scales.detach().cpu().numpy().copy()
    packed = Groupwise4(data, scales, (out_features, in_features), module.group_size)
    return torch.from_numpy(dequantize_int4_groupwise(packed))


def weighted_lowrank_families(residual, covariance, ranks):
    """Build SVD and activation-weighted factors from one residual matrix."""
    residual = torch.as_tensor(residual).to(dtype=torch.float32).contiguous()
    covariance = torch.as_tensor(
        covariance, device=residual.device, dtype=torch.float32).contiguous()
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    mean_eigenvalue = eigenvalues.clamp_min(0).mean().clamp_min(1e-12)
    ridge = mean_eigenvalue * 1e-4
    roots = eigenvalues.clamp_min(ridge).sqrt()
    covariance_sqrt = (eigenvectors * roots.unsqueeze(0)) @ eigenvectors.T
    covariance_inv_sqrt = (
        eigenvectors * roots.reciprocal().unsqueeze(0)) @ eigenvectors.T

    families, diagnostics = {}, {}
    for method, matrix in (
        ("weight_svd", residual),
        ("activation_weighted", residual @ covariance_sqrt),
    ):
        left_vectors, singular_values, right_vectors = torch.linalg.svd(
            matrix, full_matrices=False)
        for rank in ranks:
            root = singular_values[:rank].clamp_min(0).sqrt()
            b = left_vectors[:, :rank] * root.unsqueeze(0)
            a = root.unsqueeze(1) * right_vectors[:rank, :]
            if method == "activation_weighted":
                a = a @ covariance_inv_sqrt
            name = f"{method}_r{rank}"
            a_half = a.to(torch.float16).cpu().contiguous()
            b_half = b.to(torch.float16).cpu().contiguous()
            families[name] = (a_half, b_half)

            error = residual - (b @ a)
            weighted_error = error @ covariance_sqrt
            diagnostics[name] = {
                "rank": rank,
                "factor_bytes": int(a_half.numel() * a_half.element_size()
                                    + b_half.numel() * b_half.element_size()),
                "weight_residual_frobenius_squared": float(torch.sum(error * error).item()),
                "activation_weighted_residual_squared": float(
                    torch.sum(weighted_error * weighted_error).item()),
                "ridge": float(ridge.item()),
                "calibration_covariance_mean_eigenvalue": float(mean_eigenvalue.item()),
                "left_factor_shape": list(a_half.shape),
                "right_factor_shape": list(b_half.shape),
            }
    return families, diagnostics


class LowRankResidualLinear(nn.Module):
    """INT4 base plus a compact FP16 low-rank weight-residual branch."""
    def __init__(self, base, left_factor, right_factor):
        super().__init__()
        if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
            raise TypeError("base module must be a compatible Linear")
        left = torch.as_tensor(left_factor)
        right = torch.as_tensor(right_factor)
        if (left.ndim != 2 or right.ndim != 2
                or left.shape[1] != base.in_features
                or right.shape != (base.out_features, left.shape[0])):
            raise ValueError("low-rank factors do not match the base layer")
        if left.dtype != torch.float16 or right.dtype != torch.float16:
            raise TypeError("low-rank factors must use FP16 storage")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.register_buffer("left_factor", left.contiguous())
        self.register_buffer("right_factor", right.contiguous())

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("Linear input dimension mismatch")
        output = self.base(x)
        leading = x.shape[:-1]
        flat = x.reshape(-1, self.in_features).to(self.left_factor.dtype)
        correction = F.linear(F.linear(flat, self.left_factor), self.right_factor)
        correction = correction.to(output.dtype).reshape(*leading, self.out_features)
        return output + correction


def replace_with_correction(model, layer_name, factors):
    parent_name, _, attr = layer_name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, attr, LowRankResidualLinear(getattr(parent, attr), *factors))


def load_variant(name, source, uniform_path, factor_bank):
    if name == "fp32":
        return load_fp32_reference(source).eval()
    if name == "fp16":
        return load_fp32_reference(source).half().eval()
    model, _counts = load_packed_model(uniform_path)
    if name != "uniform_int4":
        replace_with_correction(model, TARGET_LAYER, factor_bank[name])
    return model.eval()


def measure_quality(name, model, batches, labels):
    model = model.cuda().eval()
    torch.cuda.synchronize()
    allocated = int(torch.cuda.memory_allocated())
    reserved = int(torch.cuda.memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    first = {key: value.cuda().contiguous() for key, value in batches[0].items()}
    started = time.perf_counter()
    with torch.inference_mode():
        first_output = encode_sentences(model, first)
    torch.cuda.synchronize()
    first_ms = (time.perf_counter() - started) * 1000.0
    del first, first_output
    started = time.perf_counter()
    embeddings = encode_batches(model, batches)
    torch.cuda.synchronize()
    full_seconds = time.perf_counter() - started
    scores = pair_scores(embeddings)
    result = {
        "pair_scores": scores.tolist(),
        "task_quality_vs_labels": task_metrics(labels, scores),
        "model_unique_tensor_storage_bytes": tensor_bytes(model),
        "first_forward_after_load_ms": first_ms,
        "full_heldout_forward_wall_seconds": full_seconds,
        "peak_torch_allocated_bytes_one_model_resident": int(
            torch.cuda.max_memory_allocated()),
        "peak_torch_reserved_bytes_one_model_resident": int(
            torch.cuda.max_memory_reserved()),
        "allocated_before_forward_bytes": allocated,
        "reserved_before_forward_bytes": reserved,
    }
    del embeddings, model
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def repeated_inference_memory_check(models, tokens, names, repeats):
    """Check live CUDA allocation after repeated, fixed-shape inference calls."""
    results = {}
    for name in names:
        model = models[name]
        with torch.inference_mode():
            for _ in range(3):
                output = encode_sentences(model, tokens)
            del output
        torch.cuda.synchronize()
        baseline = int(torch.cuda.memory_allocated())
        samples = []
        with torch.inference_mode():
            for _ in range(repeats):
                output = encode_sentences(model, tokens)
                del output
                torch.cuda.synchronize()
                samples.append(int(torch.cuda.memory_allocated()))
        results[name] = {
            "repeats": repeats,
            "baseline_live_cuda_allocated_bytes_all_variants_resident": baseline,
            "minimum_live_cuda_allocated_bytes": min(samples),
            "maximum_live_cuda_allocated_bytes": max(samples),
            "final_live_cuda_allocated_bytes": samples[-1],
            "post_warmup_range_bytes": max(samples) - min(samples),
            "status": "stable" if max(samples) == min(samples) == baseline else "inspect",
            "scope": "PyTorch live CUDA allocations with all benchmark variants resident; excludes driver/context memory",
        }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--uniform-int4", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--sts13-audit", default="research_results/sts13_overlap_audit_20261208.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-layer", default=TARGET_LAYER)
    parser.add_argument("--ranks", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--calibration-pairs", type=int, default=256)
    parser.add_argument("--calibration-seed", type=int, default=20261220)
    parser.add_argument("--calibration-batch-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--event-repeats", type=int, default=30)
    parser.add_argument("--request-repeats", type=int, default=25)
    parser.add_argument("--forward-repeats", type=int, default=5)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--max-gpu-utilization", type=int, default=20)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if (args.calibration_pairs < 32 or args.calibration_batch_size < 1
            or args.batch_size < 2 or not 4 <= args.max_length <= 512
            or args.event_repeats < 2 or args.request_repeats < 3
            or args.forward_repeats < 3 or args.bootstrap_draws < 100
            or args.min_free_mb < 0
            or not 0 <= args.max_gpu_utilization <= 100):
        parser.error("invalid calibration, benchmark, or GPU settings")
    if args.target_layer != TARGET_LAYER:
        parser.error("this initial experiment is pinned to the measured intermediate layer")
    if len(set(args.ranks)) != len(args.ranks) or 16 not in args.ranks:
        parser.error("ranks must be unique and include 16 for the matched-size SVD control")
    output = Path(args.output)
    factor_path = output.with_name(output.stem + "_factors.safetensors")
    if output.exists() or factor_path.exists():
        parser.error("output or factor artifact exists; choose a fresh name")
    output.parent.mkdir(parents=True, exist_ok=True)

    gpu_util = check_idle_gpu(args.max_gpu_utilization)
    free_bytes, total_gpu_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")
    source = Path(args.source)
    uniform_path = Path(args.uniform_int4)
    source_hash = sha256_file(source)
    manifest = json.loads(uniform_path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != source_hash:
        raise ValueError("uniform INT4 checkpoint was packed from a different source model")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    calibration_data = load_dataset(
        "sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    calibration_indices, calibration_rows = sampled_rows(
        calibration_data, args.calibration_pairs, args.calibration_seed)
    calibration_model = load_fp32_reference(source).cuda().eval()
    target = calibration_model.get_submodule(args.target_layer)
    ranks = validate_ranks(args.ranks, min(target.weight.shape))
    original_weight = target.weight.detach().float().cpu().clone()
    covariance, valid_tokens = collect_activation_covariance(
        calibration_model, tokenizer, calibration_rows, args.target_layer,
        args.calibration_batch_size, args.max_length, "cuda")
    del calibration_model, calibration_data
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    packed_model, _counts = load_packed_model(uniform_path)
    packed_layer = packed_model.get_submodule(args.target_layer)
    quantized_weight = unpack_checkpoint_weight(packed_layer).float()
    group_size = int(packed_layer.group_size)
    if tuple(quantized_weight.shape) != tuple(original_weight.shape):
        raise ValueError("decoded INT4 target shape differs from source")
    residual = (original_weight - quantized_weight).cuda()
    del packed_model
    torch.cuda.empty_cache()
    factors, diagnostics = weighted_lowrank_families(residual, covariance, ranks)

    names = ["fp32", "fp16", "uniform_int4", "weight_svd_r16"]
    names.extend(f"activation_weighted_r{rank}" for rank in ranks)
    evaluated_factor_names = ["weight_svd_r16"] + [
        f"activation_weighted_r{rank}" for rank in ranks
    ]
    factor_payload = {}
    for name in evaluated_factor_names:
        pair = factors[name]
        factor_payload[name + ".left"] = pair[0].contiguous()
        factor_payload[name + ".right"] = pair[1].contiguous()
    save_file(factor_payload, str(factor_path))

    dataset, indices, audit = load_heldout()
    audit_hash = validate_frozen_audit(args.sts13_audit, audit)
    rows = [dataset[index] for index in indices]
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    components = sentence_components(rows)
    batches = tokenize_batches(tokenizer, rows, args.batch_size, args.max_length)

    measured = {}
    for name in names:
        measured[name] = measure_quality(
            name, load_variant(name, source, uniform_path, factors), batches, labels)
        print("completed held-out residual evaluation:", name, flush=True)
    scores = {name: np.asarray(value["pair_scores"], dtype=np.float64)
              for name, value in measured.items()}
    comparisons = {}
    for candidate in names:
        if candidate in ("fp32", "uniform_int4"):
            continue
        comparisons[candidate + "_vs_uniform_int4"] = compare_quality(
            labels, scores["fp32"], scores["uniform_int4"], scores[candidate],
            components, seed=args.seed + len(comparisons), draws=args.bootstrap_draws)
    if "activation_weighted_r16" in scores:
        comparisons["activation_weighted_r16_vs_weight_svd_r16"] = compare_quality(
            labels, scores["fp32"], scores["weight_svd_r16"],
            scores["activation_weighted_r16"], components,
            seed=args.seed + 100, draws=args.bootstrap_draws)

    models = {
        name: load_variant(name, source, uniform_path, factors).cuda().eval()
        for name in names
    }
    torch.cuda.synchronize()
    graph_tokens = tokenize_shape(
        tokenizer, [text for row in rows[:4] for text in (row["sentence1"], row["sentence2"])],
        args.batch_size, args.max_length, "cuda")
    memory_stability = repeated_inference_memory_check(
        models, graph_tokens,
        ["uniform_int4", "activation_weighted_r8", "activation_weighted_r16",
         "activation_weighted_r32"],
        repeats=args.request_repeats)
    operations = {name: (lambda model=model: encode_sentences(model, graph_tokens))
                  for name, model in models.items()}
    eager_samples = eager_measure(operations, args.event_repeats, args.seed)
    eager = {
        name: {"median_ms": float(np.median(values)),
               "median_bootstrap_95pct_ms": median_interval(values, args.seed),
               "samples_ms": values,
               "scope": "CUDA event elapsed for fixed-shape eager encoder call"}
        for name, values in eager_samples.items()
    }
    captures = {
        name: capture_graph(model, graph_tokens, args.min_free_mb * 1024 * 1024)
        for name, model in models.items()
    }
    graph = graph_measure_interleaved(captures, args.event_repeats, args.seed)
    request = interleaved_requests(
        models, tokenizer, [rows[0]["sentence1"], rows[0]["sentence2"]],
        args.max_length, args.request_repeats, args.seed)
    full = interleaved_full_pass(
        models, batches, len(rows), args.forward_repeats, args.seed)

    latency_delta = {}
    for name in names:
        if name == "uniform_int4":
            continue
        entry = {
            "request_wall_vs_uniform_int4": paired_delta_stats(
                request["uniform_int4"]["samples_ms"], request[name]["samples_ms"], args.seed),
            "full_heldout_wall_vs_uniform_int4": paired_delta_stats(
                full["uniform_int4"]["samples_ms"], full[name]["samples_ms"], args.seed),
            "eager_cuda_event_vs_uniform_int4": paired_delta_stats(
                eager["uniform_int4"]["samples_ms"], eager[name]["samples_ms"], args.seed),
        }
        if (graph.get(name, {}).get("status") == "captured"
                and graph.get("uniform_int4", {}).get("status") == "captured"):
            entry["cuda_graph_vs_uniform_int4"] = paired_delta_stats(
                graph["uniform_int4"]["samples_ms"], graph[name]["samples_ms"], args.seed)
        latency_delta[name] = entry

    report = {
        "status": "experimental_lowrank_residual_recovery",
        "prior_art": {
            "novelty_claim": "none",
            "closest_methods": [
                {"name": "LQER", "year": 2024,
                 "url": "https://proceedings.mlr.press/v235/zhang24j.html"},
                {"name": "QERA", "year": 2025,
                 "url": "https://proceedings.iclr.cc/paper_files/paper/2025/hash/21718991f6acf19a42376b5c7a8668c5-Abstract-Conference.html"},
                {"name": "ResCom", "year": 2026, "url": "https://arxiv.org/abs/2610.35955"},
                {"name": "SVDQuant/Nunchaku", "year": 2025,
                 "url": "https://github.com/nunchux-ai/nunchaku"},
            ],
            "scope_difference": "This tests weight-only MiniLM INT4 residuals with FP16 correction factors. The cited work establishes related residual-reconstruction methods; this script makes no algorithm originality claim.",
        },
        "model": MODEL_ID,
        "source_checkpoint_sha256": source_hash,
        "uniform_int4_checkpoint_sha256": sha256_file(uniform_path),
        "calibration_dataset": "sentence-transformers/stsb",
        "calibration_revision": STSB_REVISION,
        "calibration_split": "train",
        "calibration_indices": calibration_indices,
        "calibration_seed": args.calibration_seed,
        "calibration_pair_count": len(calibration_rows),
        "calibration_valid_token_count": valid_tokens,
        "target_layer": args.target_layer,
        "target_shape": list(original_weight.shape),
        "group_size": group_size,
        "quantized_weight_sha256": hashlib.sha256(
            quantized_weight.numpy().tobytes()).hexdigest(),
        "residual_factor_diagnostics": diagnostics,
        "factor_artifact": str(factor_path),
        "factor_artifact_sha256": sha256_file(factor_path),
        "factor_artifact_bytes": factor_path.stat().st_size,
        "heldout_dataset": audit["dataset"],
        "heldout_revision": audit["revision"],
        "heldout_split": "test, exact-overlap filtered; previously used in planner evaluations",
        "heldout_pair_count": len(rows),
        "heldout_component_count": len(components),
        "heldout_index_sha256": audit["eligible_indices_sha256"],
        "heldout_overlap_audit_sha256": audit_hash,
        "heldout_pair_scores": {
            "task_labels": labels.tolist(),
            **{name: values.tolist() for name, values in scores.items()},
        },
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap_draws,
        "batch_size_sentences": args.batch_size,
        "max_length": args.max_length,
        "gpu": torch.cuda.get_device_name(),
        "gpu_total_bytes": int(total_gpu_bytes),
        "gpu_utilization_samples_percent": gpu_util,
        "torch_version": torch.__version__,
        "variants": {
            name: {
                **{key: value for key, value in measured[name].items()
                   if key != "pair_scores"},
                "task_quality_vs_labels": measured[name]["task_quality_vs_labels"],
                "pair_score_mae_vs_fp32": float(np.mean(np.abs(
                    scores[name] - scores["fp32"]))),
                "factor_bytes": (
                    diagnostics[name]["factor_bytes"] if name in diagnostics else 0),
            }
            for name in names
        },
        "paired_quality_comparisons": comparisons,
        "latency": {
            "fixed_shape": [args.batch_size, args.max_length],
            "eager_cuda_event": eager,
            "cuda_graph": graph,
            "single_pair_text_to_ready_embedding": request,
            "full_heldout_cached_tokens": full,
            "paired_deltas_vs_uniform_int4": latency_delta,
        },
        "repeated_inference_memory_stability": memory_stability,
        "limitations": [
            "Low-rank residual reconstruction is established prior art; this is an OpenQuant compatibility and Pareto test, not an originality claim.",
            "Filtered STS13 was used in earlier planner evaluations and is not an untouched holdout.",
            "Only one MiniLM intermediate projection is corrected; other models and multi-layer interactions are untested.",
            "Factors are stored in a research sidecar; production checkpoint loading does not support them.",
            "The low-rank branch uses two separate FP16 linear operations; no fused residual kernel is implemented.",
            "PyTorch peak allocator values omit CUDA context and non-PyTorch allocations.",
        ],
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "spearman": {name: measured[name]["task_quality_vs_labels"]["spearman"] for name in names},
        "mae_vs_fp32": {name: report["variants"][name]["pair_score_mae_vs_fp32"] for name in names},
        "rank16_storage": {
            "weight_svd": measured["weight_svd_r16"]["model_unique_tensor_storage_bytes"],
            "activation_weighted": measured["activation_weighted_r16"]["model_unique_tensor_storage_bytes"],
        },
        "cuda_graph_median_ms": {name: graph.get(name, {}).get("median_ms") for name in names},
        "report": str(output),
        "factors": str(factor_path),
    }, indent=2))
    print("Report:", output)
    del models, captures, graph_tokens, operations
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
