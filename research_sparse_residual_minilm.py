"""Benchmark matched-budget sparse residual recovery on real MiniLM tasks.

This is an opt-in research harness.  Calibration is activation-second-moment
based; execution compares ordinary INT4 group-32, group-64, and group-64 plus
six (or shape-derived) sparse residual entries per output row.  It does not
write a production checkpoint or change stable OpenQuant APIs.
"""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Linear,
    encode_sentences,
    load_fp32_reference,
)
from openquant.research_sparse_residual import (
    SparseResidual4,
    pack_sparse_residual,
    sparse_correction,
    sparse_int4_linear_fused,
)
from research_clipping_minilm import collect_importance, normal
from research_minilm_sensitivity import get_embeddings, sampled_rows
from research_bnb_baseline import (
    component_correlation_deltas,
    pair_scores,
    sentence_components,
)
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph,
    graph_measure_interleaved,
    median_interval,
    paired_delta_stats,
)
from research_task_eval import (
    STSB_REVISION,
    SICKR_REVISION,
    task_metrics,
)
from research_packed_plan import tensor_bytes


DEFAULT_LAYERS = [f"encoder.layer.{i}.intermediate.dense" for i in (0, 2, 4, 5)]


class SparseResidualLinear(torch.nn.Module):
    """Research wrapper with eager or fused sparse residual execution."""

    def __init__(self, original, packed: SparseResidual4, *, fused=False):
        super().__init__()
        self.base = PackedInt4Linear(
            original,
            packed.quantized.data,
            packed.quantized.scales,
            packed.quantized.shape,
            packed.quantized.group_size,
        )
        self.entries_per_row = packed.entries_per_row
        self.fused = bool(fused)
        self.register_buffer(
            "sparse_indices",
            torch.from_numpy(packed.indices.copy()),
        )
        self.register_buffer(
            "sparse_values",
            torch.from_numpy(packed.values.copy()),
        )

    def forward(self, x):
        if x.shape[-1] != self.base.in_features:
            raise ValueError("Linear input dimension mismatch")
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.base.in_features)
        if self.fused:
            flat16 = flat.to(torch.float16).contiguous()
            output = sparse_int4_linear_fused(
                flat16,
                self.base.packed,
                self.base.scales,
                self.sparse_indices,
                self.sparse_values,
                self.base.out_features,
                self.base.group_size,
                bias=self.base.bias.to(torch.float32).contiguous()
                if self.base.bias is not None else None,
            )
            return output.reshape(*shape, self.base.out_features).to(x.dtype)
        base = self.base(x)
        correction = sparse_correction(
            flat,
            self.sparse_indices,
            self.sparse_values,
        )
        return (base.reshape(-1, self.base.out_features) + correction).reshape(
            *shape, self.base.out_features
        ).to(x.dtype)


@contextmanager
def install_variants(model, specs, *, fused=False):
    originals = []
    try:
        for name, spec in specs.items():
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if type(original) is not torch.nn.Linear:
                raise TypeError("expected a standard Linear: " + name)
            if isinstance(spec, SparseResidual4):
                replacement = SparseResidualLinear(original, spec, fused=fused)
            else:
                replacement = PackedInt4Linear(
                    original, spec.data, spec.scales, spec.shape, spec.group_size
                )
            replacement = replacement.to(original.weight.device).eval()
            originals.append((parent, attr, original))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(originals):
            setattr(parent, attr, original)


def interleaved_forward(models, tokens, repeats, seed):
    """Warm and time all variants in randomized rounds, preserving pairing."""
    operations = {
        name: (lambda model=model: encode_sentences(model, tokens))
        for name, model in models.items()
    }
    with torch.inference_mode():
        for operation in operations.values():
            for _ in range(3):
                operation()
        torch.cuda.synchronize()
        rng = np.random.default_rng(seed)
        events = []
        for _ in range(repeats):
            order = list(operations)
            rng.shuffle(order)
            round_events = []
            for name in order:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                operations[name]()
                end.record()
                round_events.append((name, start, end))
            events.append(round_events)
        torch.cuda.synchronize()
    values = {name: [] for name in operations}
    for round_events in events:
        for name, start, end in round_events:
            values[name].append(float(start.elapsed_time(end)))
    return values


def first_compilation_ms(model, tokens):
    """Measure first synchronized execution separately from warmed timing."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        encode_sentences(model, tokens)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000.0


def materialize_variant(source, specs, *, fused=False):
    """Create one independent model so interleaved timing is fair."""
    model = load_fp32_reference(source).cuda().eval()
    for name, spec in specs.items():
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        original = getattr(parent, attr)
        if isinstance(spec, SparseResidual4):
            replacement = SparseResidualLinear(original, spec, fused=fused)
        else:
            replacement = PackedInt4Linear(
                original, spec.data, spec.scales, spec.shape, spec.group_size
            )
        setattr(parent, attr, replacement.to(original.weight.device).eval())
    return model


def build_variants(model, layers, importance, native_packer=None):
    variants = {
        "int4_g32": {},
        "int4_g64": {},
        "g64_sparse_unweighted": {},
        "g64_sparse_activation_weighted": {},
    }
    storage = {name: 0 for name in variants}
    packer_validation = {
        "backend": "rust" if native_packer is not None else "numpy",
        "exact_python_parity_checked": native_packer is not None,
        "calls": [],
    }

    def pack_residual(name, weight, weights_importance, kind):
        started = time.perf_counter()
        reference = pack_sparse_residual(
            weight, group_size=64, importance=weights_importance,
        )
        python_seconds = time.perf_counter() - started
        if native_packer is None:
            return reference
        started = time.perf_counter()
        native = native_packer.pack(
            weight, group_size=64, importance=weights_importance,
        )
        rust_seconds = time.perf_counter() - started
        exact = (
            np.array_equal(native.quantized.data, reference.quantized.data)
            and np.array_equal(native.quantized.scales, reference.quantized.scales)
            and np.array_equal(native.indices, reference.indices)
            and np.array_equal(native.values, reference.values)
        )
        if not exact:
            raise AssertionError(f"Rust sparse pack differs from NumPy for {name} ({kind})")
        packer_validation["calls"].append({
            "layer": name,
            "selection": kind,
            "python_reference_seconds": python_seconds,
            "rust_seconds": rust_seconds,
            "exact_parity": True,
        })
        return native

    for name in layers:
        weight = model.get_submodule(name).weight.detach().float().cpu().numpy()
        q32 = quantize_int4_groupwise(weight, 32)
        q64 = quantize_int4_groupwise(weight, 64)
        sparse_unweighted = pack_residual(
            name, weight, np.ones(weight.shape[1], dtype=np.float32), "unweighted",
        )
        sparse_weighted = pack_residual(
            name, weight, importance[name], "activation_weighted",
        )
        variants["int4_g32"][name] = q32
        variants["int4_g64"][name] = q64
        variants["g64_sparse_unweighted"][name] = sparse_unweighted
        variants["g64_sparse_activation_weighted"][name] = sparse_weighted
        storage["int4_g32"] += q32.data.nbytes + q32.scales.nbytes
        storage["int4_g64"] += q64.data.nbytes + q64.scales.nbytes
        storage["g64_sparse_unweighted"] += sparse_unweighted.selected_bytes
        storage["g64_sparse_activation_weighted"] += sparse_weighted.selected_bytes
    if storage["g64_sparse_unweighted"] != storage["int4_g32"]:
        raise AssertionError("unweighted sparse variant exceeds the group-32 budget")
    if storage["g64_sparse_activation_weighted"] != storage["int4_g32"]:
        raise AssertionError("weighted sparse variant exceeds the group-32 budget")
    return variants, storage, packer_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--dataset", choices=("stsb", "sickr"), default="sickr")
    parser.add_argument("--calibration-pairs", type=int, default=128)
    parser.add_argument("--stsb-pairs", type=int, default=256)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--fused", action="store_true",
                        help="use the opt-in Triton sparse epilogue")
    parser.add_argument("--rust-residual-packing", action="store_true",
                        help="use optional Rust packer after exact NumPy parity checks")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--max-gpu-utilization", type=int, default=20)
    parser.add_argument("--skip-graphs", action="store_true",
                        help="skip CUDA Graph capture and report it as unsupported")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required for the real-model benchmark")
    if (args.calibration_pairs < 3 or args.batch < 1 or args.repeats < 2
            or args.draws < 1 or args.min_free_mb < 0
            or not 0 <= args.max_gpu_utilization <= 100):
        parser.error("invalid calibration, batch, or repeat count")
    if len(set(args.layers)) != len(args.layers):
        parser.error("layer names must be unique")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    source = Path(args.source)
    if not source.is_file():
        parser.error("checkpoint missing: " + str(source))
    try:
        observed_gpu_utilization = check_idle_gpu(args.max_gpu_utilization)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")
    train = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    calibration_indices, calibration = sampled_rows(train, args.calibration_pairs, args.seed)
    if args.dataset == "sickr":
        evaluation_dataset = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
        all_evaluation = list(evaluation_dataset)
        seen = {normal(row[key]) for row in calibration for key in ("sentence1", "sentence2")}
        evaluation_indices = [
            index for index, row in enumerate(all_evaluation)
            if normal(row["sentence1"]) not in seen
            and normal(row["sentence2"]) not in seen
        ]
        evaluation = [all_evaluation[index] for index in evaluation_indices]
        removed = len(all_evaluation) - len(evaluation)
        evaluation_name, evaluation_revision = "mteb/sickr-sts", SICKR_REVISION
    else:
        evaluation_dataset = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="validation")
        evaluation_indices, evaluation = sampled_rows(evaluation_dataset, args.stsb_pairs, args.seed + 1)
        removed, evaluation_name, evaluation_revision = 0, "sentence-transformers/stsb", STSB_REVISION
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    full_model_tensor_storage_bytes = tensor_bytes(model)
    importance = collect_importance(model, tokenizer, calibration, args.layers, args.batch, args.max_length)
    native_packer = None
    if args.rust_residual_packing:
        from openquant.rust_sparse_residual import RustSparseResidualPacker
        try:
            native_packer = RustSparseResidualPacker()
        except (FileNotFoundError, OSError, RuntimeError) as error:
            parser.error(f"Rust residual packer unavailable: {error}")
    variants, selected_storage, packer_validation = build_variants(
        model, args.layers, importance, native_packer=native_packer,
    )
    reference = get_embeddings(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
    reference_metrics = task_metrics(evaluation, reference)
    texts = [text for row in evaluation[:args.batch] for text in (row["sentence1"], row["sentence2"])]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
    tokens = {key: value.cuda() for key, value in tokens.items()}
    results = {}
    quality_scores = {"fp32": pair_scores(reference)}
    for method, specs in variants.items():
        with install_variants(model, specs, fused=args.fused and method.startswith("g64_sparse")):
            torch.cuda.reset_peak_memory_stats()
            embeddings = get_embeddings(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
            metrics = task_metrics(evaluation, embeddings)
            quality_scores[method] = pair_scores(embeddings)
            results[method] = {
                "task_metrics": {key: value for key, value in metrics.items()
                                 if key != "cosine_scores"},
                "model_tensor_storage_bytes": tensor_bytes(model),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }

    labels = np.asarray([float(row["score"]) for row in evaluation], dtype=np.float64)
    components = sentence_components(evaluation)
    for method in variants:
        results[method]["quality_bootstrap_vs_fp32"] = component_correlation_deltas(
            labels, quality_scores["fp32"], quality_scores[method], components,
            seed=args.seed, draws=args.draws,
        )
        results[method]["quality_bootstrap_vs_int4_g32"] = component_correlation_deltas(
            labels, quality_scores["int4_g32"], quality_scores[method], components,
            seed=args.seed, draws=args.draws,
        )

    # Release the quality model before materializing independent timing models.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    check_no_known_game()
    latency_models = {
        method: materialize_variant(
            source, specs,
            fused=args.fused and method.startswith("g64_sparse"),
        )
        for method, specs in variants.items()
    }
    first_compile_ms = {
        method: first_compilation_ms(latency_models[method], tokens)
        for method in variants
    }
    eager_samples = interleaved_forward(latency_models, tokens, args.repeats, args.seed + 17)
    eager_timing = {
        method: {
            "median_ms": statistics.median(samples),
            "median_bootstrap_95pct_ms": median_interval(samples, args.seed + 18),
            "samples_ms": samples,
            "scope": "warmed encoder forward plus pooling; tokenization and host transfers excluded",
        }
        for method, samples in eager_samples.items()
    }
    for method in variants:
        results[method]["first_compilation_ms_including_sync"] = first_compile_ms[method]
        results[method]["eager_timing"] = eager_timing[method]
        results[method]["eager_delta_vs_int4_g32"] = paired_delta_stats(
            eager_samples["int4_g32"], eager_samples[method], args.seed + 19,
        )

    graph_timing = {}
    graph_deltas = {}
    if args.skip_graphs:
        graph_timing = {method: {"status": "skipped_by_flag"} for method in variants}
    else:
        check_no_known_game()
        captures = {
            method: capture_graph(
                latency_models[method], tokens, args.min_free_mb * 1024 * 1024,
            )
            for method in variants
        }
        graph_timing = graph_measure_interleaved(captures, args.repeats, args.seed + 23)
        for method in variants:
            if (graph_timing.get("int4_g32", {}).get("status") == "captured"
                    and graph_timing.get(method, {}).get("status") == "captured"):
                graph_deltas[method] = paired_delta_stats(
                    graph_timing["int4_g32"]["samples_ms"],
                    graph_timing[method]["samples_ms"],
                    args.seed + 24,
                )
        del captures
    for method in variants:
        results[method]["cuda_graph_timing"] = graph_timing.get(method, {"status": "unavailable"})
        results[method]["cuda_graph_delta_vs_int4_g32"] = graph_deltas.get(
            method, {"status": "inconclusive; both variants were not captured"}
        )
    for value in latency_models.values():
        del value
    del latency_models
    torch.cuda.synchronize()
    gc.collect()
    report = {
        "status": "experimental_matched_budget_sparse_residual",
        "model": MODEL_ID,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dataset": evaluation_name,
        "dataset_revision": evaluation_revision,
        "calibration_split": "train",
        "calibration_indices": calibration_indices,
        "evaluation_indices": evaluation_indices,
        "exact_calibration_overlap_removed": removed,
        "seed": args.seed,
        "layers": args.layers,
        "batch": args.batch,
        "max_length": args.max_length,
        "repeats": args.repeats,
        "bootstrap_draws": args.draws,
        "fused": args.fused,
        "residual_packing": packer_validation,
        "preflight_gpu_utilization_percent": observed_gpu_utilization,
        "preflight_free_gpu_bytes": int(free_bytes),
        "preflight_total_gpu_bytes": int(total_bytes),
        "gpu_utilization_limit_percent": args.max_gpu_utilization,
        "minimum_free_gpu_bytes": args.min_free_mb * 1024 * 1024,
        "selected_storage_bytes": selected_storage,
        "intervention_scope": {
            "selected_layers": args.layers,
            "selected_layer_count": len(args.layers),
            "full_model_tensor_storage_scope": "all model tensors; selected layers replaced, every unselected weight remains FP32",
            "full_model_fp32_tensor_storage_bytes": full_model_tensor_storage_bytes,
        },
        "reference_task_metrics": {key: value for key, value in reference_metrics.items()
                                    if key != "cosine_scores"},
        "results": results,
        "limitations": [
            "Sparse residual correction is established prior art; this is a matched-budget OpenQuant experiment.",
            "GPU timing includes the research wrapper and excludes tokenization; use text-to-ready timing separately for end-to-end claims.",
            "The fused Triton path is opt-in and unvalidated until the GPU correctness test is run.",
            "Eager and CUDA Graph timings are randomized and interleaved across variants; first compilation is reported separately.",
            "CUDA Graph timing is reported as captured, failed, or skipped; no graph result is treated as supported when capture fails.",
            "This is a four-layer partial intervention; selected-byte parity does not mean the complete model is group-64 sparse compressed.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected_storage_bytes": selected_storage, "results": results}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
