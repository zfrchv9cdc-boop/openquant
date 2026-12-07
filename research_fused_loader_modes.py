"""Measure safe and prevalidated fused-embedding loader modes on MiniLM L6.

The safe loader validates CUDA indices in every eager call and falls back to
the original embedding path during graph capture. The trusted loader assumes
the caller validates token IDs before moving them to CUDA or capturing a graph.
This benchmark times that CPU validation as part of each trusted text request.
"""
import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences, load_packed_model
from openquant.research_fused_bert_embeddings import ResearchFusedBertEmbeddings
from research_bnb_baseline import (
    STSB_REVISION,
    component_correlation_deltas,
    pair_scores,
    sentence_components,
)
from research_bnb_full_encoder import sha256_file, validate_openquant_manifest
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph,
    eager_measure,
    graph_measure_interleaved,
    paired_delta_stats,
    parse_shape,
    tokenize_shape,
)
from research_packed_plan import tensor_bytes


def validate_cpu_tokens(encoded, vocab_size, type_vocab_size, max_positions):
    """Validate tokenizer output on CPU before a trusted CUDA dispatch."""
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        raise ValueError("tokenizer output must contain input_ids")
    ids = encoded["input_ids"]
    if (not isinstance(ids, torch.Tensor) or ids.device.type != "cpu"
            or ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64)
            or min(ids.shape) < 1):
        raise ValueError("input_ids must be a nonempty rank-two CPU integer tensor")
    if ids.min().item() < 0 or ids.max().item() >= vocab_size:
        raise ValueError("input_ids contain an ID outside the model vocabulary")
    if ids.shape[1] > max_positions:
        raise ValueError("sequence length exceeds the model position table")
    token_types = encoded.get("token_type_ids")
    if token_types is not None:
        if (not isinstance(token_types, torch.Tensor) or token_types.device.type != "cpu"
                or token_types.shape != ids.shape
                or token_types.dtype not in (torch.int32, torch.int64)):
            raise ValueError("token_type_ids must be a matching CPU integer tensor")
        if token_types.min().item() < 0 or token_types.max().item() >= type_vocab_size:
            raise ValueError("token_type_ids contain an ID outside the model type vocabulary")
    return {
        "input_id_min": int(ids.min().item()),
        "input_id_max": int(ids.max().item()),
        "token_type_ids_checked": token_types is not None,
        "sequence_length": int(ids.shape[1]),
    }


def _text_request_ms(model, tokenizer, texts, sequence, mode,
                     vocab_size, type_vocab_size, max_positions):
    torch.cuda.synchronize()
    started = time.perf_counter()
    encoded = tokenizer(
        texts, padding="max_length", truncation=True,
        max_length=sequence, return_tensors="pt")
    if mode == "trusted":
        validate_cpu_tokens(encoded, vocab_size, type_vocab_size, max_positions)
    tokens = {key: value.cuda().contiguous() for key, value in encoded.items()}
    with torch.inference_mode():
        output = encode_sentences(model, tokens)
    torch.cuda.synchronize()
    ready = output.cpu()
    torch.cuda.synchronize()
    if not torch.isfinite(ready).all().item():
        raise RuntimeError(f"{mode} loader returned nonfinite embeddings")
    return (time.perf_counter() - started) * 1000.0


def interleaved_text_requests(models, tokenizer, texts, sequence, repeats, seed,
                              vocab_size, type_vocab_size, max_positions):
    if repeats < 3 or not texts:
        raise ValueError("text timing requires at least three repeats and nonempty input")
    modes = {"openquant": "baseline", "fused_safe": "safe", "fused_trusted": "trusted"}
    for name, model in models.items():
        _text_request_ms(model, tokenizer, texts, sequence, modes[name],
                         vocab_size, type_vocab_size, max_positions)
    samples = {name: [] for name in models}
    rng = random.Random(seed)
    for _ in range(repeats):
        order = list(models)
        rng.shuffle(order)
        for name in order:
            samples[name].append(_text_request_ms(
                models[name], tokenizer, texts, sequence, modes[name],
                vocab_size, type_vocab_size, max_positions))
    return {
        name: {
            "median_ms": statistics.median(values),
            "median_bootstrap_95pct_ms": _median_interval(values, seed),
            "derived_serial_texts_per_second": len(texts) * 1000.0 / statistics.median(values),
            "samples_ms": values,
        }
        for name, values in samples.items()
    }


def _median_interval(values, seed, draws=2000):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("need at least two finite timing samples")
    rng = np.random.default_rng(seed)
    sample = x[rng.integers(0, len(x), size=(draws, len(x)))]
    return [float(value) for value in np.quantile(np.median(sample, axis=1), [.025, .975])]


def _encode_model_set(models, tokenizer, rows, sequence, batch_size,
                      vocab_size, type_vocab_size, max_positions, *, device="cuda"):
    """Encode one shared CPU-tokenized workload, validating before trusted use."""
    if not models or batch_size < 1 or not rows:
        raise ValueError("models, rows, and positive batch_size are required")
    texts = [sentence for row in rows
             for sentence in (row["sentence1"], row["sentence2"])]
    chunks = {name: [] for name in models}
    validation_batches = 0
    minimum_token_id = None
    maximum_token_id = None
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size], padding="max_length",
            truncation=True, max_length=sequence, return_tensors="pt")
        checked = validate_cpu_tokens(
            encoded, vocab_size, type_vocab_size, max_positions)
        validation_batches += 1
        minimum_token_id = (checked["input_id_min"] if minimum_token_id is None
                            else min(minimum_token_id, checked["input_id_min"]))
        maximum_token_id = (checked["input_id_max"] if maximum_token_id is None
                            else max(maximum_token_id, checked["input_id_max"]))
        tokens = {key: value.to(device).contiguous()
                  for key, value in encoded.items()}
        with torch.inference_mode():
            for name, model in models.items():
                chunks[name].append(encode_sentences(model, tokens).detach().cpu())
    embeddings = {name: torch.cat(values, dim=0) for name, values in chunks.items()}
    return embeddings, {
        "status": "passed",
        "validated_cpu_batches": validation_batches,
        "minimum_input_id": minimum_token_id,
        "maximum_input_id": maximum_token_id,
        "validation_before_device_transfer": True,
        "same_token_batches_reused_for_all_modes": True,
    }


def _task_quality(models, tokenizer, rows, sequence, batch_size, seed, draws):
    base = models["fused_trusted"].embeddings.base
    embeddings, token_validation = _encode_model_set(
        models, tokenizer, rows, sequence, batch_size,
        base.word_embeddings.num_embeddings,
        base.token_type_embeddings.num_embeddings,
        base.position_embeddings.num_embeddings,
    )
    scores = {name: pair_scores(value) for name, value in embeddings.items()}
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    baseline = scores["openquant"]
    result = {}
    for name in ("fused_safe", "fused_trusted"):
        result[name] = {
            "score_mae_vs_openquant": float(np.abs(scores[name] - baseline).mean()),
            "score_abs_error_p95_vs_openquant": float(np.quantile(np.abs(scores[name] - baseline), .95)),
            "component_bootstrap_spearman_delta": component_correlation_deltas(
                labels, baseline, scores[name], sentence_components(rows),
                seed=seed, draws=draws),
        }
    return {
        "pair_count": len(rows),
        "component_count": len(sentence_components(rows)),
        "trusted_input_prevalidation": token_validation,
        "task_spearman": {
            name: float(spearmanr(labels, score).statistic)
            for name, score in scores.items()},
        "mode_deltas": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--archive", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--shapes", nargs="+", default=["1x16", "4x32", "8x64"])
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--text-repeats", type=int, default=25)
    parser.add_argument("--quality-batch", type=int, default=32)
    parser.add_argument("--quality-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=951)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--max-gpu-utilization", type=int, default=20)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    if (args.repeats < 3 or args.text_repeats < 3 or args.quality_batch < 1
            or args.quality_draws < 100 or args.min_free_mb < 0
            or not 0 <= args.max_gpu_utilization <= 100):
        parser.error("invalid repetition, quality, memory, or utilization setting")
    shapes = [parse_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes) or max(seq for _, seq in shapes) > 512:
        parser.error("shapes must be unique and fit MiniLM's position table")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    utilization = check_idle_gpu(args.max_gpu_utilization)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")
    check_no_known_game()

    source, archive = Path(args.source), Path(args.archive)
    source_sha = sha256_file(source)
    manifest = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8-sig"))
    inventory = validate_openquant_manifest(manifest, source_sha)
    snapshot = Path(snapshot_download(MODEL_ID, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), use_fast=True, local_files_only=True)
    tokenizer_files = {
        name: sha256_file(snapshot / name)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
        if (snapshot / name).is_file()
    }
    if "tokenizer.json" not in tokenizer_files and "vocab.txt" not in tokenizer_files:
        raise ValueError("cached model snapshot contains no recognized tokenizer vocabulary")

    baseline, counts = load_packed_model(archive)
    safe, safe_counts = load_packed_model(archive, fuse_embeddings=True)
    trusted, trusted_counts = load_packed_model(
        archive, fuse_embeddings=True, trusted_indices=True)
    if counts != safe_counts or counts != trusted_counts:
        raise ValueError("loader modes produced different packed model inventories")
    if not isinstance(safe.embeddings, ResearchFusedBertEmbeddings):
        raise TypeError("safe loader did not install the fused embedding adapter")
    if safe.embeddings.trusted_indices or not trusted.embeddings.trusted_indices:
        raise ValueError("loader trust modes were not configured as requested")

    models = {
        "openquant": baseline.cuda().eval(),
        "fused_safe": safe.cuda().eval(),
        "fused_trusted": trusted.cuda().eval(),
    }
    storage = {name: tensor_bytes(model) for name, model in models.items()}
    torch.cuda.reset_peak_memory_stats()
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()

    dataset = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="validation")
    timing_indices = sorted(random.Random(args.seed).sample(
        range(len(dataset)), max(batch for batch, _ in shapes)))
    timing_texts = [dataset[index]["sentence1"] for index in timing_indices]
    vocab_size = models["fused_trusted"].embeddings.base.word_embeddings.num_embeddings
    type_vocab_size = models["fused_trusted"].embeddings.base.token_type_embeddings.num_embeddings
    max_positions = models["fused_trusted"].embeddings.base.position_embeddings.num_embeddings

    shape_results = []
    for shape_index, (batch, sequence) in enumerate(shapes):
        tokens = tokenize_shape(tokenizer, timing_texts, batch, sequence, "cuda")
        # Validate the fixed tensor inputs before any trusted-mode timing/capture.
        validate_cpu_tokens(
            {key: value.cpu() for key, value in tokens.items()},
            vocab_size, type_vocab_size, max_positions)
        operations = {
            name: (lambda model=model: encode_sentences(model, tokens))
            for name, model in models.items()
        }
        first_call = {}
        for name, operation in operations.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            operation()
            torch.cuda.synchronize()
            first_call[name] = (time.perf_counter() - start) * 1000.0

        with torch.inference_mode():
            outputs = {name: encode_sentences(model, tokens) for name, model in models.items()}
        for name, value in outputs.items():
            if not torch.isfinite(value).all():
                raise RuntimeError(f"{name} produced nonfinite embeddings")
        errors = {
            name: float((outputs[name].float() - outputs["openquant"].float()).abs().max().item())
            for name in ("fused_safe", "fused_trusted")
        }
        torch.testing.assert_close(outputs["fused_safe"], outputs["openquant"], rtol=0, atol=1e-4)
        torch.testing.assert_close(outputs["fused_trusted"], outputs["openquant"], rtol=0, atol=1e-4)
        eager = eager_measure(operations, args.repeats, args.seed + shape_index)
        captures = {
            name: capture_graph(
                model, tokens, args.min_free_mb * 1024 * 1024,
                # Safe mode deliberately uses the legacy embedding path during
                # graph capture; validate that fallback against the baseline.
                reference_output=(outputs["openquant"] if name == "fused_safe" else None),
            )
            for name, model in models.items()
        }
        safe_graph_dispatch = safe.embeddings.last_dispatch
        if captures["fused_safe"].get("status") == "captured" and safe_graph_dispatch != "fallback":
            raise RuntimeError("safe loader did not fall back during CUDA Graph capture")
        graphs = graph_measure_interleaved(captures, args.repeats, args.seed + shape_index)
        graph_deltas = {
            name: paired_delta_stats(
                graphs["openquant"]["samples_ms"], graphs[name]["samples_ms"],
                args.seed + shape_index)
            for name in ("fused_safe", "fused_trusted")
            if graphs["openquant"].get("status") == "captured"
            and graphs[name].get("status") == "captured"
        }
        text = interleaved_text_requests(
            models, tokenizer, timing_texts[:batch], sequence,
            args.text_repeats, args.seed + shape_index,
            vocab_size, type_vocab_size, max_positions)
        text_deltas = {
            name: paired_delta_stats(
                text["openquant"]["samples_ms"], text[name]["samples_ms"],
                args.seed + shape_index)
            for name in ("fused_safe", "fused_trusted")
        }
        shape_results.append({
            "shape": [batch, sequence],
            "max_abs_embedding_error_vs_openquant": errors,
            "first_call_wall_ms_including_compile_if_needed": first_call,
            "eager_cuda_event": {
                name: {"median_ms": statistics.median(values),
                       "samples_ms": values}
                for name, values in eager.items()},
            "cuda_graph": graphs,
            "graph_delta_vs_openquant": graph_deltas,
            "text_request_wall": text,
            "text_delta_vs_openquant": text_deltas,
            "safe_graph_dispatch": safe_graph_dispatch,
        })
        del outputs, captures
        print("completed", batch, "x", sequence, flush=True)

    quality = _task_quality(
        models, tokenizer, dataset, 128, args.quality_batch, args.seed, args.quality_draws)
    torch.cuda.synchronize()
    check_no_known_game()
    report = {
        "status": "experimental_fused_loader_safe_vs_trusted",
        "model_id": MODEL_ID,
        "model_revision": snapshot.name,
        "source_sha256": source_sha,
        "tokenizer_file_sha256": tokenizer_files,
        "archive_sha256": sha256_file(archive),
        "archive_inventory": inventory,
        "loader_modes": {
            "openquant": "fuse_embeddings=False",
            "fused_safe": "fuse_embeddings=True, trusted_indices=False; GPU range validation in eager calls; graph capture falls back",
            "fused_trusted": "fuse_embeddings=True, trusted_indices=True; caller prevalidates CPU token IDs before transfer",
        },
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dataset": "sentence-transformers/stsb",
        "dataset_split": "validation",
        "dataset_revision": STSB_REVISION,
        "dataset_fingerprint": dataset._fingerprint,
        "seed": args.seed,
        "timing_sample_indices": timing_indices,
        "preflight_gpu_utilization_samples": utilization,
        "free_bytes_before_run": free_bytes,
        "total_bytes": total_bytes,
        "model_tensor_storage_bytes": storage,
        "peak_allocated_vram_all_three_variants_bytes": torch.cuda.max_memory_allocated(),
        "quality": quality,
        "results": shape_results,
        "limitations": (
            "The trusted text request includes CPU token-ID range validation before H2D transfer. "
            "Safe mode includes synchronization from GPU min/max checks. Graph safe mode is expected "
            "to use the existing embedding path. All variants use identical quantized weights; this "
            "report characterizes loader dispatch and validation overhead, not a new quantization algorithm."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Report:", output)
    print(json.dumps({
        "storage_bytes": storage,
        "quality": quality,
        "per_shape_text_medians_ms": {
            "x".join(map(str, row["shape"])): {
                name: result["median_ms"]
                for name, result in row["text_request_wall"].items()}
            for row in shape_results},
    }, indent=2))


if __name__ == "__main__":
    main()
