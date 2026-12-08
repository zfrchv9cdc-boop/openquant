"""Cross-model real-workload check for OpenQuant's fused BERT embeddings.

Builds an OpenQuant INT4 model directly from one pinned Hugging Face BERT
checkpoint, then compares the ordinary packed embedding path with the fused
packed embedding + LayerNorm path on pinned STS-B or SICK-R data. This is a
research benchmark; it does not modify the production loader.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
import triton
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import (
    PackedInt4Embedding,
    PackedInt4Linear,
    encode_sentences,
)
from openquant.research_fused_bert_embeddings import ResearchFusedBertEmbeddings
from research_bnb_baseline import SICKR_REVISION, STSB_REVISION
from research_bnb_full_encoder import sha256_file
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
from research_fused_bert_embedding_benchmark import (
    capture_embedding_stage_graph,
    embedding_stage_operation,
    encode_dataset,
    move_models_to_cuda_with_memory,
    quality_report,
    replace_full_embeddings,
    screen,
    validate_changed_token_graph,
)
from research_heldout_sts13 import load_heldout as load_sts13_heldout
from research_heldout_sts13 import validate_frozen_audit as validate_sts13_audit
from research_fused_embedding_benchmark import interleaved_text_request_measure
from research_packed_plan import tensor_bytes


MODEL_ID = "sentence-transformers/paraphrase-MiniLM-L3-v2"
MODEL_REVISION = "4ca70771034acceecb2e72475f72050fcdde4ddc"


def validate_sentence_transformer_metadata(snapshot, hidden_size, max_positions):
    """Require the exact masked-mean-only pipeline used by this evaluator."""
    snapshot = Path(snapshot)
    modules = json.loads((snapshot / "modules.json").read_text(encoding="utf-8"))
    module_types = [entry.get("type", "").rsplit(".", 1)[-1] for entry in modules]
    if module_types != ["Transformer", "Pooling"]:
        raise ValueError("only a Transformer followed by one Pooling module is supported")

    pooling = json.loads((snapshot / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    active_modes = {
        key for key, enabled in pooling.items()
        if key.startswith("pooling_mode_") and enabled is True
    }
    if (active_modes != {"pooling_mode_mean_tokens"}
            or pooling.get("word_embedding_dimension") != hidden_size):
        raise ValueError("benchmark requires matching-dimension masked mean-token pooling only")

    sentence_config = json.loads(
        (snapshot / "sentence_bert_config.json").read_text(encoding="utf-8"))
    max_seq_length = sentence_config.get("max_seq_length")
    if (not isinstance(max_seq_length, int) or isinstance(max_seq_length, bool)
            or max_seq_length < 1 or max_seq_length > max_positions):
        raise ValueError("Sentence-Transformers max_seq_length is missing or invalid")
    return {
        "module_types": module_types,
        "active_pooling_modes": sorted(active_modes),
        "max_seq_length": max_seq_length,
    }


def quantize_bert_model(model, group_size=32):
    """Replace BERT linear layers and word/position tables with packed INT4.

    The input model is modified in place. Token-type embeddings, LayerNorms,
    biases, and non-weight buffers remain in their original precision, matching
    OpenQuant's current INT4 checkpoint policy.
    """
    if not isinstance(group_size, int) or isinstance(group_size, bool):
        raise ValueError("group_size must be an even integer >= 2")
    if group_size < 2 or group_size % 2:
        raise ValueError("group_size must be an even integer >= 2")
    config = getattr(model, "config", None)
    if (config is None or getattr(config, "model_type", None) != "bert"
            or getattr(config, "position_embedding_type", None) != "absolute"):
        raise TypeError("only absolute-position Hugging Face BERT models are supported")
    if not hasattr(model, "embeddings"):
        raise TypeError("model has no BERT embeddings module")

    targets = {
        "embeddings.word_embeddings",
        "embeddings.position_embeddings",
    }
    modules = list(model.named_modules())
    found = {name for name, module in modules if name in targets and isinstance(module, nn.Embedding)}
    if found != targets:
        raise TypeError("expected BERT word and absolute-position embedding tables")

    replacements = []
    linear_count = 0
    embedding_count = 0
    for name, module in modules:
        quantize_embedding = name in targets and isinstance(module, nn.Embedding)
        if not isinstance(module, nn.Linear) and not quantize_embedding:
            continue
        weight = module.weight.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        packed = quantize_int4_groupwise(weight, group_size)
        args = (module, packed.data, packed.scales, packed.shape, group_size)
        replacement = PackedInt4Linear(*args) if isinstance(module, nn.Linear) else PackedInt4Embedding(*args)
        parent_path, _, attribute = name.rpartition(".")
        if not parent_path:
            raise TypeError("cannot replace a root-level quantized module")
        replacements.append((parent_path, attribute, replacement))
        if isinstance(module, nn.Linear):
            linear_count += 1
        else:
            embedding_count += 1

    if linear_count < 1 or embedding_count != 2:
        raise ValueError("BERT model did not expose the expected quantizable weights")
    # Quantize every selected tensor before mutating the model so invalid data
    # cannot leave a partially converted model behind.
    for parent_path, attribute, replacement in replacements:
        setattr(model.get_submodule(parent_path), attribute, replacement)
    return {"linear": linear_count, "embedding": embedding_count}


def _timed_first_call(operation):
    torch.cuda.synchronize()
    started = time.perf_counter()
    operation()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--dataset", choices=("stsb-validation", "sickr-test", "sts13-unseen"),
                        default="stsb-validation")
    parser.add_argument("--sts13-audit", default="reports/research_sts13_overlap_audit.json")
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--shapes", nargs="+", default=["1x16", "4x32", "8x64"])
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--text-repeats", type=int, default=25)
    parser.add_argument("--quality-batch", type=int, default=32)
    parser.add_argument("--quality-draws", type=int, default=1000)
    parser.add_argument("--quality-margin", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--max-gpu-utilization", type=int, default=20)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    if (args.group_size < 2 or args.group_size % 2 or args.repeats < 3
            or args.text_repeats < 3 or args.quality_batch < 1
            or args.quality_draws < 100 or args.quality_margin < 0
            or args.min_free_mb < 0 or not 0 <= args.max_gpu_utilization <= 100):
        parser.error("invalid group size, repeat count, quality setting, or GPU gate")
    shapes = [parse_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes):
        parser.error("duplicate shape")
    if max(sequence for _, sequence in shapes) > 512:
        parser.error("sequence length exceeds the model's 512-position table")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    utilization = check_idle_gpu(args.max_gpu_utilization)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")
    check_no_known_game()

    snapshot = Path(snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        local_files_only=True,
    ))
    weight_file = snapshot / "model.safetensors"
    if not weight_file.is_file():
        parser.error("pinned local model snapshot must contain model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), use_fast=True, local_files_only=True)
    source_model = AutoModel.from_pretrained(
        str(snapshot), local_files_only=True, attn_implementation="eager").eval()
    config = source_model.config
    if (config.model_type != "bert" or config.position_embedding_type != "absolute"
            or config.hidden_size > 1024):
        parser.error("model is not supported by the experimental fused BERT embedding kernel")
    sentence_metadata = validate_sentence_transformer_metadata(
        snapshot, config.hidden_size, config.max_position_embeddings)

    quantized = deepcopy(source_model)
    conversion_started = time.perf_counter()
    inventory = quantize_bert_model(quantized, args.group_size)
    conversion_seconds = time.perf_counter() - conversion_started
    quantized.eval()
    fused = deepcopy(quantized).eval()
    adapter = replace_full_embeddings(fused)
    fp16 = deepcopy(source_model).half().eval()

    host_models = {
        "openquant": quantized,
        "fused_full_embeddings": fused,
        "fp16": fp16,
        "fp32": source_model,
    }
    models, model_cuda_allocation_delta_bytes = move_models_to_cuda_with_memory(host_models)
    storage = {name: tensor_bytes(model) for name, model in models.items()}
    torch.cuda.reset_peak_memory_stats()
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()

    dataset_audit = None
    dataset_audit_sha256 = None
    if args.dataset == "stsb-validation":
        dataset_id, dataset_revision, dataset_split = (
            "sentence-transformers/stsb", STSB_REVISION, "validation")
        dataset = load_dataset(dataset_id, revision=dataset_revision, split=dataset_split)
    elif args.dataset == "sickr-test":
        dataset_id, dataset_revision, dataset_split = (
            "mteb/sickr-sts", SICKR_REVISION, "test")
        dataset = load_dataset(dataset_id, revision=dataset_revision, split=dataset_split)
    else:
        dataset_full, selected_indices, dataset_audit = load_sts13_heldout()
        dataset_audit_sha256 = validate_sts13_audit(args.sts13_audit, dataset_audit)
        dataset_id, dataset_revision, dataset_split = (
            dataset_audit["dataset"], dataset_audit["revision"],
            dataset_audit["split"] + " (exact-overlap filtered)")
        dataset = dataset_full.select(selected_indices)
    timing_indices = sorted(random.Random(args.seed).sample(
        range(len(dataset)), max(batch for batch, _ in shapes)))
    timing_texts = [dataset[index]["sentence1"] for index in timing_indices]

    results = []
    for shape_index, (batch, sequence) in enumerate(shapes):
        check_no_known_game()
        tokens = tokenize_shape(tokenizer, timing_texts, batch, sequence, "cuda")
        word_vocab = models["fused_full_embeddings"].embeddings.base.word_embeddings.num_embeddings
        if int(tokens["input_ids"].min().item()) < 0 or int(tokens["input_ids"].max().item()) >= word_vocab:
            raise ValueError("tokenizer produced an invalid word ID")
        if sequence > sentence_metadata["max_seq_length"]:
            raise ValueError("sequence length exceeds Sentence-Transformers max_seq_length")

        operations = {
            name: (lambda model=model: encode_sentences(model, tokens))
            for name, model in models.items()
        }
        first_call_ms = {name: _timed_first_call(operation)
                         for name, operation in operations.items()}

        with torch.inference_mode():
            baseline_stage = models["openquant"].embeddings(**{
                key: value for key, value in tokens.items()
                if key in ("input_ids", "token_type_ids")})
            fused_stage = models["fused_full_embeddings"].embeddings(**{
                key: value for key, value in tokens.items()
                if key in ("input_ids", "token_type_ids")})
            torch.cuda.synchronize()
            torch.testing.assert_close(fused_stage, baseline_stage, rtol=0, atol=1e-4)
            embeddings = {name: encode_sentences(model, tokens) for name, model in models.items()}
        for name, value in embeddings.items():
            if not torch.isfinite(value).all():
                raise RuntimeError(f"{name} produced nonfinite sentence embeddings")
        sentence_error = (embeddings["fused_full_embeddings"].float()
                          - embeddings["openquant"].float()).abs()
        cosine = torch.nn.functional.cosine_similarity(
            embeddings["fused_full_embeddings"].float(),
            embeddings["openquant"].float(), dim=1)

        stage_operations = {
            name: embedding_stage_operation(models[name], tokens)
            for name in ("openquant", "fused_full_embeddings")
        }
        stage_eager_values = eager_measure(
            stage_operations, args.repeats, args.seed + 100 + shape_index)
        stage_eager = {
            name: {"median_ms": statistics.median(values),
                   "median_bootstrap_95pct_ms": median_interval(
                       values, args.seed + 200 + shape_index),
                   "samples_ms": values}
            for name, values in stage_eager_values.items()
        }
        stage_eager_delta = paired_delta_stats(
            stage_eager_values["openquant"],
            stage_eager_values["fused_full_embeddings"],
            args.seed + 300 + shape_index)
        stage_references = {
            "openquant": baseline_stage,
            "fused_full_embeddings": fused_stage,
        }
        stage_captures = {
            name: capture_embedding_stage_graph(
                stage_operations[name], stage_references[name],
                args.min_free_mb * 1024 * 1024)
            for name in stage_operations
        }
        stage_graph = graph_measure_interleaved(
            stage_captures, args.repeats, args.seed + 400 + shape_index)
        stage_graph_delta = (
            paired_delta_stats(
                stage_graph["openquant"]["samples_ms"],
                stage_graph["fused_full_embeddings"]["samples_ms"],
                args.seed + 500 + shape_index)
            if stage_graph["openquant"].get("status") == "captured"
            and stage_graph["fused_full_embeddings"].get("status") == "captured"
            else None
        )
        del stage_captures
        torch.cuda.synchronize()

        eager = eager_measure(operations, args.repeats, args.seed + shape_index)
        captures = {
            name: capture_graph(model, tokens, args.min_free_mb * 1024 * 1024)
            for name, model in models.items()
        }
        graph = graph_measure_interleaved(captures, args.repeats, args.seed + shape_index)
        graph_delta = {
            name: paired_delta_stats(
                graph["openquant"]["samples_ms"], graph[name]["samples_ms"],
                args.seed + shape_index)
            for name in ("fused_full_embeddings", "fp16", "fp32")
            if graph["openquant"].get("status") == "captured"
            and graph[name].get("status") == "captured"
        }
        text_requests = interleaved_text_request_measure(
            models, tokenizer, timing_texts[:batch], sequence,
            args.text_repeats, args.seed + shape_index)
        text_delta = {
            name: paired_delta_stats(
                text_requests["openquant"]["samples_ms"], text_requests[name]["samples_ms"],
                args.seed + shape_index)
            for name in ("fused_full_embeddings", "fp16", "fp32")
        }
        changed_replay = validate_changed_token_graph(
            models["fused_full_embeddings"], tokens, word_vocab)
        results.append({
            "shape": [batch, sequence],
            "stage_output_max_abs_error_vs_openquant": float((fused_stage.float() - baseline_stage.float()).abs().max().item()),
            "sentence_output_max_abs_error_vs_openquant": float(sentence_error.max().item()),
            "sentence_output_mean_abs_error": float(sentence_error.mean().item()),
            "sentence_output_cosine_similarity_min": float(cosine.min().item()),
            "embedding_stage_eager_cuda_event": stage_eager,
            "embedding_stage_eager_delta_vs_openquant": stage_eager_delta,
            "embedding_stage_cuda_graph": stage_graph,
            "embedding_stage_graph_delta_vs_openquant": stage_graph_delta,
            "first_call_wall_ms_including_compile_if_needed": first_call_ms,
            "eager_cuda_event": {
                name: {"median_ms": statistics.median(values),
                       "median_bootstrap_95pct_ms": median_interval(values, args.seed),
                       "samples_ms": values}
                for name, values in eager.items()},
            "cuda_graph": graph,
            "graph_delta_vs_openquant": graph_delta,
            "text_to_ready_embedding_wall": {
                "results": text_requests,
                "paired_delta_vs_openquant": text_delta},
            "changed_token_graph_replay": changed_replay,
        })
        del captures, embeddings
        print("completed", batch, "x", sequence, flush=True)

    quality_embeddings = {
        name: encode_dataset(
            models[name], tokenizer, dataset,
            sentence_metadata["max_seq_length"], args.quality_batch)
        for name in ("openquant", "fused_full_embeddings", "fp16", "fp32")
    }
    quality = quality_report(
        quality_embeddings["openquant"],
        quality_embeddings["fused_full_embeddings"],
        quality_embeddings["fp16"], quality_embeddings["fp32"],
        dataset, args.seed, args.quality_draws)
    quality["fp16_task_spearman"] = quality.pop("fp16_stsb_spearman")
    quality["fp32_task_spearman"] = quality.pop("fp32_stsb_spearman")
    del quality_embeddings
    torch.cuda.synchronize()
    check_no_known_game()

    report = {
        "status": "experimental_cross_model_fused_packed_bert_embeddings",
        "meaning": "cross-model research replication; not a deployment or novelty claim",
        "model_id": args.model_id,
        "model_revision": args.revision,
        "model_weight_sha256": sha256_file(weight_file),
        "model_config": {
            "model_type": config.model_type,
            "hidden_size": config.hidden_size,
            "layers": config.num_hidden_layers,
            "attention_heads": config.num_attention_heads,
            "max_positions": config.max_position_embeddings,
            "sentence_transformer_metadata": sentence_metadata,
            "evaluation_similarity": "cosine; pooled-vector normalization does not change pair cosine scores",
        },
        "quantization": {
            "group_size": args.group_size,
            "inventory": inventory,
            "cpu_in_memory_conversion_seconds": conversion_seconds,
            "model_tensor_storage_bytes": storage,
            "model_cuda_allocation_delta_bytes": model_cuda_allocation_delta_bytes,
        },
        "dataset": dataset_id,
        "dataset_split": dataset_split,
        "dataset_revision": dataset_revision,
        "dataset_fingerprint": dataset._fingerprint,
        "dataset_overlap_audit": dataset_audit,
        "dataset_overlap_audit_sha256": dataset_audit_sha256,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "transformers": __import__("transformers").__version__,
        "seed": args.seed,
        "timing_sample_indices": timing_indices,
        "preflight_gpu_utilization_samples": utilization,
        "free_bytes_before_run": free_bytes,
        "total_bytes": total_bytes,
        "peak_allocated_vram_all_variants_bytes": torch.cuda.max_memory_allocated(),
        "quality_noninferiority_margin": args.quality_margin,
        "quality": quality,
        "results": results,
        "screen": screen(results, quality, args.quality_margin),
        "limitations": (
            "OpenQuant INT4 is constructed in memory from the pinned FP32 model; "
            "this is not a checkpoint-load benchmark. All variants are resident together, "
            "so peak VRAM is combined. CUDA Graph results are replay-only; text request "
            "timings include tokenization, transfers, encoder, synchronization, and CPU output."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Report:", output)
    print(json.dumps(report["screen"], indent=2))


if __name__ == "__main__":
    main()
