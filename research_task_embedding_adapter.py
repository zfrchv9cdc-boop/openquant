"""Task-aware low-rank correction after quantized sentence embedding.

Research baseline only: train on pinned STS-B train labels, evaluate on
overlap-filtered STS-B validation and SICK-R test, and measure the deployed
adapter's added storage and latency. Low-rank adaptation is established work;
this script makes no originality or quality claim.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID,
    encode_sentences,
    load_fp32_reference,
    load_packed_model,
)
from research_bnb_baseline import (
    STSB_REVISION,
    component_correlation_deltas,
    pair_scores,
    tokenize_batches,
)
from research_bnb_full_encoder import encode_batches, sha256_file
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import median_interval, parse_shape, tokenize_shape
from research_packed_plan import tensor_bytes
from research_residual_sickr import SICKR_REVISION, filter_exact_calibration_overlap, sentence_components


def apply_adapter(embeddings, left, right, *, validate=True):
    """Apply and normalize x + (x @ right.T) @ left.T; factors are D×R and R×D."""
    if not all(isinstance(x, torch.Tensor) for x in (embeddings, left, right)):
        raise TypeError("embeddings and factors must be tensors")
    if embeddings.ndim != 2 or left.ndim != 2 or right.ndim != 2:
        raise ValueError("embeddings and factors must be matrices")
    if embeddings.shape[1] != left.shape[0] or right.shape[1] != embeddings.shape[1] or left.shape[1] != right.shape[0]:
        raise ValueError("low-rank factor dimensions do not match embedding width")
    if embeddings.device != left.device or embeddings.device != right.device:
        raise ValueError("embeddings and factors must share a device")
    if validate and not all(torch.isfinite(x).all().item() for x in (embeddings, left, right)):
        raise ValueError("embeddings and factors must be finite")
    x = embeddings.float()
    correction = (x.to(right.dtype) @ right.T).to(left.dtype) @ left.T
    result = F.normalize(x + correction.float(), p=2, dim=-1)
    if validate and not torch.isfinite(result).all().item():
        raise ValueError("adapted embeddings are nonfinite")
    return result


def train_adapter(student, teacher, labels, *, rank=8, steps=400, batch_size=512,
                  learning_rate=0.01, teacher_weight=0.05, correction_weight=0.01, seed=223):
    """Fit a low-rank normalized embedding transform using training-pair labels."""
    if student.ndim != 2 or teacher.shape != student.shape or student.shape[0] % 2:
        raise ValueError("student and teacher must be matching paired embedding matrices")
    count, width = student.shape[0] // 2, student.shape[1]
    if labels.shape != (count,) or not torch.isfinite(labels).all() or (labels < 0).any() or (labels > 1).any():
        raise ValueError("labels must be finite normalized scores, one per pair")
    if not 1 <= rank <= width or steps < 1 or batch_size < 1:
        raise ValueError("invalid rank, step count, or batch size")
    device = student.device
    generator = torch.Generator(device=device).manual_seed(seed)
    right = torch.nn.Parameter(torch.randn(rank, width, device=device) * 0.01)
    left = torch.nn.Parameter(torch.zeros(width, rank, device=device))
    optimizer = torch.optim.Adam((left, right), lr=learning_rate)
    student = F.normalize(student.detach().float(), dim=-1)
    teacher = F.normalize(teacher.detach().float(), dim=-1)
    labels = labels.detach().float().to(device)
    history = []
    for step in range(steps):
        ids = torch.randint(count, (min(batch_size, count),), device=device, generator=generator)
        first, second = student[2 * ids], student[2 * ids + 1]
        adapted_first = F.normalize(first + (first @ right.T) @ left.T, dim=-1)
        adapted_second = F.normalize(second + (second @ right.T) @ left.T, dim=-1)
        predicted = (adapted_first * adapted_second).sum(dim=-1)
        teacher_scores = (teacher[2 * ids] * teacher[2 * ids + 1]).sum(dim=-1)
        delta_first = (first @ right.T) @ left.T
        delta_second = (second @ right.T) @ left.T
        loss = (F.smooth_l1_loss(predicted, labels[ids])
                + teacher_weight * F.mse_loss(predicted, teacher_scores)
                + correction_weight * (delta_first.square().mean() + delta_second.square().mean()))
        if not torch.isfinite(loss):
            raise ValueError("adapter training produced a nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, steps // 4, steps // 2, 3 * steps // 4, steps - 1):
            history.append({"step": step + 1, "loss": float(loss.detach().item())})
    return left.detach().half().contiguous(), right.detach().half().contiguous(), history


def score_metrics(rows, embeddings):
    scores = pair_scores(embeddings)
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("invalid model scores")
    from scipy.stats import pearsonr, spearmanr
    return {
        "pair_count": len(rows),
        "pearson": float(pearsonr(labels, scores).statistic),
        "spearman": float(spearmanr(labels, scores).statistic),
        "score_mae_normalized": float(np.abs(scores - labels / 5.0).mean()),
    }


def _latency_ops(model, tokens, left, right):
    def base():
        return encode_sentences(model, tokens)
    def adapted():
        return apply_adapter(encode_sentences(model, tokens), left, right, validate=False)
    return {"openquant": base, "openquant_plus_adapter": adapted}


def measure_eager(operations, repeats, seed):
    rng = random.Random(seed)
    events = []
    with torch.inference_mode():
        for operation in operations.values():
            for _ in range(3):
                operation()
        torch.cuda.synchronize()
        for _ in range(repeats):
            names = list(operations)
            rng.shuffle(names)
            for name in names:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                operations[name]()
                end.record()
                events.append((name, start, end))
        torch.cuda.synchronize()
    values = {name: [] for name in operations}
    for name, start, end in events:
        values[name].append(float(start.elapsed_time(end)))
    return {name: {"median_ms": statistics.median(samples),
                   "median_bootstrap_95pct_ms": median_interval(samples, seed),
                   "samples_ms": samples}
            for name, samples in values.items()}


def capture(model, tokens, left, right, use_adapter, min_free_bytes):
    free, total = torch.cuda.mem_get_info()
    if free < min_free_bytes:
        return {"status": "skipped_low_free_memory", "free_bytes": int(free), "total_bytes": int(total)}
    with torch.inference_mode():
        static = {key: value.clone() for key, value in tokens.items()}
        fn = lambda: apply_adapter(encode_sentences(model, static), left, right, validate=False) if use_adapter else encode_sentences(model, static)
        expected = fn().detach().clone()
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fn()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    return {"status": "captured", "graph": graph, "output": output,
            "static_tokens": static, "free_bytes_before_capture": int(free),
            "replay_validation": {"status": "passed",
                                  "max_abs_error": float((output - expected).abs().max().item())}}


def measure_graph(captures, repeats, seed):
    rng = random.Random(seed)
    events = []
    with torch.inference_mode():
        for _ in range(repeats):
            names = list(captures)
            rng.shuffle(names)
            for name in names:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                captures[name]["graph"].replay()
                end.record()
                events.append((name, start, end))
        torch.cuda.synchronize()
    values = {name: [] for name in captures}
    for name, start, end in events:
        values[name].append(float(start.elapsed_time(end)))
    return {name: {"status": "captured", "median_ms": statistics.median(samples),
                   "median_bootstrap_95pct_ms": median_interval(samples, seed),
                   "samples_ms": samples,
                   "replay_validation": captures[name]["replay_validation"]}
            for name, samples in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--archive", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--teacher-weight", type=float, default=0.05)
    parser.add_argument("--correction-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=223)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--shapes", nargs="+", default=["1x16", "4x32", "8x64"])
    args = parser.parse_args()
    out = Path(args.output)
    adapter_path = out.with_suffix(".safetensors")
    if out.exists() or adapter_path.exists():
        parser.error("report or adapter file already exists")
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    if args.rank < 1 or args.steps < 1 or args.batch_size < 1 or args.draws < 1 or args.repeats < 2 or args.min_free_mb < 0:
        parser.error("invalid rank, training, bootstrap, repeat or memory setting")
    if any(not math.isfinite(value) or value < 0 for value in (args.learning_rate, args.teacher_weight, args.correction_weight)):
        parser.error("training weights must be finite and nonnegative")
    shapes = [parse_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes):
        parser.error("duplicate benchmark shapes")
    try:
        utilization = check_idle_gpu(20)
    except (RuntimeError, subprocess.SubprocessError, OSError) as error:
        parser.error(str(error))
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    source, archive = Path(args.source), Path(args.archive)
    source_hash = sha256_file(source)
    train = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    validation = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="validation")
    sickr = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    quantized, counts = load_packed_model(archive)
    if counts != {"linear": 37, "embedding": 2}:
        raise ValueError("unexpected packed MiniLM checkpoint inventory")
    reference = load_fp32_reference(source).cuda().eval()
    quantized = quantized.cuda().eval()

    train_rows = list(train)
    val_rows, val_overlap = filter_exact_calibration_overlap(train_rows, list(validation))
    sick_rows, sick_overlap = filter_exact_calibration_overlap(train_rows, list(sickr))
    if len(val_rows) < 3 or len(sick_rows) < 3:
        raise ValueError("too few non-overlapping evaluation pairs")
    train_batches = tokenize_batches(tokenizer, train_rows, 32, 64)
    train_student = encode_batches(quantized, train_batches)
    train_teacher = encode_batches(reference, train_batches)
    labels = torch.tensor([float(row["score"]) / 5.0 for row in train_rows], device="cuda")
    left, right, loss_history = train_adapter(
        train_student.cuda(), train_teacher.cuda(), labels,
        rank=args.rank, steps=args.steps, batch_size=args.batch_size,
        learning_rate=args.learning_rate, teacher_weight=args.teacher_weight,
        correction_weight=args.correction_weight, seed=args.seed,
    )
    adapter_bytes = left.numel() * left.element_size() + right.numel() * right.element_size()
    if adapter_bytes > 2 * args.rank * 384 * 2:
        raise ValueError("adapter storage exceeds its declared rank/width allocation")

    val_batches = tokenize_batches(tokenizer, val_rows, 32, 64)
    sick_batches = tokenize_batches(tokenizer, sick_rows, 32, 64)
    eval_results = {}
    for split, rows, batches in (("stsb_validation", val_rows, val_batches),
                                ("sickr_test", sick_rows, sick_batches)):
        check_no_known_game()
        base = encode_batches(quantized, batches)
        fp32 = encode_batches(reference, batches)
        adapted = apply_adapter(base.cuda(), left.cuda(), right.cuda()).cpu()
        eval_results[split] = {
            "overlap_pairs_removed": val_overlap if split == "stsb_validation" else sick_overlap,
            "fp32": score_metrics(rows, fp32),
            "openquant": score_metrics(rows, base),
            "openquant_plus_adapter": score_metrics(rows, adapted),
            "adapter_minus_openquant_task_delta": component_correlation_deltas(
                [float(row["score"]) for row in rows], pair_scores(base), pair_scores(adapted),
                sentence_components(rows), seed=args.seed, draws=args.draws),
        }

    openquant_storage = tensor_bytes(quantized)
    model_storage = {"openquant": openquant_storage,
                     "openquant_plus_adapter": openquant_storage + adapter_bytes}
    latency = []
    texts = [row["sentence1"] for row in val_rows[:max(batch for batch, _ in shapes)]]
    for index, shape in enumerate(shapes):
        batch, sequence = shape
        tokens = tokenize_shape(tokenizer, texts, batch, sequence, "cuda")
        operations = _latency_ops(quantized, tokens, left.cuda(), right.cuda())
        eager = measure_eager(operations, args.repeats, args.seed + index)
        captures = {
            "openquant": capture(quantized, tokens, left.cuda(), right.cuda(), False, args.min_free_mb * 1024 * 1024),
            "openquant_plus_adapter": capture(quantized, tokens, left.cuda(), right.cuda(), True, args.min_free_mb * 1024 * 1024),
        }
        if any(item.get("status") != "captured" for item in captures.values()):
            graph = {name: {k: v for k, v in item.items() if k not in ("graph", "output", "static_tokens")}
                     for name, item in captures.items()}
        else:
            graph = measure_graph(captures, args.repeats, args.seed + index)
        latency.append({"shape": list(shape), "eager": eager, "cuda_graph": graph})
        print("completed latency shape", batch, sequence, flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": MODEL_ID, "rank": str(args.rank), "seed": str(args.seed),
            "training_dataset": "STS-B train", "adapter": "normalized x + (x @ right.T) @ left.T"}
    save_file({"left": left.cpu(), "right": right.cpu()}, str(adapter_path), metadata=meta)
    report = {
        "status": "experimental_task_aware_embedding_adapter",
        "prior_art_assessment": "Low-rank adaptation and task-trained embedding compression are established; this experiment makes no novelty claim.",
        "model": MODEL_ID,
        "source_sha256": source_hash,
        "archive_sha256": sha256_file(archive),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "datasets": {"stsb_revision": STSB_REVISION, "sickr_revision": SICKR_REVISION,
                     "train_fingerprint": train._fingerprint,
                     "validation_fingerprint": validation._fingerprint,
                     "sickr_fingerprint": sickr._fingerprint},
        "train_pairs": len(train_rows),
        "validation_pairs_after_exact_overlap_filter": len(val_rows),
        "sickr_test_pairs_after_exact_overlap_filter": len(sick_rows),
        "overlap_pairs_removed": {"stsb_validation": val_overlap, "sickr_test": sick_overlap},
        "seed": args.seed,
        "rank": args.rank,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "teacher_weight": args.teacher_weight,
        "correction_weight": args.correction_weight,
        "loss_history": loss_history,
        "adapter_safetensors": str(adapter_path),
        "adapter_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        "adapter_storage_bytes": int(adapter_bytes),
        "model_tensor_storage_bytes": model_storage,
        "preflight_gpu_utilization_percent": utilization,
        "preflight_free_total_bytes": [int(free_bytes), int(total_bytes)],
        "quality": eval_results,
        "latency": latency,
        "limitations": "Single model and adapter seed. STS-B train labels supervise the adapter. Exact sentence overlap is removed from both evaluations; paraphrase leakage may remain. SICK-R is an external task audit but not independent model validation. The adapter adds per-output projection work; no quality or latency gain is assumed.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({name: value["openquant_plus_adapter"] for name, value in eval_results.items()}, indent=2))
    print("Report:", out)


if __name__ == "__main__":
    main()
