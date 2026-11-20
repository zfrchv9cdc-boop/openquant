"""Execute an experimental plan with existing packed INT4 Linear layers on CUDA."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, encode_sentences, load_fp32_reference
from research_evaluate_plan import validate_plan, evaluate
from research_minilm_sensitivity import sampled_rows, get_embeddings, quality


def tensor_bytes(model):
    """Count unique tensor storages; excludes allocator overhead and workspaces."""
    seen = set()
    total = 0
    for value in list(model.parameters()) + list(model.buffers()):
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr())
        if key not in seen:
            total += storage.nbytes()
            seen.add(key)
    return total


@contextmanager
def packed_layers(model, rows, group):
    """Temporarily replace selected Linear modules, restoring on every exit."""
    originals = []
    try:
        for row in rows:
            if row["choice"] != "int4":
                continue
            name = row["layer"]
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if type(original) is not torch.nn.Linear:
                raise TypeError("expected a standard Linear layer: " + name)
            weights = original.weight.detach().float().cpu().numpy()
            q = quantize_int4_groupwise(weights, group)
            replacement = PackedInt4Linear(original, q.data, q.scales, q.shape, group).to(original.weight.device).eval()
            originals.append((parent, attr, original))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(originals):
            setattr(parent, attr, original)


def timed_inference(model, tokens, repeats):
    """GPU event timings of eager model plus pooling, excluding tokenization."""
    with torch.inference_mode():
        for _ in range(5):
            encode_sentences(model, tokens)
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            encode_sentences(model, tokens)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    times.sort()
    return {"median_ms": statistics.median(times), "min_ms": times[0], "max_ms": times[-1],
            "samples_ms": times, "repeats": repeats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="models/minilm/model.safetensors")
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--seed", type=int, default=63)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    if args.pairs < 3 or args.batch < 1 or args.repeats < 2:
        p.error("invalid pairs, batch, or repeats")
    if not torch.cuda.is_available():
        p.error("CUDA required")
    out = Path(args.output)
    if out.exists():
        p.error("output exists; select a new file")
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    layers = validate_plan(plan)
    measurements = json.loads(Path(plan["source_report"]).read_text(encoding="utf-8"))
    source = Path(args.source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != measurements["source_sha256"]:
        raise ValueError("checkpoint differs from calibration report")
    group, max_length = measurements["group_size"], measurements["max_length"]
    ds = load_dataset("sentence-transformers/stsb", split="validation")
    indices, rows = sampled_rows(ds, args.pairs, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    texts = [s for row in rows for s in (row["sentence1"], row["sentence2"])]
    tokens = tokenizer(texts[:args.batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    tokens = {k: v.cuda() for k, v in tokens.items()}
    torch.cuda.synchronize()
    ref = get_embeddings(model, tokenizer, rows, "cuda", args.batch, max_length)
    reference_bytes = tensor_bytes(model)
    baseline = timed_inference(model, tokens, args.repeats)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with packed_layers(model, layers, group):
        torch.cuda.synchronize()
        conversion_seconds = time.perf_counter() - started
        packed_bytes = tensor_bytes(model)
        # First call includes any compilation for this exact batch shape.
        started = time.perf_counter()
        with torch.inference_mode():
            encode_sentences(model, tokens)
        torch.cuda.synchronize()
        first_call_seconds = time.perf_counter() - started
        packed = get_embeddings(model, tokenizer, rows, "cuda", args.batch, max_length)
        timing = timed_inference(model, tokens, args.repeats)
        peak = torch.cuda.max_memory_allocated()
        metrics = evaluate(rows, ref, packed, args.seed)
    result = {"status": "experimental_packed_mixed_eager", "plan": args.plan,
        "checkpoint_sha256": sha, "dataset": "sentence-transformers/stsb", "split": "validation",
        "dataset_fingerprint": ds._fingerprint, "indices": indices, "seed": args.seed,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "batch": args.batch,
        "timing_token_shape": list(tokens["input_ids"].shape), "group_size": group,
        "fp32_model_unique_tensor_storage_bytes": reference_bytes,
        "mixed_model_unique_tensor_storage_bytes": packed_bytes,
        "peak_torch_allocated_bytes": peak, "conversion_seconds": conversion_seconds,
        "first_call_seconds": first_call_seconds, "reference_spearman": quality(rows, ref),
        "quality": metrics, "fp32_eager_gpu_timing": baseline, "mixed_eager_gpu_timing": timing,
        "caveat": "Experimental only. FP32 originals remain alive for restoration and contribute to peak allocation. Tokenization and host transfers are excluded from event timing. Shared GPU, WDDM, compilation cache, and dataset reuse can affect results. No mixed checkpoint or third-party comparison."}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: result[k] for k in ("fp32_model_unique_tensor_storage_bytes", "mixed_model_unique_tensor_storage_bytes", "peak_torch_allocated_bytes", "conversion_seconds", "first_call_seconds", "reference_spearman", "quality", "fp32_eager_gpu_timing", "mixed_eager_gpu_timing")}, indent=2))
    print("Report:", out)


if __name__ == "__main__":
    main()
