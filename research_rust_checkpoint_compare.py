"""Verify the opt-in Rust packer through checkpoint creation and GPU loading."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from safetensors.numpy import load_file

from openquant.checkpoint import pack_checkpoint
from openquant.inference_v07 import (
    MODEL_ID,
    encode_sentences,
    load_packed_model,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    return json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))


def assert_checkpoints_equivalent(numpy_path, rust_path):
    """Require identical stored tensors and manifests except the backend marker."""
    numpy_archive = load_file(str(numpy_path))
    rust_archive = load_file(str(rust_path))
    if set(numpy_archive) != set(rust_archive):
        raise AssertionError("the two checkpoints contain different tensor keys")
    for name in numpy_archive:
        if not np.array_equal(numpy_archive[name], rust_archive[name]):
            raise AssertionError("checkpoint tensor differs: " + name)
    numpy_manifest = load_manifest(numpy_path)
    rust_manifest = load_manifest(rust_path)
    rust_manifest.pop("quantization_backend", None)
    if numpy_manifest != rust_manifest:
        raise AssertionError("checkpoint manifests differ beyond the backend marker")


def paired_speedup_summary(numpy_seconds, rust_seconds, seed, draws=20000):
    """Summarize paired end-to-end speedups with a deterministic bootstrap CI."""
    if (len(numpy_seconds) != len(rust_seconds) or len(numpy_seconds) < 3
            or draws < 1000):
        raise ValueError("need at least three paired timings and 1000 bootstrap draws")
    if any(not np.isfinite(value) or value <= 0
           for value in [*numpy_seconds, *rust_seconds]):
        raise ValueError("timings must be finite and positive")
    speedups = [numpy / rust for numpy, rust in zip(numpy_seconds, rust_seconds)]
    rng = random.Random(seed)
    bootstrap_medians = sorted(
        statistics.median(rng.choice(speedups) for _ in speedups)
        for _ in range(draws)
    )
    return {
        "paired_speedups_numpy_over_rust": speedups,
        "median_paired_speedup": statistics.median(speedups),
        "median_numpy_seconds": statistics.median(numpy_seconds),
        "median_rust_seconds": statistics.median(rust_seconds),
        "paired_speedup_median_bootstrap_95pct": [
            bootstrap_medians[int((draws - 1) * 0.025)],
            bootstrap_medians[int((draws - 1) * 0.975)],
        ],
        "paired_bootstrap_seed": seed,
        "paired_bootstrap_draws": draws,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--reference-archive", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--rust-library", default=None)
    parser.add_argument("--output-dir", default="reports/rust_checkpoint_compare_20261208_repeated")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--repeats", type=int, default=7,
                        help="paired full-conversion timings; minimum 3")
    parser.add_argument("--seed", type=int, default=20261209,
                        help="seed for the paired bootstrap interval")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is required for the checkpoint load-equivalence check")
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("output directory already contains files; choose a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(args.source)
    report_path = output_dir / "comparison.json"

    # Warm both complete paths once, then alternate their order to reduce cold
    # filesystem and order effects. Timings include load, hashing, quantization,
    # and SafeTensors/manifest writes, not just the inner packing function.
    warmup_paths = {
        backend: output_dir / f"warmup_{backend}.safetensors"
        for backend in ("numpy", "rust")
    }
    warmup_stats = {}
    for backend in ("numpy", "rust"):
        warmup_stats[backend] = pack_checkpoint(
            source, warmup_paths[backend], group_size=32, min_elements=4096,
            backend=backend, rust_library=args.rust_library)
    assert_checkpoints_equivalent(warmup_paths["numpy"], warmup_paths["rust"])

    timings = {"numpy": [], "rust": []}
    stats = {"numpy": None, "rust": None}
    last_paths = {}
    for trial in range(args.repeats):
        order = ("numpy", "rust") if trial % 2 == 0 else ("rust", "numpy")
        current_paths = {}
        for backend in order:
            output = output_dir / f"{backend}_run_{trial + 1:02d}.safetensors"
            started = time.perf_counter()
            stats[backend] = pack_checkpoint(
                source, output, group_size=32, min_elements=4096,
                backend=backend, rust_library=args.rust_library)
            timings[backend].append(time.perf_counter() - started)
            current_paths[backend] = output
        assert_checkpoints_equivalent(current_paths["numpy"], current_paths["rust"])
        last_paths = current_paths

    speedup = paired_speedup_summary(
        timings["numpy"], timings["rust"], args.seed + 1)
    numpy_path, rust_path = last_paths["numpy"], last_paths["rust"]
    stats["rust"].pop("rust_rayon_threads", None)
    rust_threads = warmup_stats["rust"]["rust_rayon_threads"]

    reference_model, reference_counts = load_packed_model(args.reference_archive)
    rust_model, rust_counts = load_packed_model(rust_path)
    if reference_counts != rust_counts or rust_counts != {"linear": 37, "embedding": 2}:
        raise AssertionError(f"unexpected executable model inventory: {reference_counts}, {rust_counts}")
    dataset = load_dataset("sentence-transformers/stsb", split="validation")
    row = dataset[0]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokens = tokenizer([row["sentence1"], row["sentence2"]], padding=True,
                       truncation=True, max_length=64, return_tensors="pt")
    if args.device == "cuda":
        reference_model = reference_model.cuda()
        rust_model = rust_model.cuda()
        tokens = {key: value.cuda() for key, value in tokens.items()}
    reference_model.eval()
    rust_model.eval()
    with torch.inference_mode():
        reference_output = encode_sentences(reference_model, tokens)
        rust_output = encode_sentences(rust_model, tokens)
        torch.testing.assert_close(rust_output, reference_output, rtol=0, atol=0)
        maximum_absolute_difference = float((rust_output - reference_output).abs().max().item())
    if args.device == "cuda":
        torch.cuda.synchronize()

    report = {
        "status": "experimental_paired_rust_checkpoint_benchmark",
        "source_sha256": sha256_file(source),
        "reference_archive_sha256": sha256_file(args.reference_archive),
        "numpy_archive_sha256": sha256_file(numpy_path),
        "rust_archive_sha256": sha256_file(rust_path),
        "numpy_manifest_sha256": sha256_file(numpy_path.with_suffix(".json")),
        "rust_manifest_sha256": sha256_file(rust_path.with_suffix(".json")),
        "numpy_archive_and_manifest_bytes": stats["numpy"]["packed_bytes_with_manifest"],
        "rust_archive_and_manifest_bytes": stats["rust"]["packed_bytes_with_manifest"],
        "full_checkpoint_pack_wall_seconds": timings,
        **speedup,
        "backend_order": "alternated_numpy_first_then_rust_first",
        "warmup_passes_per_backend": 1,
        "warmup_output_bytes_with_manifest": {
            backend: warmup_stats[backend]["packed_bytes_with_manifest"]
            for backend in ("numpy", "rust")
        },
        "quantized_tensors": stats["rust"]["quantized_tensors"],
        "rust_rayon_threads": rust_threads,
        "tensor_and_manifest_equivalence_except_backend_marker": True,
        "loader_inventory": rust_counts,
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "gpu_embedding_exact_match_to_existing_openquant_checkpoint": True,
        "gpu_output_max_abs_difference": maximum_absolute_difference,
        "quality_metric": "Not rerun: the packed tensors are byte-identical to the NumPy checkpoint.",
        "limitations": (
            "The conversion benchmark includes source loading, hashing, quantization, and checkpoint writes, "
            "but does not measure model inference speed or prove a quality improvement. Exact tensor parity "
            "means the converted weights preserve the existing INT4 output behavior. The Rust backend "
            "remains optional because the native library must be built and distributed separately."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "numpy_archive_and_manifest_bytes", "rust_archive_and_manifest_bytes",
        "full_checkpoint_pack_wall_seconds", "median_numpy_seconds", "median_rust_seconds",
        "median_paired_speedup", "paired_speedup_median_bootstrap_95pct",
        "quantized_tensors", "tensor_and_manifest_equivalence_except_backend_marker",
        "gpu_embedding_exact_match_to_existing_openquant_checkpoint")}, indent=2))
    print("Report:", report_path)


if __name__ == "__main__":
    main()
