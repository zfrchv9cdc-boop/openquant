"""Verify the opt-in Rust packer through checkpoint creation and GPU loading."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--reference-archive", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--rust-library", default=None)
    parser.add_argument("--output-dir", default="reports/rust_checkpoint_compare_20261207")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is required for the checkpoint load-equivalence check")
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("output directory already contains files; choose a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(args.source)
    numpy_path = output_dir / "minilm_numpy.safetensors"
    rust_path = output_dir / "minilm_rust.safetensors"
    report_path = output_dir / "comparison.json"

    timings = {}
    stats = {}
    for backend, output in (("numpy", numpy_path), ("rust", rust_path)):
        started = time.perf_counter()
        stats[backend] = pack_checkpoint(
            source, output, group_size=32, min_elements=4096,
            backend=backend, rust_library=args.rust_library)
        if backend == "numpy":
            stats[backend].pop("rust_rayon_threads", None)
        timings[backend] = time.perf_counter() - started

    numpy_archive = load_file(str(numpy_path))
    rust_archive = load_file(str(rust_path))
    if set(numpy_archive) != set(rust_archive):
        raise AssertionError("the two checkpoints contain different tensor keys")
    for name in numpy_archive:
        if not np.array_equal(numpy_archive[name], rust_archive[name]):
            raise AssertionError("checkpoint tensor differs: " + name)
    numpy_manifest, rust_manifest = load_manifest(numpy_path), load_manifest(rust_path)
    rust_manifest.pop("quantization_backend", None)
    if numpy_manifest != rust_manifest:
        raise AssertionError("checkpoint manifests differ beyond the backend marker")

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
        "status": "experimental_rust_checkpoint_end_to_end_equivalence",
        "source_sha256": sha256_file(source),
        "reference_archive_sha256": sha256_file(args.reference_archive),
        "numpy_archive_sha256": sha256_file(numpy_path),
        "rust_archive_sha256": sha256_file(rust_path),
        "numpy_manifest_sha256": sha256_file(numpy_path.with_suffix(".json")),
        "rust_manifest_sha256": sha256_file(rust_path.with_suffix(".json")),
        "numpy_archive_and_manifest_bytes": stats["numpy"]["packed_bytes_with_manifest"],
        "rust_archive_and_manifest_bytes": stats["rust"]["packed_bytes_with_manifest"],
        "full_checkpoint_pack_wall_seconds_single_run": timings,
        "single_run_rust_to_numpy_time_ratio": timings["rust"] / timings["numpy"],
        "quantized_tensors": stats["rust"]["quantized_tensors"],
        "rust_rayon_threads": stats["rust"]["rust_rayon_threads"],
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
            "End-to-end checkpoint timing is one run per backend and includes file hashing, "
            "loading and SafeTensors writing; do not treat this as an uncertainty-qualified speed claim. "
            "Repeated measurements in research_rust_groupwise.py isolate the CPU tensor packer and "
            "do not measure model inference speed. The Rust backend remains optional."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "numpy_archive_and_manifest_bytes", "rust_archive_and_manifest_bytes",
        "full_checkpoint_pack_wall_seconds_single_run", "single_run_rust_to_numpy_time_ratio",
        "quantized_tensors", "tensor_and_manifest_equivalence_except_backend_marker",
        "gpu_embedding_exact_match_to_existing_openquant_checkpoint")}, indent=2))
    print("Report:", report_path)


if __name__ == "__main__":
    main()
