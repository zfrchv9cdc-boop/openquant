"""Compare an isolated Rust CPU packer with OpenQuant's NumPy reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
from safetensors.numpy import load_file

from openquant.groupwise import quantize_int4_groupwise
from openquant.rust_groupwise import RustGroupwiseQuantizer


def eligible_tensors(source, min_elements):
    tensors = load_file(str(source))
    return [(name, np.asarray(value, dtype=np.float32, order="C"))
            for name, value in sorted(tensors.items())
            if value.ndim == 2 and value.size >= min_elements
            and value.dtype in (np.float16, np.float32)]


def full_pass(tensors, method, rust, group_size):
    started = time.perf_counter()
    output_bytes = 0
    for _, values in tensors:
        result = (quantize_int4_groupwise(values, group_size) if method == "numpy"
                  else rust.quantize(values, group_size))
        output_bytes += result.data.nbytes + result.scales.nbytes
    return time.perf_counter() - started, output_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--library", default=(
        "research/rust_groupwise/target/release/openquant_rust_groupwise.dll"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--min-elements", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.group_size < 2 or args.group_size % 2 or args.min_elements < 1 or args.repeats < 3:
        parser.error("group size must be even >= 2, min-elements positive, and repeats >= 3")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    source = Path(args.source)
    rust = RustGroupwiseQuantizer(args.library)
    tensors = eligible_tensors(source, args.min_elements)
    if not tensors:
        parser.error("source has no eligible 2D tensors")

    byte_count = 0
    for name, values in tensors:
        expected = quantize_int4_groupwise(values, args.group_size)
        actual = rust.quantize(values, args.group_size)
        if (expected.shape != actual.shape or expected.group_size != actual.group_size
                or not np.array_equal(expected.data, actual.data)
                or not np.array_equal(expected.scales, actual.scales)):
            raise AssertionError(f"Rust output differs from NumPy for {name}")
        byte_count += expected.data.nbytes + expected.scales.nbytes

    # Warm each implementation and Rayon before collecting paired full-model passes.
    full_pass(tensors, "numpy", rust, args.group_size)
    full_pass(tensors, "rust", rust, args.group_size)
    numpy_seconds, rust_seconds = [], []
    order = list(tensors)
    rng = random.Random(args.seed)
    for trial in range(args.repeats):
        rng.shuffle(order)
        first = "numpy" if trial % 2 == 0 else "rust"
        second = "rust" if first == "numpy" else "numpy"
        first_time, first_bytes = full_pass(order, first, rust, args.group_size)
        second_time, second_bytes = full_pass(order, second, rust, args.group_size)
        if first_bytes != byte_count or second_bytes != byte_count:
            raise AssertionError("implementations produced different packed storage sizes")
        (numpy_seconds if first == "numpy" else rust_seconds).append(first_time)
        (rust_seconds if second == "rust" else numpy_seconds).append(second_time)

    ratios = [r / n for r, n in zip(rust_seconds, numpy_seconds)]
    paired_speedups = [n / r for n, r in zip(numpy_seconds, rust_seconds)]
    bootstrap_rng = random.Random(args.seed + 1)
    bootstrap_medians = sorted(
        statistics.median(bootstrap_rng.choice(paired_speedups)
                          for _ in range(len(paired_speedups)))
        for _ in range(20000)
    )
    report = {
        "status": "experimental_cpu_packer_comparison",
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "eligible_tensor_count": len(tensors),
        "eligible_parameter_count": int(sum(value.size for _, value in tensors)),
        "eligible_tensor_names": [name for name, _ in tensors],
        "quantized_storage_bytes_including_scales": byte_count,
        "group_size": args.group_size,
        "min_elements": args.min_elements,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "rust_library": str(Path(args.library)),
        "rayon_thread_count": rust.rayon_thread_count,
        "repeats": args.repeats,
        "seed": args.seed,
        "numpy_full_model_pass_seconds": numpy_seconds,
        "rust_full_model_pass_seconds": rust_seconds,
        "median_numpy_seconds": statistics.median(numpy_seconds),
        "median_rust_seconds": statistics.median(rust_seconds),
        "rust_to_numpy_median_ratio": statistics.median(ratios),
        "rust_speedup": statistics.median(numpy_seconds) / statistics.median(rust_seconds),
        "paired_speedups_numpy_over_rust": paired_speedups,
        "paired_speedup_median_bootstrap_95pct": [
            bootstrap_medians[499], bootstrap_medians[19499]],
        "paired_bootstrap_seed": args.seed + 1,
        "paired_bootstrap_draws": len(bootstrap_medians),
        "exact_byte_and_scale_parity_all_eligible_tensors": True,
        "limitations": (
            "CPU quantization only; does not measure checkpoint serialization, end-to-end conversion, "
            "model inference, VRAM, task quality, or CUDA kernels. Each implementation was warmed. "
            "The Python reference uses vectorized NumPy native code, not Python scalar loops."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in (
        "eligible_tensor_count", "eligible_parameter_count", "quantized_storage_bytes_including_scales",
        "median_numpy_seconds", "median_rust_seconds", "rust_to_numpy_median_ratio", "rust_speedup",
        "paired_speedup_median_bootstrap_95pct",
        "exact_byte_and_scale_parity_all_eligible_tensors")}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
