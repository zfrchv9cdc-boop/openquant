"""Compare Rust and NumPy residual packers on real MiniLM checkpoint weights."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from openquant.research_sparse_residual import pack_sparse_residual
from openquant.rust_groupwise import default_library_path
from openquant.rust_sparse_residual import RustSparseResidualPacker


DEFAULT_LAYERS = [f"encoder.layer.{i}.intermediate.dense.weight" for i in (0, 2, 4, 5)]


def pack_all(weights, importance, packer):
    started = time.perf_counter()
    outputs = [packer(weight, importance=importance[name])
               for name, weight in weights.items()]
    elapsed = time.perf_counter() - started
    total_bytes = sum(output.selected_bytes for output in outputs)
    return elapsed, total_bytes, outputs


def median_interval(values, seed, draws=20000):
    rng = random.Random(seed)
    samples = sorted(
        statistics.median(rng.choice(values) for _ in values)
        for _ in range(draws)
    )
    return [samples[int(draws * 0.025)], samples[min(draws - 1, int(draws * 0.975))]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--library", default=str(default_library_path()))
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.repeats < 5 or len(set(args.layers)) != len(args.layers):
        parser.error("use at least five repeats and unique layer names")
    output_path = Path(args.output)
    if output_path.exists():
        parser.error("output exists; choose a new report path")
    source = Path(args.source)
    if not source.is_file():
        parser.error(f"checkpoint does not exist: {source}")
    checkpoint = load_file(str(source))
    missing = [name for name in args.layers if name not in checkpoint]
    if missing:
        parser.error("checkpoint lacks selected layers: " + ", ".join(missing))
    weights = {
        name: np.ascontiguousarray(checkpoint[name], dtype=np.float32)
        for name in args.layers
    }
    # A deterministic, nonuniform importance vector exercises weighted ranking.
    # The real-model task benchmark supplies calibrated importance separately.
    importance = {
        name: np.ascontiguousarray(
            0.5 + np.abs(np.sin(np.arange(weight.shape[1], dtype=np.float32) * 0.017)),
            dtype=np.float32,
        )
        for name, weight in weights.items()
    }
    native = RustSparseResidualPacker(args.library)

    for name, weight in weights.items():
        reference = pack_sparse_residual(weight, importance=importance[name])
        actual = native.pack(weight, importance=importance[name])
        if (not np.array_equal(reference.quantized.data, actual.quantized.data)
                or not np.array_equal(reference.quantized.scales, actual.quantized.scales)
                or not np.array_equal(reference.indices, actual.indices)
                or not np.array_equal(reference.values, actual.values)):
            raise AssertionError(f"Rust output differs from NumPy for {name}")

    # Warm both implementations before paired, alternating full-layer trials.
    pack_all(weights, importance, lambda w, importance: pack_sparse_residual(
        w, importance=importance))
    pack_all(weights, importance, lambda w, importance: native.pack(
        w, importance=importance))
    python_seconds, rust_seconds = [], []
    rng = random.Random(args.seed)
    for _ in range(args.repeats):
        order = ["numpy", "rust"]
        rng.shuffle(order)
        for backend in order:
            if backend == "numpy":
                elapsed, bytes_written, _ = pack_all(
                    weights, importance,
                    lambda w, importance: pack_sparse_residual(w, importance=importance),
                )
                python_seconds.append(elapsed)
            else:
                elapsed, bytes_written, _ = pack_all(
                    weights, importance, lambda w, importance: native.pack(
                        w, importance=importance),
                )
                rust_seconds.append(elapsed)
        if bytes_written <= 0:
            raise AssertionError("packer reported empty output")

    paired_speedups = [python / rust for python, rust in zip(python_seconds, rust_seconds)]
    report = {
        "status": "experimental_native_residual_packing_comparison",
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "layer_names": args.layers,
        "layer_shapes": {name: list(weight.shape) for name, weight in weights.items()},
        "parameter_count": int(sum(weight.size for weight in weights.values())),
        "importance_profile": "deterministic nonuniform synthetic profile; real activation calibration not included",
        "importance_seed": None,
        "group32_baseline": 32,
        "group64_candidate": 64,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "rust_library": str(Path(args.library).resolve()),
        "rust_thread_count": int(native.library.oq_rayon_thread_count()),
        "repeats": args.repeats,
        "seed": args.seed,
        "selected_storage_bytes": int(pack_all(
            weights, importance, lambda w, importance: native.pack(
                w, importance=importance),
        )[1]),
        "median_numpy_pack_seconds": statistics.median(python_seconds),
        "median_rust_pack_seconds": statistics.median(rust_seconds),
        "median_paired_speedup": statistics.median(paired_speedups),
        "paired_speedup_median_bootstrap_95pct": median_interval(
            paired_speedups, args.seed + 1,
        ),
        "paired_numpy_seconds": python_seconds,
        "paired_rust_seconds": rust_seconds,
        "exact_packed_bytes_scales_indices_and_fp16_residual_parity": True,
        "limitations": [
            "This measures offline CPU packing only, not GPU inference latency.",
            "The weights come from MiniLM, but the importance profile is deterministic and synthetic.",
            "Checkpoint I/O, calibration, Python process startup, and shared-library load time are excluded.",
            "The native packer is optional and does not change the stable model execution path.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "layer_shapes", "parameter_count", "selected_storage_bytes",
        "median_numpy_pack_seconds", "median_rust_pack_seconds",
        "median_paired_speedup", "paired_speedup_median_bootstrap_95pct",
        "exact_packed_bytes_scales_indices_and_fp16_residual_parity",
    )}, indent=2))
    print("Report:", output_path)


if __name__ == "__main__":
    main()
