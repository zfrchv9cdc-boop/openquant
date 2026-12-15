"""Cross-language parity check for the native Rust checkpoint toolchain.

Usage (from the OpenQuant repository root, with the inference/test venv active):

    python rust/tests/python_parity.py --model models/minilm/model.safetensors

The script packs a real checkpoint with both the Python/NumPy reference and the
release Rust binary, checks every archive tensor for exact equality, then
unpacks in both directions and checks that the restored model tensors match.
Set OPENQUANT_RUST_BIN to override the binary path.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openquant.checkpoint import (  # noqa: E402
    FORMAT,
    pack_checkpoint,
    unpack_checkpoint,
)
from safetensors.numpy import load_file  # noqa: E402


def default_binary() -> Path:
    env = os.environ.get("OPENQUANT_RUST_BIN")
    if env:
        return Path(env)
    suffix = ".exe" if os.name == "nt" else ""
    return REPO_ROOT / "rust" / "target" / "release" / f"openquant{suffix}"


def run_rust(binary: Path, *args: str) -> dict:
    completed = subprocess.run(
        [str(binary), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def compare_manifests(python_manifest: dict, rust_manifest: dict) -> None:
    assert rust_manifest["format"] == FORMAT
    assert rust_manifest.get("quantization_backend") == "rust-native-v1"
    for key in ("source_filename", "source_sha256", "source_bytes",
                "quantized_count", "total_tensors", "entries",
                "preserved_raw_names"):
        assert python_manifest.get(key) == rust_manifest.get(key), (
            f"manifest field {key!r} differs between Python and Rust"
        )


def compare_archives(python_path: Path, rust_path: Path) -> int:
    python_archive = load_file(str(python_path))
    rust_archive = load_file(str(rust_path))
    assert set(python_archive) == set(rust_archive)
    for key in sorted(python_archive):
        left = python_archive[key]
        right = rust_archive[key]
        assert left.dtype == right.dtype, f"dtype mismatch for {key}"
        assert left.shape == right.shape, f"shape mismatch for {key}"
        np.testing.assert_array_equal(left, right, err_msg=f"tensor mismatch for {key}")
    return len(python_archive)


def compare_restored(left_path: Path, right_path: Path) -> int:
    left = load_file(str(left_path))
    right = load_file(str(right_path))
    assert set(left) == set(right)
    for name in sorted(left):
        assert left[name].dtype == right[name].dtype, f"dtype mismatch for {name}"
        assert left[name].shape == right[name].shape, f"shape mismatch for {name}"
        np.testing.assert_array_equal(left[name], right[name], err_msg=f"restored tensor mismatch for {name}")
    return len(left)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--min-elements", type=int, default=4096)
    parser.add_argument("--binary", type=Path, default=default_binary())
    parser.add_argument("--keep-workdir", type=Path, default=None)
    args = parser.parse_args()

    model = args.model.resolve()
    binary = args.binary.resolve()
    if not model.is_file():
        raise SystemExit(f"model checkpoint not found: {model}")
    if not binary.is_file():
        raise SystemExit(f"Rust binary not found: {binary} (run cargo build --release --manifest-path rust/Cargo.toml)")

    context = (
        tempfile.TemporaryDirectory(prefix="openquant_rust_parity_")
        if args.keep_workdir is None
        else None
    )
    workdir = Path(context.name) if context is not None else args.keep_workdir
    if context is None:
        workdir.mkdir(parents=True, exist_ok=True)
    try:
        py_packed = workdir / "python_packed.safetensors"
        rs_packed = workdir / "rust_packed.safetensors"

        py_stats = pack_checkpoint(
            model, py_packed, args.group_size, args.min_elements, backend="numpy"
        )
        rs_stats = run_rust(
            binary, "pack",
            "--input", str(model),
            "--output", str(rs_packed),
            "--group-size", str(args.group_size),
            "--min-elements", str(args.min_elements),
        )
        assert rs_stats["quantized_tensors"] == py_stats["quantized_tensors"]
        assert rs_stats["total_tensors"] == py_stats["total_tensors"]
        assert rs_stats["original_bytes"] == py_stats["original_bytes"]
        assert rs_stats["quantization_backend"] == "rust"

        py_manifest = json.loads(py_packed.with_suffix(".json").read_text(encoding="utf-8"))
        rs_manifest = json.loads(rs_packed.with_suffix(".json").read_text(encoding="utf-8"))
        compare_manifests(py_manifest, rs_manifest)
        archive_tensors = compare_archives(py_packed, rs_packed)

        # Python loads the Rust-produced checkpoint.
        py_from_rust = workdir / "python_unpacked_rust.safetensors"
        unpack_checkpoint(rs_packed, py_from_rust)
        # Rust loads the Python-produced checkpoint.
        rs_from_python = workdir / "rust_unpacked_python.safetensors"
        rs_unpack = run_rust(
            binary, "unpack", "--input", str(py_packed), "--output", str(rs_from_python)
        )
        model_tensors = compare_restored(py_from_rust, rs_from_python)
        restored_count = rs_unpack["restored_tensors"]

        # Rust can inspect the Python-packed checkpoint and both archives unpack
        # through the native implementation.
        inspect = run_rust(binary, "inspect", "--input", str(py_packed), "--json")
        assert inspect["quantized_count"] == py_stats["quantized_tensors"]
        rs_from_rust = workdir / "rust_unpacked_rust.safetensors"
        run_rust(
            binary, "unpack", "--input", str(rs_packed), "--output", str(rs_from_rust)
        )
        compare_restored(py_from_rust, rs_from_rust)

        # Mixed precision: preserve one eligible matrix raw in both backends.
        first_quantized = next(
            entry["name"] for entry in py_manifest["entries"]
            if entry["mode"] == "int4_groupwise"
        )
        py_mixed = workdir / "python_mixed.safetensors"
        rs_mixed = workdir / "rust_mixed.safetensors"
        pack_checkpoint(
            model, py_mixed, args.group_size, args.min_elements,
            backend="numpy", keep_raw_names={first_quantized},
        )
        run_rust(
            binary, "pack",
            "--input", str(model),
            "--output", str(rs_mixed),
            "--group-size", str(args.group_size),
            "--min-elements", str(args.min_elements),
            "--keep-raw", first_quantized,
        )
        compare_manifests(
            json.loads(py_mixed.with_suffix(".json").read_text(encoding="utf-8")),
            json.loads(rs_mixed.with_suffix(".json").read_text(encoding="utf-8")),
        )
        compare_archives(py_mixed, rs_mixed)

        print(json.dumps({
            "status": "PASS",
            "model": str(model),
            "group_size": args.group_size,
            "min_elements": args.min_elements,
            "quantized_tensors": py_stats["quantized_tensors"],
            "total_tensors": py_stats["total_tensors"],
            "archive_tensors_compared": archive_tensors,
            "restored_tensors_compared": model_tensors,
            "restored_count": restored_count,
            "raw_preserved_name": first_quantized,
            "python_stats": py_stats,
            "rust_stats": rs_stats,
            "distinct_tensors_including_raw": len(set(py_archive_keys(py_packed))),
        }, indent=2))
    finally:
        if context is not None:
            context.cleanup()
    return 0


def py_archive_keys(path: Path) -> list[str]:
    return list(load_file(str(path)).keys())


if __name__ == "__main__":
    raise SystemExit(main())
