"""Parity tests for the native Rust `openquant` CLI.

These tests are skipped when the Rust binary has not been built. Build it with:

    cargo build --release --manifest-path rust/Cargo.toml

Set OPENQUANT_RUST_BIN to test a binary from another path.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from openquant.checkpoint import pack_checkpoint, unpack_checkpoint


def rust_binary():
    override = os.environ.get("OPENQUANT_RUST_BIN")
    if override:
        path = Path(override)
        return path if path.is_file() else None
    suffix = ".exe" if os.name == "nt" else ""
    root = Path(__file__).resolve().parents[1]
    for profile in ("release", "debug"):
        candidate = root / "rust" / "target" / profile / f"openquant{suffix}"
        if candidate.is_file():
            return candidate
    return None


@pytest.fixture
def sample(tmp_path):
    rng = np.random.default_rng(17)
    original = {
        "layer.weight": rng.normal(size=(16, 64)).astype(np.float32),
        "other.weight": rng.normal(size=(16, 64)).astype(np.float16),
        "layer.bias": np.ones(16, dtype=np.float32),
        "position_ids": np.arange(16, dtype=np.int64),
    }
    path = tmp_path / "source.safetensors"
    save_file(original, str(path))
    return path, original


def run_cli(binary, *args):
    completed = subprocess.run(
        [str(binary), *map(str, args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def test_rust_cli_pack_unpack_matches_python(sample, tmp_path):
    binary = rust_binary()
    if binary is None:
        pytest.skip("native Rust binary has not been built")

    source, original = sample
    python_packed = tmp_path / "python.safetensors"
    rust_packed = tmp_path / "rust.safetensors"

    py_stats = pack_checkpoint(
        source, python_packed, group_size=16, min_elements=1
    )
    rust_stats = run_cli(
        binary, "pack",
        "--input", source,
        "--output", rust_packed,
        "--group-size", "16",
        "--min-elements", "1",
    )
    assert rust_stats["quantized_tensors"] == py_stats["quantized_tensors"] == 2
    assert rust_stats["total_tensors"] == py_stats["total_tensors"] == 4
    assert rust_stats["original_bytes"] == py_stats["original_bytes"]
    assert rust_stats["quantization_backend"] == "rust"
    assert rust_stats["rust_rayon_threads"] >= 1

    py_manifest = json.loads(python_packed.with_suffix(".json").read_text())
    rs_manifest = json.loads(rust_packed.with_suffix(".json").read_text())
    for key in (
        "format", "source_filename", "source_sha256", "source_bytes",
        "quantized_count", "total_tensors", "entries",
    ):
        assert rs_manifest[key] == py_manifest[key]
    assert rs_manifest["quantization_backend"] == "rust-native-v1"

    py_archive = load_file(str(python_packed))
    rs_archive = load_file(str(rust_packed))
    assert set(py_archive) == set(rs_archive)
    for key in py_archive:
        np.testing.assert_array_equal(py_archive[key], rs_archive[key])

    # Python reads the Rust checkpoint and Rust reads the Python checkpoint.
    from_rust = tmp_path / "python_unpacked.safetensors"
    unpack_checkpoint(rust_packed, from_rust)
    from_python = tmp_path / "rust_unpacked.safetensors"
    rs_unpack = run_cli(
        binary, "unpack", "--input", python_packed, "--output", from_python
    )
    assert rs_unpack["restored_tensors"] == 4
    python_restored = load_file(str(from_rust))
    rust_restored = load_file(str(from_python))
    assert set(python_restored) == set(rust_restored) == set(original)
    for name in original:
        assert python_restored[name].dtype == original[name].dtype
        assert rust_restored[name].dtype == original[name].dtype
        np.testing.assert_array_equal(python_restored[name], rust_restored[name])

    inspected = run_cli(binary, "inspect", "--input", rust_packed, "--json")
    assert inspected["format"] == "openquant-int4-checkpoint-v1"
    assert inspected["quantized_count"] == 2
    assert inspected["archive_tensors"] == 6

    # Keep-raw support is mirrored between both backends.
    py_mixed = tmp_path / "python_mixed.safetensors"
    rs_mixed = tmp_path / "rust_mixed.safetensors"
    pack_checkpoint(
        source, py_mixed, group_size=16, min_elements=1,
        keep_raw_names={"layer.weight"},
    )
    run_cli(
        binary, "pack",
        "--input", source,
        "--output", rs_mixed,
        "--group-size", "16",
        "--min-elements", "1",
        "--keep-raw", "layer.weight",
    )
    py_mixed_manifest = json.loads(py_mixed.with_suffix(".json").read_text())
    rs_mixed_manifest = json.loads(rs_mixed.with_suffix(".json").read_text())
    assert rs_mixed_manifest["entries"] == py_mixed_manifest["entries"]
    assert rs_mixed_manifest["preserved_raw_names"] == ["layer.weight"]
    for key, array in load_file(str(py_mixed)).items():
        np.testing.assert_array_equal(array, load_file(str(rs_mixed))[key])


def test_rust_cli_rejects_unknown_keep_raw(sample, tmp_path):
    binary = rust_binary()
    if binary is None:
        pytest.skip("native Rust binary has not been built")
    source, _ = sample
    completed = subprocess.run(
        [
            str(binary), "pack",
            "--input", str(source),
            "--output", str(tmp_path / "bad.safetensors"),
            "--keep-raw", "missing.weight",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "unknown tensors" in completed.stderr
    assert not (tmp_path / "bad.safetensors").exists()
