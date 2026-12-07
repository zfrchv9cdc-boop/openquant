import numpy as np
import pytest
import json
from safetensors.numpy import load_file, save_file

from openquant.checkpoint import pack_checkpoint, unpack_checkpoint
from openquant.rust_groupwise import default_library_path
import openquant.rust_groupwise as rust_groupwise


@pytest.fixture
def sample(tmp_path):
    rng = np.random.default_rng(17)
    original = {
        "layer.weight": rng.normal(size=(16, 64)).astype(np.float32),
        "other.weight": rng.normal(size=(16, 64)).astype(np.float16),
        "layer.bias": np.ones(16, dtype=np.float32),
    }
    path = tmp_path / "source.safetensors"
    save_file(original, str(path))
    return path, original


def test_round_trip(sample, tmp_path):
    source, original = sample
    packed = tmp_path / "packed.safetensors"
    restored = tmp_path / "restored.safetensors"

    stats = pack_checkpoint(
        source, packed, group_size=16, min_elements=1
    )
    assert set(stats) == {
        "quantized_tensors", "total_tensors", "original_bytes",
        "packed_bytes_with_manifest", "reduction_pct", "packed_file",
    }
    assert stats["quantized_tensors"] == 2
    assert packed.with_suffix(".json").exists()

    result = unpack_checkpoint(packed, restored)
    assert result["restored_tensors"] == 3

    actual = load_file(str(restored))
    assert set(actual) == set(original)

    for name, value in original.items():
        assert actual[name].shape == value.shape
        assert actual[name].dtype == value.dtype

        if name.endswith("bias"):
            np.testing.assert_array_equal(actual[name], value)
        else:
            a = actual[name].astype(np.float32)
            b = value.astype(np.float32)
            relative_error = np.linalg.norm(a - b) / np.linalg.norm(b)
            assert relative_error < 0.2


def test_pack_cannot_overwrite(sample, tmp_path):
    source, _ = sample
    target = tmp_path / "packed.safetensors"
    pack_checkpoint(source, target)

    with pytest.raises(FileExistsError):
        pack_checkpoint(source, target)


def test_invalid_group_size(sample, tmp_path):
    source, _ = sample

    with pytest.raises(ValueError):
        pack_checkpoint(
            source,
            tmp_path / "output.safetensors",
            group_size=3,
        )


def test_small_weights_remain_raw(sample, tmp_path):
    source, _ = sample
    packed = tmp_path / "packed.safetensors"
    restored = tmp_path / "restored.safetensors"

    result = pack_checkpoint(
        source, packed, min_elements=100000
    )
    assert result["quantized_tensors"] == 0

    unpack_checkpoint(packed, restored)

    original = load_file(str(source))
    actual = load_file(str(restored))

    for name, array in original.items():
        np.testing.assert_array_equal(actual[name], array)


def test_unknown_checkpoint_backend_is_rejected(sample, tmp_path):
    source, _ = sample
    with pytest.raises(ValueError, match="backend"):
        pack_checkpoint(source, tmp_path / "packed.safetensors", backend="cuda")


def test_rust_library_cannot_be_passed_to_numpy_backend(sample, tmp_path):
    source, _ = sample
    with pytest.raises(ValueError, match="only valid"):
        pack_checkpoint(source, tmp_path / "packed.safetensors",
                        backend="numpy", rust_library="unused.dll")


def test_auto_backend_falls_back_to_numpy_when_rust_is_unavailable(
        sample, tmp_path, monkeypatch):
    source, _ = sample
    output = tmp_path / "automatic.safetensors"
    monkeypatch.setattr(rust_groupwise, "default_library_path",
                        lambda: tmp_path / "missing-rust-library.dll")

    result = pack_checkpoint(source, output, group_size=16, min_elements=1,
                             backend="auto")

    assert result["quantization_backend"] == "numpy"
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert "quantization_backend" not in manifest
    with pytest.raises(FileNotFoundError):
        pack_checkpoint(source, tmp_path / "required-rust.safetensors",
                        group_size=16, min_elements=1, backend="auto",
                        rust_library=tmp_path / "missing-rust-library.dll")


def test_rust_checkpoint_roundtrip_matches_numpy_bytes(sample, tmp_path):
    library = default_library_path()
    if not library.is_file():
        pytest.skip("experimental Rust library has not been built")
    source, _ = sample
    numpy_path = tmp_path / "numpy.safetensors"
    rust_path = tmp_path / "rust.safetensors"
    auto_path = tmp_path / "auto.safetensors"
    pack_checkpoint(source, numpy_path, group_size=16, min_elements=1)
    result = pack_checkpoint(source, rust_path, group_size=16, min_elements=1,
                             backend="rust", rust_library=library)
    auto_result = pack_checkpoint(source, auto_path, group_size=16, min_elements=1,
                                  backend="auto")
    numpy_archive = load_file(str(numpy_path))
    rust_archive = load_file(str(rust_path))
    auto_archive = load_file(str(auto_path))
    assert set(numpy_archive) == set(rust_archive)
    assert set(numpy_archive) == set(auto_archive)
    for name in numpy_archive:
        np.testing.assert_array_equal(numpy_archive[name], rust_archive[name])
        np.testing.assert_array_equal(numpy_archive[name], auto_archive[name])
    assert result["quantization_backend"] == "rust"
    assert auto_result["quantization_backend"] == "rust"
    assert result["rust_rayon_threads"] >= 1
    manifest = json.loads(rust_path.with_suffix(".json").read_text())
    assert manifest["quantization_backend"] == "rust-rayon-abi-v1"
    restored_path = tmp_path / "rust-restored.safetensors"
    unpack_checkpoint(rust_path, restored_path)
    assert set(load_file(str(restored_path))) == set(load_file(str(source)))


def test_selected_matrix_can_be_kept_raw_in_mixed_checkpoint(sample, tmp_path):
    source, original = sample
    packed = tmp_path / "mixed.safetensors"
    restored = tmp_path / "mixed-restored.safetensors"
    pack_checkpoint(source, packed, group_size=16, min_elements=1,
                    keep_raw_names={"layer.weight"})
    manifest = __import__("json").loads(packed.with_suffix(".json").read_text())
    entries = {entry["name"]: entry for entry in manifest["entries"]}
    assert entries["layer.weight"]["mode"] == "raw"
    assert entries["other.weight"]["mode"] == "int4_groupwise"
    assert manifest["preserved_raw_names"] == ["layer.weight"]
    unpack_checkpoint(packed, restored)
    actual = load_file(str(restored))
    np.testing.assert_array_equal(actual["layer.weight"], original["layer.weight"])
    assert actual["other.weight"].shape == original["other.weight"].shape


@pytest.mark.parametrize("keep_raw_names", [
    "layer.weight",
    {"missing.weight"},
    {"layer.bias"},
    ["layer.weight", "layer.weight"],
])
def test_invalid_mixed_checkpoint_raw_names_are_rejected(sample, tmp_path, keep_raw_names):
    source, _ = sample
    with pytest.raises((TypeError, ValueError)):
        pack_checkpoint(source, tmp_path / "mixed.safetensors", group_size=16,
                        min_elements=1, keep_raw_names=keep_raw_names)
