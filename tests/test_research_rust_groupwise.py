import pytest

from research_rust_groupwise import RustGroupwiseQuantizer
from openquant import rust_groupwise


def test_output_shape_pads_odd_rows_to_even_packed_groups():
    assert RustGroupwiseQuantizer.output_shape(3, 5, 4) == (12, 3, 2)


@pytest.mark.parametrize("rows,cols,group_size", [
    (0, 5, 4),
    (3, 0, 4),
    (3, 5, 1),
    (3, 5, 3),
    (True, 5, 4),
    (3, 5, True),
])
def test_output_shape_rejects_invalid_dimensions(rows, cols, group_size):
    with pytest.raises(ValueError):
        RustGroupwiseQuantizer.output_shape(rows, cols, group_size)


def test_default_library_path_prefers_bundled_wheel_library(monkeypatch, tmp_path):
    package_dir = tmp_path / "site-packages" / "openquant"
    package_dir.mkdir(parents=True)
    module_file = package_dir / "rust_groupwise.py"
    module_file.write_text("", encoding="utf-8")
    native_dir = package_dir / "_native"
    native_dir.mkdir()
    name = rust_groupwise.default_library_path().name
    bundled = native_dir / name
    bundled.write_bytes(b"test fixture")
    monkeypatch.setattr(rust_groupwise, "__file__", str(module_file))

    assert rust_groupwise.default_library_path() == bundled


def test_default_library_path_falls_back_to_repository_cargo_build(
        monkeypatch, tmp_path):
    project = tmp_path / "checkout"
    package_dir = project / "openquant"
    package_dir.mkdir(parents=True)
    module_file = package_dir / "rust_groupwise.py"
    module_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(rust_groupwise, "__file__", str(module_file))

    expected = (project / "research" / "rust_groupwise" / "target"
                / "release" / rust_groupwise.default_library_path().name)
    assert rust_groupwise.default_library_path() == expected
