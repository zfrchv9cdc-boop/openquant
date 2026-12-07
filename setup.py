"""Setuptools hooks for an explicitly requested optional Rust wheel backend."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.dist import Distribution
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


ROOT = Path(__file__).resolve().parent
CRATE = ROOT / "research" / "rust_groupwise"


def rust_wheel_enabled():
    return os.environ.get("OPENQUANT_BUILD_RUST", "").strip().lower() in {
        "1", "true", "yes",
    }


def rust_library_filename():
    if sys.platform == "win32":
        return "openquant_rust_groupwise.dll"
    if sys.platform == "darwin":
        return "libopenquant_rust_groupwise.dylib"
    return "libopenquant_rust_groupwise.so"


class OpenQuantDistribution(Distribution):
    def has_ext_modules(self):
        return rust_wheel_enabled() or super().has_ext_modules()


class RustBuildPy(_build_py):
    def run(self):
        super().run()
        if not rust_wheel_enabled():
            return
        subprocess.run(
            [
                "cargo", "build", "--release", "--locked",
                "--manifest-path", str(CRATE / "Cargo.toml"),
                "--target-dir", str(CRATE / "target"),
            ],
            cwd=ROOT,
            check=True,
        )
        built_library = CRATE / "target" / "release" / rust_library_filename()
        if not built_library.is_file():
            raise FileNotFoundError(
                f"Cargo succeeded but did not create {built_library}"
            )
        destination = Path(self.build_lib) / "openquant" / "_native" / built_library.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_library, destination)

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        if rust_wheel_enabled():
            native = Path(self.build_lib) / "openquant" / "_native" / rust_library_filename()
            native_string = str(native)
            if native_string not in outputs:
                outputs.append(native_string)
        return outputs


class RustBdistWheel(_bdist_wheel):
    def get_tag(self):
        python_tag, abi_tag, platform_tag = super().get_tag()
        if rust_wheel_enabled():
            return "py3", "none", platform_tag
        return python_tag, abi_tag, platform_tag


setup(
    cmdclass={"build_py": RustBuildPy, "bdist_wheel": RustBdistWheel},
    distclass=OpenQuantDistribution,
    package_data={
        "openquant": ["_native/*.dll", "_native/*.dylib", "_native/*.so"],
    },
)
