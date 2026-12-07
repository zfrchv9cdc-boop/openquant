"""Optional loader for the experimental native Rust INT4 packer."""
import ctypes
from pathlib import Path
import sys

import numpy as np

from openquant.groupwise import Groupwise4


def default_library_path():
    """Find a bundled Rust library, then fall back to the source Cargo build."""
    package_dir = Path(__file__).resolve().parent
    if sys.platform == "win32":
        filename = "openquant_rust_groupwise.dll"
    elif sys.platform == "darwin":
        filename = "libopenquant_rust_groupwise.dylib"
    else:
        filename = "libopenquant_rust_groupwise.so"
    bundled = package_dir / "_native" / filename
    if bundled.is_file():
        return bundled
    root = package_dir.parent
    return root / "research" / "rust_groupwise" / "target" / "release" / filename


class RustGroupwiseQuantizer:
    """Call the Rust C ABI while returning the existing ``Groupwise4`` type."""

    def __init__(self, library_path=None):
        self.path = Path(library_path) if library_path is not None else default_library_path()
        self.path = self.path.resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Rust groupwise library not found: {self.path}; build it with Cargo first")
        self.library = ctypes.CDLL(str(self.path))
        self.library.oq_groupwise_abi_version.argtypes = []
        self.library.oq_groupwise_abi_version.restype = ctypes.c_uint32
        if self.library.oq_groupwise_abi_version() != 1:
            raise RuntimeError("unsupported Rust groupwise ABI")
        self.library.oq_rayon_thread_count.argtypes = []
        self.library.oq_rayon_thread_count.restype = ctypes.c_uint32
        self.rayon_thread_count = int(self.library.oq_rayon_thread_count())
        function = self.library.oq_quantize_groupwise_int4
        function.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        function.restype = ctypes.c_int32
        self.function = function

    @staticmethod
    def output_shape(rows, cols, group_size):
        if (isinstance(rows, bool) or isinstance(cols, bool)
                or not isinstance(rows, int) or not isinstance(cols, int)
                or rows <= 0 or cols <= 0):
            raise ValueError("weights must have nonempty dimensions")
        if (isinstance(group_size, bool) or not isinstance(group_size, int)
                or group_size < 2 or group_size % 2):
            raise ValueError("group size must be even and >= 2")
        padded_cols = ((cols + group_size - 1) // group_size) * group_size
        return rows * padded_cols // 2, rows, padded_cols // group_size

    def quantize(self, weights, group_size=32):
        values = np.asarray(weights, dtype=np.float32, order="C")
        if values.ndim != 2 or min(values.shape) == 0:
            raise ValueError("Expected nonempty 2D weights")
        if not np.isfinite(values).all():
            raise ValueError("Weights must be finite")
        rows, cols = map(int, values.shape)
        data_len, scale_rows, groups_per_row = self.output_shape(
            rows, cols, group_size)
        data = np.empty(data_len, dtype=np.uint8)
        scales = np.empty((scale_rows, groups_per_row), dtype=np.float32)
        status = self.function(
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), values.size,
            rows, cols, group_size,
            data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), data.size,
            scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), scales.size,
        )
        if status == 1:
            raise ValueError("Rust quantizer rejected dimensions or output buffers")
        if status == 2:
            raise ValueError("Weights must be finite")
        if status == 3:
            raise OverflowError("Rust quantizer shape exceeds addressable sizes")
        if status != 0:
            raise RuntimeError(f"Rust quantizer failed with status {status}")
        return Groupwise4(data, scales, (rows, cols), group_size)
