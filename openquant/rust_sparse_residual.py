"""Optional native Rust backend for research sparse-residual packing.

The public result remains the existing NumPy-backed ``SparseResidual4`` type.
Rust accelerates offline packing only; it does not change inference execution.
"""

import ctypes
from pathlib import Path

import numpy as np

from openquant.research_sparse_residual import (
    SparseResidual4,
    budget_entries,
    _validate_importance,
)
from openquant.rust_groupwise import default_library_path
from openquant.groupwise import Groupwise4


class RustSparseResidualPacker:
    """Build matched-budget group-64 INT4 plus FP16 residual weights in Rust."""

    def __init__(self, library_path=None):
        self.path = Path(library_path) if library_path is not None else default_library_path()
        self.path = self.path.resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Rust OpenQuant library not found: {self.path}; build it with Cargo first"
            )
        self.library = ctypes.CDLL(str(self.path))
        version = self.library.oq_groupwise_abi_version
        version.argtypes = []
        version.restype = ctypes.c_uint32
        if version() != 1:
            raise RuntimeError("unsupported Rust OpenQuant ABI")
        function = self.library.oq_pack_sparse_residual_g64
        f32_ptr = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [
            f32_ptr, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            f32_ptr, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            f32_ptr, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t,
            f32_ptr, ctypes.c_size_t,
        ]
        function.restype = ctypes.c_int32
        self.function = function

    def pack(self, weights, *, importance=None, entries=None, group_size=64, group32=32):
        """Pack with the same selection, ordering, and storage contract as NumPy."""
        array = np.asarray(weights, dtype=np.float32, order="C")
        if array.ndim != 2 or min(array.shape) == 0 or not np.isfinite(array).all():
            raise ValueError("weights must be a finite nonempty 2D array")
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size != 64:
            raise ValueError("sparse residual packing currently requires group_size=64")
        if (isinstance(group32, bool) or not isinstance(group32, int)
                or group32 < 2 or group32 % 2):
            raise ValueError("group32 must be an even integer >= 2")
        rows, cols = map(int, array.shape)
        if cols - 1 > np.iinfo(np.uint16).max:
            raise ValueError("input width exceeds uint16 sparse-index capacity")
        budget = budget_entries(array.shape, group32, group_size)
        if entries is None:
            entries = budget
        if (isinstance(entries, bool) or not isinstance(entries, int)
                or entries < 0 or entries > budget or entries > cols):
            raise ValueError("entries must fit the exact group-32 storage budget")
        imp = (np.ones(cols, dtype=np.float32) if importance is None
               else _validate_importance(importance, cols))
        if not imp.flags.c_contiguous:
            imp = np.ascontiguousarray(imp)

        padded = ((cols + group_size - 1) // group_size) * group_size
        data = np.empty(rows * padded // 2, dtype=np.uint8)
        scales = np.empty((rows, padded // group_size), dtype=np.float32)
        indices = np.empty((rows, entries), dtype=np.uint16)
        residuals = np.empty((rows, entries), dtype=np.float32)
        status = self.function(
            array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), array.size,
            rows, cols, group32, group_size, entries,
            imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), imp.size,
            data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), data.size,
            scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), scales.size,
            indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), indices.size,
            residuals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), residuals.size,
        )
        if status == 1:
            raise ValueError("Rust sparse packer rejected dimensions or output buffers")
        if status == 2:
            raise ValueError("selected residuals overflow FP16 or contain non-finite values")
        if status == 3:
            raise OverflowError("Rust sparse packer shape exceeds addressable sizes")
        if status != 0:
            raise RuntimeError(f"Rust sparse packer failed with status {status}")
        values = residuals.astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError("selected residuals overflow FP16 storage")
        quantized = Groupwise4(data, scales, (rows, cols), group_size)
        return SparseResidual4(quantized, indices, values, entries)
