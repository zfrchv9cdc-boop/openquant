"""Experimental activation-weighted INT4 clipping in the existing Groupwise4 format."""
import numpy as np
from openquant.groupwise import Groupwise4, quantize_int4_groupwise


def quantize_clipped(weights, importance, group_size=32, ratios=(1.0, .95, .90, .85, .80, .75)):
    """Select a clipping ratio per row/group using a diagonal activation proxy.

    Includes the existing max-absolute method as a candidate. No format changes.
    """
    a = np.asarray(weights, dtype=np.float32)
    imp = np.asarray(importance, dtype=np.float32)
    if a.ndim != 2 or min(a.shape) == 0 or imp.shape != (a.shape[1],):
        raise ValueError("weight and importance shapes do not match")
    if not np.isfinite(a).all() or not np.isfinite(imp).all() or (imp < 0).any():
        raise ValueError("inputs must be finite and importance nonnegative")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2 or group_size % 2:
        raise ValueError("group size must be even and at least two")
    ratios = tuple(ratios)
    if not ratios or ratios[0] != 1.0 or any(not np.isfinite(r) or not 0 < r <= 1 for r in ratios):
        raise ValueError("ratios must start with 1.0 and be in (0, 1]")
    rows, cols = a.shape
    padded_cols = ((cols + group_size - 1) // group_size) * group_size
    blocks = np.pad(a, ((0, 0), (0, padded_cols-cols))).reshape(rows, -1, group_size)
    factors = np.pad(imp, (0, padded_cols-cols)).reshape(1, -1, group_size)
    maxabs = np.max(np.abs(blocks), axis=2, keepdims=True)
    best_error = np.full(maxabs.shape, np.inf, dtype=np.float64)
    best_scale = np.ones(maxabs.shape, dtype=np.float32)
    best_values = np.zeros_like(blocks, dtype=np.int8)
    for ratio in ratios:
        scale = np.where(maxabs == 0, 1.0, maxabs * np.float32(ratio) / np.float32(7)).astype(np.float32)
        # Protect float32 subnormal values from underflow to zero.
        scale = np.where(scale == 0, np.nextafter(np.float32(0), np.float32(1)), scale)
        ints = np.clip(np.rint(blocks / scale), -7, 7).astype(np.int8)
        delta = blocks.astype(np.float64) - ints.astype(np.float64) * scale.astype(np.float64)
        error = np.sum(delta * delta * factors.astype(np.float64), axis=2, keepdims=True)
        select = error < best_error
        best_error = np.where(select, error, best_error)
        best_scale = np.where(select, scale, best_scale)
        best_values = np.where(select, ints, best_values)
    unsigned = best_values.reshape(-1).astype(np.uint8) & 15
    data = (unsigned[0::2] | (unsigned[1::2] << 4)).astype(np.uint8)
    return Groupwise4(data, best_scale.squeeze(-1), (rows, cols), group_size)
