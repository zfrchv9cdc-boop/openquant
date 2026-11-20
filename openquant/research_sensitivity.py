"""Experimental single-layer INT4 interventions; no packed runtime is created.

The metrics characterize one intervention at a time, not a whole-model plan.
"""
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise


def int4_candidate(weight, group_size=32):
    """Return a restored weight and exact bytes of existing INT4 arrays."""
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("weight must be a two-dimensional tensor")
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("weight must contain finite floating-point values")
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError("group_size must be an even integer")
    array = weight.detach().float().cpu().numpy()
    packed = quantize_int4_groupwise(array, group_size)
    restored = torch.from_numpy(dequantize_int4_groupwise(packed).copy())
    restored = restored.to(device=weight.device, dtype=weight.dtype)
    denom = torch.sum(weight.detach().double().square()).item()
    error = torch.sum((weight.detach().double() - restored.double()).square()).item()
    return restored, {
        "packed_array_bytes": int(packed.data.nbytes + packed.scales.nbytes),
        "dense_weight_bytes": weight.numel() * weight.element_size(),
        "relative_weight_squared_error": error / denom if denom else 0.0,
    }


@contextmanager
def replace_linear_weight(model, name, replacement):
    """Temporarily copy a candidate into a Linear; restore even on failure."""
    module = model.get_submodule(name)
    if not isinstance(module, nn.Linear):
        raise TypeError(f"{name} is not torch.nn.Linear")
    if replacement.shape != module.weight.shape:
        raise ValueError("replacement shape differs from weight")
    if replacement.device != module.weight.device or replacement.dtype != module.weight.dtype:
        raise ValueError("replacement device and dtype must match")
    if not torch.isfinite(replacement).all():
        raise ValueError("replacement must be finite")
    original = module.weight.detach().clone()
    try:
        with torch.no_grad():
            module.weight.copy_(replacement)
        yield
    finally:
        with torch.no_grad():
            module.weight.copy_(original)


def pair_drift(reference, candidate):
    """Absolute paired-cosine score drift for already normalized embeddings."""
    if reference.ndim != 2 or reference.shape != candidate.shape or reference.shape[0] < 2 or reference.shape[0] % 2:
        raise ValueError("embeddings must have equal, nonempty even 2D shapes")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("embeddings must be finite")
    ref = (reference[0::2] * reference[1::2]).sum(dim=1)
    cand = (candidate[0::2] * candidate[1::2]).sum(dim=1)
    return (ref - cand).abs().double().cpu().numpy()


def bootstrap_mean_interval(values, *, seed=42, draws=2000):
    """Percentile interval over pairs; descriptive, not a population guarantee."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("need at least two finite observations")
    if draws < 1:
        raise ValueError("draws must be positive")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(draws, x.size))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]
