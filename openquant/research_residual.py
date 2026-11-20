"""Experimental activation-weighted low-rank correction for quantization error.

Low-rank correction is established prior art; this is a testable baseline.
"""
import torch


def low_rank_residual(residual, importance, rank):
    """Return FP16 factors L,R approximating residual: L @ R.

    Optimizes the diagonal proxy ||(residual - L R) diag(sqrt(importance))||_F.
    Zero-weight channels use an epsilon floor for numerical stability.
    """
    if not isinstance(residual, torch.Tensor) or residual.ndim != 2 or min(residual.shape) == 0:
        raise ValueError('residual must be a nonempty matrix')
    if not residual.is_floating_point() or not torch.isfinite(residual).all():
        raise ValueError('residual must contain finite floating-point values')
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= min(residual.shape):
        raise ValueError('rank must be between 1 and min(matrix shape)')
    if not isinstance(importance, torch.Tensor) or importance.ndim != 1 or importance.shape[0] != residual.shape[1]:
        raise ValueError('importance must match input dimension')
    if importance.device != residual.device or not importance.is_floating_point() or not torch.isfinite(importance).all() or (importance < 0).any():
        raise ValueError('importance must be finite, nonnegative, and on residual device')
    imp = importance.float()
    scale = imp.clamp_min(torch.finfo(torch.float32).eps).sqrt()
    weighted = residual.detach().float() * scale.unsqueeze(0)
    if not torch.isfinite(weighted).all():
        raise ValueError('weighted residual overflow')
    u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
    left = (u[:, :rank] * s[:rank]).to(torch.float16)
    right = (vh[:rank, :] / scale.unsqueeze(0)).to(torch.float16)
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError('FP16 factors overflow')
    return left.contiguous(), right.contiguous()
