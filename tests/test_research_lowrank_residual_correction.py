import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

for dependency in ("triton", "transformers", "datasets", "scipy", "safetensors"):
    pytest.importorskip(dependency)

from research_lowrank_residual_correction import (
    LowRankResidualLinear,
    unpack_checkpoint_weight,
    validate_ranks,
    weighted_lowrank_families,
)
from openquant.groupwise import dequantize_int4_groupwise, quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Linear


@pytest.mark.parametrize("ranks,maximum", [
    ([1, 2, 4], 5),
    ((2, 3), 8),
])
def test_validate_ranks_accepts_valid_values(ranks, maximum):
    assert validate_ranks(ranks, maximum) == sorted(ranks)


@pytest.mark.parametrize("ranks,maximum", [
    ([], 5),
    ([0], 5),
    ([6], 5),
    ([True], 5),
    ([1, 1], 5),
    ([1.5], 5),
])
def test_validate_ranks_rejects_invalid_values(ranks, maximum):
    with pytest.raises(ValueError):
        validate_ranks(ranks, maximum)


def test_svd_factors_reduce_weighted_error_and_rank16_size_is_exact():
    generator = torch.Generator().manual_seed(12)
    residual = torch.randn((18, 12), generator=generator)
    covariance = torch.diag(torch.tensor([8.0, 6.0, 4.0, 2.0, 1.0, 0.7,
                                          0.5, 0.4, 0.3, 0.2, 0.1, 0.05]))
    factors, diagnostics = weighted_lowrank_families(residual, covariance, [1, 2, 4])

    assert diagnostics["weight_svd_r4"]["weight_residual_frobenius_squared"] < diagnostics[
        "weight_svd_r2"]["weight_residual_frobenius_squared"]
    assert diagnostics["activation_weighted_r4"]["activation_weighted_residual_squared"] < diagnostics[
        "activation_weighted_r2"]["activation_weighted_residual_squared"]
    for rank in (1, 2, 4):
        assert diagnostics[f"weight_svd_r{rank}"]["factor_bytes"] == diagnostics[
            f"activation_weighted_r{rank}"]["factor_bytes"]
        assert diagnostics[f"weight_svd_r{rank}"]["factor_bytes"] == 2 * rank * (18 + 12)
        left, right = factors[f"activation_weighted_r{rank}"]
        assert left.shape == (rank, 12)
        assert right.shape == (18, rank)
        assert left.dtype == right.dtype == torch.float16


def test_activation_weighted_factors_remain_finite_with_zero_covariance():
    residual = torch.randn((9, 7), generator=torch.Generator().manual_seed(5))
    factors, diagnostics = weighted_lowrank_families(
        residual, torch.zeros((7, 7)), [2])

    left, right = factors["activation_weighted_r2"]
    assert torch.isfinite(left).all()
    assert torch.isfinite(right).all()
    assert diagnostics["activation_weighted_r2"][
        "activation_weighted_residual_squared"] == pytest.approx(0.0, abs=1e-12)


def test_lowrank_wrapper_handles_odd_dimensions_and_fp32_outputs():
    torch.manual_seed(23)
    base = nn.Linear(7, 5, bias=True)
    left = torch.randn((3, 7)).half()
    right = torch.randn((5, 3)).half()
    model = LowRankResidualLinear(base, left, right)
    x = torch.randn((2, 4, 7), dtype=torch.float32)

    expected = base(x) + F.linear(F.linear(x.half(), left), right).float()
    actual = model(x)

    assert actual.shape == (2, 4, 5)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="input dimension"):
        model(torch.randn((2, 4, 8)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_lowrank_wrapper_gpu_matches_explicit_fp16_correction():
    torch.manual_seed(29)
    base = nn.Linear(13, 9, bias=True).cuda()
    left = torch.randn((3, 13), dtype=torch.float16, device="cuda")
    right = torch.randn((9, 3), dtype=torch.float16, device="cuda")
    model = LowRankResidualLinear(base, left, right).eval()
    x = torch.randn((2, 5, 13), dtype=torch.float32, device="cuda")

    with torch.inference_mode():
        expected = base(x) + F.linear(F.linear(x.half(), left), right).float()
        actual = model(x)
    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.isfinite(actual).all()


def test_unpack_checkpoint_weight_uses_flat_packed_byte_layout():
    torch.manual_seed(31)
    original = nn.Linear(7, 5, bias=False)
    quantized = quantize_int4_groupwise(original.weight.detach().numpy(), group_size=4)
    packed = PackedInt4Linear(
        original, quantized.data, quantized.scales,
        quantized.shape, quantized.group_size)

    decoded = unpack_checkpoint_weight(packed)

    assert decoded.shape == (5, 7)
    expected = torch.from_numpy(dequantize_int4_groupwise(quantized).copy())
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("left,right", [
    (torch.ones((2, 6), dtype=torch.float16), torch.ones((5, 2), dtype=torch.float16)),
    (torch.ones((2, 7), dtype=torch.float32), torch.ones((5, 2), dtype=torch.float32)),
])
def test_lowrank_wrapper_rejects_bad_factors(left, right):
    with pytest.raises((TypeError, ValueError)):
        LowRankResidualLinear(nn.Linear(7, 5), left, right)
