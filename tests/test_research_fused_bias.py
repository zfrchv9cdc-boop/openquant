import pytest
pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("numpy")
pytest.importorskip("safetensors")

import numpy as np
import torch

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import int4_linear
from openquant.research_fused_bias import int4_linear_fused_bias


def _case(device="cuda"):
    rng = np.random.default_rng(9)
    weights = rng.normal(0, .25, size=(7, 37)).astype(np.float32)
    quantized = quantize_int4_groupwise(weights, group_size=16)
    packed = torch.from_numpy(quantized.data.copy()).to(device)
    scales = torch.from_numpy(quantized.scales.copy()).to(device)
    return packed, scales


def test_invalid_input_types_are_rejected_without_cuda():
    with pytest.raises(ValueError, match="float16"):
        int4_linear_fused_bias(
            torch.ones((2, 4), dtype=torch.float32),
            torch.ones(8, dtype=torch.uint8),
            torch.ones((2, 1), dtype=torch.float32),
            2, 4,
        )
    with pytest.raises(ValueError, match="2D"):
        int4_linear_fused_bias(
            torch.ones(4, dtype=torch.float16),
            torch.ones(8, dtype=torch.uint8),
            torch.ones((2, 1), dtype=torch.float32),
            2, 4,
        )


@pytest.mark.parametrize(
    ("tile_name", "tile_value", "message"),
    [
        ("block_m", True, "integer"),
        ("block_n", 32.0, "integer"),
        ("block_m", 8, ">= 16"),
        ("block_n", 8, ">= 16"),
        ("block_k", 16, ">= 32"),
        ("block_m", 24, "power of two"),
        ("block_n", 48, "power of two"),
        ("block_k", 48, "power of two"),
    ],
)
def test_invalid_tile_parameters_are_rejected_on_cpu(tile_name, tile_value, message):
    x = torch.ones((1, 32), dtype=torch.float16)
    packed = torch.zeros((16,), dtype=torch.uint8)
    scales = torch.ones((1, 1), dtype=torch.float32)
    with pytest.raises(ValueError, match=message):
        int4_linear_fused_bias(x, packed, scales, 1, 32, **{tile_name: tile_value})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton correctness")
def test_fused_matches_existing_on_odd_dimensions_strided_input_and_bias():
    packed, scales = _case()
    # Transpose creates [M,K] with non-unit K stride; K=37 is odd and group-padded.
    x = torch.randn((37, 5), device="cuda", dtype=torch.float16).transpose(0, 1)
    bias_storage = torch.randn((14,), device="cuda", dtype=torch.float32)
    bias = bias_storage[::2]
    fused = int4_linear_fused_bias(x, packed, scales, 7, 16, bias)
    reference = int4_linear(x.contiguous(), packed, scales, 7, 16, algorithm="packed") + bias
    assert fused.shape == (5, 7)
    torch.testing.assert_close(fused, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton correctness")
def test_bias_none_and_invalid_shapes():
    packed, scales = _case()
    x = torch.randn((3, 37), device="cuda", dtype=torch.float16)
    fused = int4_linear_fused_bias(x, packed, scales, 7, 16, bias=None)
    reference = int4_linear(x, packed, scales, 7, 16, algorithm="packed")
    torch.testing.assert_close(fused, reference, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="scales shape"):
        int4_linear_fused_bias(x, packed, scales[:, :1].contiguous(), 7, 16)
    with pytest.raises(ValueError, match="bias length"):
        int4_linear_fused_bias(x, packed, scales, 7, 16, torch.zeros(8, device="cuda"))
    with pytest.raises(ValueError, match="group_size"):
        int4_linear_fused_bias(x, packed, scales, 7, 15)
