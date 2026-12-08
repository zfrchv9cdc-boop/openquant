import numpy as np
import pytest
import torch

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Linear
from openquant.research_g64_scale_reuse import (
    g64_scale_reuse_linear,
    install_g64_scale_reuse,
)
from openquant.triton_int4 import int4_linear


def test_rejects_wrong_device_before_launch():
    x = torch.ones((2, 8), dtype=torch.float16)
    packed = torch.zeros((8 * 32,), dtype=torch.uint8)
    scales = torch.ones((8, 1), dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA"):
        g64_scale_reuse_linear(x, packed, scales, 8)


@pytest.mark.parametrize("m,k,n", [(1, 65, 71), (7, 129, 83), (16, 384, 384)])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_g64_scale_reuse_matches_existing_packed_kernel(m, k, n, with_bias):
    rng = np.random.default_rng(1400 + m + k + n)
    weights = rng.normal(0.0, 0.6, size=(n, k)).astype(np.float32)
    quantized = quantize_int4_groupwise(weights, 64)
    packed = torch.from_numpy(quantized.data.copy()).cuda().contiguous()
    scales = torch.from_numpy(quantized.scales.copy()).cuda().contiguous()
    x = torch.randn((m, k), device="cuda", dtype=torch.float16).contiguous()
    bias = (torch.randn(n, device="cuda", dtype=torch.float32).contiguous()
            if with_bias else None)

    expected = int4_linear(
        x, packed, scales, n, 64, algorithm="packed", bias=bias,
        output_dtype=torch.float32)
    actual = g64_scale_reuse_linear(
        x, packed, scales, n, bias=bias, output_dtype=torch.float32)

    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert torch.isfinite(actual).all().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_g64_scale_reuse_supports_cuda_graph_replay_with_new_inputs():
    rng = np.random.default_rng(1532)
    weights = rng.normal(size=(71, 65)).astype(np.float32)
    quantized = quantize_int4_groupwise(weights, 64)
    packed = torch.from_numpy(quantized.data.copy()).cuda().contiguous()
    scales = torch.from_numpy(quantized.scales.copy()).cuda().contiguous()
    static_x = torch.randn((3, 65), device="cuda", dtype=torch.float16)
    static_x = static_x.contiguous()

    with torch.inference_mode():
        for _ in range(3):
            g64_scale_reuse_linear(static_x, packed, scales, 71)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = g64_scale_reuse_linear(static_x, packed, scales, 71)
        graph.replay()
        torch.cuda.synchronize()

        updated = torch.randn_like(static_x)
        static_x.copy_(updated)
        graph.replay()
        torch.cuda.synchronize()
        expected = g64_scale_reuse_linear(updated, packed, scales, 71)
    torch.testing.assert_close(captured, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("fuse_activation_cast", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_adapter_installation_preserves_layer_output(fuse_activation_cast):
    torch.manual_seed(1570)
    original = torch.nn.Linear(65, 71)
    quantized = quantize_int4_groupwise(original.weight.detach().numpy(), 64)
    packed = PackedInt4Linear(
        original,
        quantized.data,
        quantized.scales,
        quantized.shape,
        64,
        fuse_activation_cast=fuse_activation_cast,
    )
    model = torch.nn.Sequential(packed).cuda().eval()
    inputs = torch.randn((5, 65), device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        expected = model(inputs)
        paths = install_g64_scale_reuse(model)
        actual = model(inputs)

    assert paths == ["0"]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
