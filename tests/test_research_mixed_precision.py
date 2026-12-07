import os

import numpy as np
import pytest
import torch
from torch import nn
from openquant.groupwise import Groupwise4, dequantize_int4_groupwise
from openquant.quantization import dequantize, quantize
from openquant.research_mixed_precision import mixed_int4_int8_copy
from openquant.inference_v07 import PackedInt4Embedding, PackedInt4Linear
from openquant.torch_int8 import PackedInt8Linear


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(11, 5)
        self.position_embeddings = nn.Embedding(3, 5)
        self.token_type_embeddings = nn.Embedding(2, 5)
        self.query = nn.Linear(7, 5)
        self.output = nn.Linear(5, 7)
        self.norm = nn.LayerNorm(5)


def test_mixed_copy_handles_odd_dimensions_and_keeps_source_untouched():
    torch.manual_seed(9)
    source = TinyEncoder().eval()
    before = {name: value.detach().clone() for name, value in source.state_dict().items()}

    candidate, report = mixed_int4_int8_copy(
        source, ["query"], group_size=4, min_elements=1)

    assert isinstance(candidate.query, PackedInt8Linear)
    assert isinstance(candidate.output, PackedInt4Linear)
    assert isinstance(candidate.word_embeddings, PackedInt4Embedding)
    assert candidate.query.packed.shape == (5, 7)
    assert candidate.output.packed.numel() == 7 * 4
    assert candidate.output.scales.shape == (7, 2)
    assert candidate.word_embeddings.packed.shape == (11, 4)
    assert candidate.word_embeddings.scales.shape == (11, 2)
    assert report["counts"] == {
        "int4_linear": 1, "int8_linear": 1, "int4_embedding": 3}
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_int8_cpu_fallback_matches_its_dequantized_weights_and_zero_edge():
    source = TinyEncoder().eval()
    with torch.no_grad():
        source.query.weight.zero_()
        source.query.bias.copy_(torch.arange(5, dtype=torch.float32))
    candidate, _ = mixed_int4_int8_copy(
        source, ["query"], group_size=4, min_elements=1)
    inputs = torch.randn(3, 7)
    actual = candidate.query(inputs)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, source.query(inputs), rtol=0, atol=0)
    assert torch.all(candidate.query.scales == 1)


@pytest.mark.parametrize("paths,group_size,min_elements", [
    ("query", 4, 1),
    (["missing"], 4, 1),
    (["norm"], 4, 1),
    (["query", "query"], 4, 1),
    (["query"], 3, 1),
    (["query"], 4, 0),
])
def test_mixed_copy_rejects_invalid_paths_and_settings(paths, group_size, min_elements):
    with pytest.raises((TypeError, ValueError)):
        mixed_int4_int8_copy(TinyEncoder().eval(), paths,
                             group_size=group_size, min_elements=min_elements)


def test_mixed_copy_requires_eval_mode_and_finite_quantizable_weights():
    training = TinyEncoder().train()
    with pytest.raises(ValueError, match="eval mode"):
        mixed_int4_int8_copy(training, ["query"], group_size=4, min_elements=1)

    nonfinite = TinyEncoder().eval()
    with torch.no_grad():
        nonfinite.query.weight[0, 0] = float("nan")
    with pytest.raises(ValueError):
        mixed_int4_int8_copy(nonfinite, ["query"], group_size=4, min_elements=1)


@pytest.mark.skipif(os.environ.get("OPENQUANT_RUN_GPU_RESEARCH") != "1",
                    reason="GPU research tests require explicit opt-in and an idle GPU")
def test_mixed_int4_int8_cuda_matches_independent_dequantized_reference():
    from research_bnb_interleaved import check_idle_gpu
    check_idle_gpu(20)
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(10)
    source = TinyEncoder().eval()
    candidate, _ = mixed_int4_int8_copy(
        source, ["query"], group_size=4, min_elements=1)
    candidate.cuda().eval()
    inputs = torch.randn(3, 7, device="cuda", dtype=torch.float16)

    q8 = quantize(source.query.weight.detach().numpy(), bits=8)
    expected8 = inputs.float() @ torch.from_numpy(dequantize(q8)).cuda().half().float().T
    expected8 = expected8 + source.query.bias.cuda().float()
    actual8 = candidate.query(inputs).float()
    torch.testing.assert_close(actual8, expected8, rtol=0.02, atol=0.05)

    q4 = candidate.output
    decoded4 = dequantize_int4_groupwise(
        Groupwise4(q4.packed.detach().cpu().numpy(), q4.scales.detach().cpu().numpy(),
                   (q4.out_features, q4.in_features), q4.group_size))
    inputs4 = torch.randn(3, 5, device="cuda", dtype=torch.float16)
    expected4 = inputs4.float() @ torch.from_numpy(decoded4).cuda().half().float().T
    expected4 = expected4 + q4.bias.cuda().float()
    actual4 = candidate.output(inputs4).float()
    torch.testing.assert_close(actual4, expected4, rtol=0.02, atol=0.05)

    ids = torch.tensor([[1, 4, 8]], device="cuda")
    embedded = candidate.word_embeddings(ids)
    assert embedded.shape == (1, 3, 5)
    assert embedded.dtype == torch.float32
    assert torch.isfinite(embedded).all()
