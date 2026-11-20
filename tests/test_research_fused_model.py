import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
import torch
import numpy as np
from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Linear
from research_fused_model import FusedBiasLinear, fused_replacements, paired_timing_difference


def test_rejects_nonpacked_module():
    with pytest.raises(TypeError):
        FusedBiasLinear(torch.nn.Linear(5, 3))


def test_paired_timing_equal_samples():
    result = paired_timing_difference([1, 2, 3], [1, 2, 3], 42)
    assert result['paired_median_existing_minus_fused_ms'] == 0
    assert result['paired_bootstrap_95pct_ms'] == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('m', [2, 8])
def test_fused_model_layer_matches_existing(m):
    torch.manual_seed(31)
    orig = torch.nn.Linear(37, 17).cuda().eval()
    q = quantize_int4_groupwise(orig.weight.detach().cpu().numpy().astype(np.float32), 16)
    layer = PackedInt4Linear(orig, q.data, q.scales, q.shape, 16).cuda().eval()
    model = torch.nn.Sequential(layer)
    x = torch.randn(m, 37, device='cuda')
    expected = model(x)
    with fused_replacements(model, [{'layer':'0', 'choice':'int4'}]):
        actual = model(x)
        torch.testing.assert_close(actual, expected, rtol=.001, atol=.001)
    assert model[0] is layer
