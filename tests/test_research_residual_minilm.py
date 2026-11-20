import numpy as np
import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
import torch
from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from research_residual_minilm import ResidualLinear, replace_modules, spec_bytes


def test_storage_includes_both_factors():
    q = quantize_int4_groupwise(np.ones((3, 7), np.float32), 4)
    factors = (torch.ones(3, 2, dtype=torch.float16), torch.ones(2, 7, dtype=torch.float16))
    assert spec_bytes(q, factors) == q.data.nbytes + q.scales.nbytes + 40


def test_restores_on_exception():
    model = torch.nn.Sequential(torch.nn.Linear(7, 3))
    orig = model[0]
    q = quantize_int4_groupwise(orig.weight.detach().numpy(), 4)
    factors = (torch.zeros(3, 2, dtype=torch.float16), torch.zeros(2, 7, dtype=torch.float16))
    with pytest.raises(RuntimeError):
        with replace_modules(model, {'0': (q, factors)}):
            raise RuntimeError('deliberate')
    assert model[0] is orig


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_gpu_correction_matches_decoded_formula():
    torch.manual_seed(4)
    original = torch.nn.Linear(65, 17, bias=False).cuda().eval()
    q = quantize_int4_groupwise(original.weight.detach().cpu().numpy(), 16)
    factors = (torch.randn(17, 2).half(), torch.randn(2, 65).half())
    model = ResidualLinear(original, q, factors).cuda().eval()
    x = torch.randn(2, 65, device='cuda')
    base = (x.half() @ torch.from_numpy(dequantize_int4_groupwise(q).copy()).cuda().half().T).float()
    correction = ((x.half() @ model.right.T) @ model.left.T).float()
    torch.testing.assert_close(model(x), base + correction, rtol=.02, atol=.02)
