import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
import torch
from research_packed_plan import packed_layers, tensor_bytes


def test_storage_count_does_not_double_count_shared_storage():
    model = torch.nn.Sequential(torch.nn.Linear(5, 3))
    expected = sum(t.untyped_storage().nbytes() for t in model.parameters())
    assert tensor_bytes(model) == expected


def test_restore_on_failure():
    model = torch.nn.Sequential(torch.nn.Linear(5, 3))
    original = model[0]
    with pytest.raises(RuntimeError):
        with packed_layers(model, [{"layer": "0", "choice": "int4"}], 4):
            assert model[0] is not original
            raise RuntimeError("deliberate")
    assert model[0] is original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_packed_plan_matches_decoded_reference():
    from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(65, 17)).cuda().eval()
    original = model[0]
    q = quantize_int4_groupwise(original.weight.detach().cpu().numpy(), 16)
    decoded = torch.from_numpy(dequantize_int4_groupwise(q).copy()).cuda().half()
    x = torch.randn(2, 65, device="cuda")
    with packed_layers(model, [{"layer": "0", "choice": "int4"}], 16):
        actual = model(x)
        expected = (x.half() @ decoded.T).float() + original.bias
        torch.testing.assert_close(actual, expected, rtol=.02, atol=.02)
    assert model[0] is original
