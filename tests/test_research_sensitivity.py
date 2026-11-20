import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.research_sensitivity import (
    bootstrap_mean_interval, int4_candidate, pair_drift, replace_linear_weight,
)


@pytest.mark.parametrize("shape,group", [((3, 7), 4), ((1, 1), 2), ((4, 16), 16)])
def test_candidate_matches_existing_format_and_counts(shape, group):
    w = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape) / 13
    candidate, info = int4_candidate(w, group)
    q = quantize_int4_groupwise(w.numpy(), group)
    torch.testing.assert_close(candidate, torch.from_numpy(dequantize_int4_groupwise(q).copy()))
    assert info["packed_array_bytes"] == q.data.nbytes + q.scales.nbytes
    assert info["dense_weight_bytes"] == w.numel() * 4


def test_zero_and_invalid():
    result, info = int4_candidate(torch.zeros(3, 5), 4)
    assert torch.count_nonzero(result) == 0
    assert info["relative_weight_squared_error"] == 0
    for bad in [torch.tensor([[float("nan")]]), torch.tensor([[float("inf")]]), torch.ones(3), torch.ones(2, 2, dtype=torch.int64)]:
        with pytest.raises(ValueError):
            int4_candidate(bad, 4)
    for group in [0, 3, True, 4.0]:
        with pytest.raises(ValueError):
            int4_candidate(torch.ones(2, 2), group)


def test_restores_on_exception():
    model = nn.Sequential(nn.Linear(5, 3))
    original = model[0].weight.detach().clone()
    with pytest.raises(RuntimeError):
        with replace_linear_weight(model, "0", torch.zeros_like(original)):
            assert model[0].weight.count_nonzero() == 0
            raise RuntimeError("deliberate")
    torch.testing.assert_close(model[0].weight, original)
    with pytest.raises(ValueError):
        with replace_linear_weight(model, "0", torch.zeros(2, 2)):
            pass


def test_pair_drift_and_bootstrap():
    x = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    y = x.clone()
    y[1] = torch.tensor([0., 1.])
    np.testing.assert_allclose(pair_drift(x, y), [1., 0.])
    assert bootstrap_mean_interval([0., 1.], seed=1) == bootstrap_mean_interval([0., 1.], seed=1)
    with pytest.raises(ValueError):
        pair_drift(x[:3], y[:3])
    with pytest.raises(ValueError):
        bootstrap_mean_interval([float("nan"), 1.])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_intervention_matches_dense_reference_and_restores():
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(65, 17)).cuda().eval()
    x = torch.randn(2, 65, device="cuda")
    original = model[0].weight.detach().clone()
    candidate, _ = int4_candidate(original, 16)
    with replace_linear_weight(model, "0", candidate):
        torch.testing.assert_close(model(x), torch.nn.functional.linear(x, candidate, model[0].bias))
    torch.testing.assert_close(model[0].weight, original)
