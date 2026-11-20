import pytest
torch = pytest.importorskip('torch')
from openquant.research_residual import low_rank_residual


def test_rank_one_exact_reconstruction():
    w = torch.tensor([[1., 2., 3.], [2., 4., 6.]])
    left, right = low_rank_residual(w, torch.tensor([1., 2., 3.]), 1)
    torch.testing.assert_close(left.float() @ right.float(), w, rtol=.002, atol=.002)


def test_zero_importance_and_zero_weights_are_finite():
    left, right = low_rank_residual(torch.zeros(3, 5), torch.zeros(5), 2)
    assert torch.isfinite(left).all() and torch.isfinite(right).all()
    assert (left.float() @ right.float()).abs().max() == 0


@pytest.mark.parametrize('bad_rank', [0, 4, True])
def test_invalid_rank(bad_rank):
    with pytest.raises(ValueError):
        low_rank_residual(torch.ones(2, 3), torch.ones(3), bad_rank)


def test_negative_importance_rejected():
    with pytest.raises(ValueError):
        low_rank_residual(torch.ones(2, 3), torch.tensor([1., -1., 1.]), 1)
