import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
import torch
from research_profile_layers import relative_l2, median_interval


def test_relative_error_and_zero_reference():
    assert relative_l2(torch.tensor([2.]), torch.tensor([1.])) == pytest.approx(1.)
    assert relative_l2(torch.zeros(1), torch.zeros(1)) == 0
    assert relative_l2(torch.ones(1), torch.zeros(1)) is None


def test_invalid_outputs():
    with pytest.raises(ValueError):
        relative_l2(torch.ones(2), torch.ones(3))
    with pytest.raises(ValueError):
        relative_l2(torch.tensor([float('nan')]), torch.ones(1))


def test_bootstrap_reproducible():
    assert median_interval([1, 2, 3], 42) == median_interval([1, 2, 3], 42)
    with pytest.raises(ValueError):
        median_interval([1], 42)
