import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
import torch
from research_layer_interactions import interaction_metrics


def test_no_interaction_and_cancellation():
    r = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [1., 0.]])
    a = r.clone(); a[1::2, 0] -= 0.25
    b = r.clone(); b[1::2, 0] += 0.25
    result = interaction_metrics(r, a, b, r)
    assert result["interaction_mean_absolute"] == pytest.approx(0)
    assert result["joint_mae"] == pytest.approx(0)
    assert result["single_a_mae"] == pytest.approx(.25)


def test_detects_interaction():
    r = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [1., 0.]])
    both = r.clone(); both[1::2, 0] -= .5
    result = interaction_metrics(r, r, r, both)
    assert result["interaction_mean_signed"] == pytest.approx(-.5)
    assert result["interaction_absolute_bootstrap_95pct"] == pytest.approx([.5, .5])


def test_invalid_inputs():
    r = torch.ones(4, 2)
    with pytest.raises(ValueError):
        interaction_metrics(r, r[:2], r, r)
    with pytest.raises(ValueError):
        interaction_metrics(r[:3], r[:3], r[:3], r[:3])
    bad = r.clone(); bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        interaction_metrics(r, bad, r, r)
