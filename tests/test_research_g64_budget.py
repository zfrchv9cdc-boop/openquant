import numpy as np
import pytest
import torch

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Linear
from research_g64_budget import choose_layers, restored_layers, validate_output_paths


def test_output_paths_reject_checkpoint_and_manifest_collisions(tmp_path):
    checkpoint = tmp_path / "candidate.safetensors"
    with pytest.raises(ValueError, match="manifest"):
        validate_output_paths(tmp_path / "candidate.json", checkpoint)
    with pytest.raises(ValueError, match="manifest"):
        validate_output_paths(checkpoint, checkpoint)
    assert validate_output_paths(tmp_path / "plan_report.json", checkpoint) is None


def test_pairwise_effect_changes_the_optimal_byte_feasible_choice():
    base = [1.0, 1.0, 1.0]
    effects = {"a": [-.3] * 3, "b": [-.3] * 3, "c": [-.5] * 3}
    costs = {"a": 1, "b": 1, "c": 2}
    first = choose_layers(base, effects, {}, costs, 2)
    paired = choose_layers(base, effects, {("a", "b"): [-.4] * 3}, costs, 2)
    assert first["preserved_layers"] == ["a", "b"]
    assert paired["preserved_layers"] == ["a", "b"]
    assert paired["predicted_calibration_score_mae"] == pytest.approx(0)
    # Negative interaction can instead make the more expensive single optimal.
    adverse = choose_layers(base, effects, {("a", "b"): [.3] * 3}, costs, 2)
    assert adverse["preserved_layers"] == ["c"]


def test_zero_budget_and_deterministic_tie_break():
    effects = {"a": [-1.] * 3, "b": [-1.] * 3}
    assert choose_layers([1.] * 3, effects, {}, {"a": 1, "b": 1}, 0)["preserved_layers"] == []
    assert choose_layers([1.] * 3, effects, {}, {"a": 1, "b": 1}, 1)["preserved_layers"] == ["a"]


@pytest.mark.parametrize("base,effects,interactions,costs,budget", [
    ([1., 1., 1.], {"a": [0., np.nan, 0.]}, {}, {"a": 1}, 1),
    ([1., 1., 1.], {"a": [0.] * 3}, {("a", "a"): [0.] * 3}, {"a": 1}, 1),
    ([1., 1., 1.], {"a": [0.] * 3}, {}, {"a": 0}, 1),
    ([1., 1., 1.], {"a": [0.] * 3}, {}, {"a": 1}, -1),
])
def test_invalid_inputs_rejected(base, effects, interactions, costs, budget):
    with pytest.raises(ValueError):
        choose_layers(base, effects, interactions, costs, budget)


def test_packed_module_restored_after_failure():
    reference = torch.nn.Sequential(torch.nn.Linear(5, 3))
    q = quantize_int4_groupwise(reference[0].weight.detach().numpy(), 4)
    packed = PackedInt4Linear(reference[0], q.data, q.scales, q.shape, 4)
    model = torch.nn.Sequential(packed)
    with pytest.raises(RuntimeError, match="deliberate"):
        with restored_layers(model, reference, ["0"], "cpu"):
            assert type(model[0]) is torch.nn.Linear
            raise RuntimeError("deliberate")
    assert model[0] is packed
