import pytest
import numpy as np
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
from research_evaluate_plan import component_mean_interval, validate_plan


def test_accepts_planner_choices():
    plan = {"status": "experimental_estimate_not_converted", "layers": [
        {"layer": "a", "choice": "int4"}, {"layer": "b", "choice": "original"}]}
    assert len(validate_plan(plan)) == 2


@pytest.mark.parametrize("plan", [
    {}, {"status": "experimental_estimate_not_converted", "layers": []},
    {"status": "experimental_estimate_not_converted", "layers": [{"layer": "a", "choice": "int3"}]},
    {"status": "experimental_estimate_not_converted", "layers": [{"layer": "a", "choice": "int4"}, {"layer": "a", "choice": "original"}]},
])
def test_rejects_invalid_plans(plan):
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_component_bootstrap_is_reproducible_and_respects_pair_weighting():
    values = np.asarray([0.0] * 50 + [1.0] * 10)
    components = ([np.arange(index * 5, (index + 1) * 5) for index in range(10)]
                  + [np.asarray([50 + index]) for index in range(10)])

    first = component_mean_interval(values, components, seed=71, draws=2000)
    second = component_mean_interval(values, components, seed=71, draws=2000)

    assert first == second
    assert first[0] <= values.mean() <= first[1]
    assert first[1] < 0.5


@pytest.mark.parametrize("values,components,draws", [
    ([0.0, float("nan"), 1.0], [np.asarray([0, 1, 2])], 100),
    ([0.0, 0.5, 1.0], [np.asarray([0, 1])], 100),
    ([0.0, 0.5, 1.0], [np.asarray([0, 1, 2])], 0),
])
def test_component_bootstrap_rejects_invalid_values_or_partitions(values, components, draws):
    with pytest.raises(ValueError):
        component_mean_interval(values, components, seed=1, draws=draws)
