import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
from research_evaluate_plan import validate_plan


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
