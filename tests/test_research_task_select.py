import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
from research_task_select import choose_calibration_candidate


def test_selects_score_then_fewer_changes():
    rows = [{'bits': (1, 0), 'calibration_spearman': .8},
            {'bits': (0, 0), 'calibration_spearman': .8},
            {'bits': (1, 1), 'calibration_spearman': .7}]
    assert choose_calibration_candidate(rows)['bits'] == (0, 0)


def test_rejects_undefined_scores():
    with pytest.raises(ValueError):
        choose_calibration_candidate([])
    with pytest.raises(ValueError):
        choose_calibration_candidate([{'bits': (0,), 'calibration_spearman': None}])
