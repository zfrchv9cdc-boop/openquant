import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
from research_component_reanalysis import report_indices


class TinyDataset:
    _fingerprint = 'ok'
    def __len__(self):
        return 5


def test_full_and_sampled_report_alignment():
    dataset = TinyDataset()
    assert report_indices({'dataset_fingerprint': 'ok', 'pair_count': 5}, dataset) == list(range(5))
    assert report_indices({'dataset_fingerprint': 'ok', 'pair_count': 2, 'sample_indices': [1, 4]}, dataset) == [1, 4]


@pytest.mark.parametrize('report', [
    {'dataset_fingerprint': 'wrong', 'pair_count': 5},
    {'dataset_fingerprint': 'ok', 'pair_count': 2},
    {'dataset_fingerprint': 'ok', 'pair_count': 2, 'sample_indices': [1, 1]},
    {'dataset_fingerprint': 'ok', 'pair_count': 2, 'sample_indices': [1, 5]},
    {'dataset_fingerprint': 'ok', 'pair_count': 2, 'sample_indices': [1, []]},
    {'dataset_fingerprint': 'ok', 'pair_count': 2, 'sample_indices': [1, True]},
])
def test_alignment_fails_closed(report):
    with pytest.raises(ValueError):
        report_indices(report, TinyDataset())
