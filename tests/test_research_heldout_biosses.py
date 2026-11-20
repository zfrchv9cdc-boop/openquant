import pytest
import json

for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)

import research_heldout_biosses as heldout


def row(a, b):
    # No scores: selecting the sample must not inspect labels.
    return {'sentence1': a, 'sentence2': b}


def test_normalized_overlap_on_either_side_is_removed():
    old = [[row('Existing sentence', 'Other sentence')]]
    new = [row(' existing  SENTENCE ', 'Novel'), row('New', 'other sentence'),
           row('New one', 'New two')]
    assert heldout.select_unseen_indices(new, old) == [2]


@pytest.mark.parametrize('data', [[row('', 'valid')], [row(None, 'valid')]])
def test_bad_evaluation_text_rejected(data):
    with pytest.raises(ValueError):
        heldout.select_unseen_indices(data, [])


def test_bad_exclusion_text_rejected():
    with pytest.raises(ValueError):
        heldout.select_unseen_indices([row('a', 'b')], [[row(' ', 'x')]])


def test_pinned_sample_records_indices_and_provenance(monkeypatch):
    class FakeData(list):
        _fingerprint = 'fake-fingerprint'

    evaluation = FakeData(row('first '+str(i), 'second '+str(i)) for i in range(100))
    calls = []

    def fake_load(name, *, revision, split):
        calls.append((name, revision, split))
        if name == heldout.BIOSSES_NAME:
            return evaluation
        return FakeData([row('first 1', 'not present')])

    monkeypatch.setattr(heldout, 'load_dataset', fake_load)
    dataset, indices, audit = heldout.load_heldout()
    assert dataset is evaluation
    assert len(indices) == 99 and 1 not in indices
    assert audit['sample_indices'] == indices
    assert audit['excluded_pairs'] == 1 and len(audit['sample_indices_sha256']) == 64
    assert calls == [(heldout.BIOSSES_NAME, heldout.BIOSSES_REVISION, 'test'), *heldout.EXCLUSION_SPLITS]


def test_heldout_rejects_too_few_or_changed_rows(monkeypatch):
    class FakeData(list):
        _fingerprint = 'fake'

    monkeypatch.setattr(heldout, 'load_dataset', lambda *a, **k: FakeData([row('a', 'b')]))
    with pytest.raises(ValueError, match='exactly 100'):
        heldout.load_heldout()


def test_frozen_audit_must_match(tmp_path):
    path = tmp_path / 'audit.json'
    path.write_text(json.dumps({'sample_indices': [0, 1]}), encoding='utf-8')
    assert len(heldout.validate_frozen_audit(path, {'sample_indices': [0, 1]})) == 64
    with pytest.raises(ValueError, match='differs'):
        heldout.validate_frozen_audit(path, {'sample_indices': [1, 0]})
