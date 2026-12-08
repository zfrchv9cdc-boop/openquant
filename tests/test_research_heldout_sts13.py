import json

import pytest

import research_heldout_sts13 as heldout


class Rows(list):
    def __init__(self, values, fingerprint):
        super().__init__(values)
        self._fingerprint = fingerprint


def pair(a, b, score=0.5):
    return {"sentence1": a, "sentence2": b, "score": score}


def test_build_audit_filters_exact_casefolded_whitespace_overlaps():
    evaluation = Rows([
        pair("Novel sentence A", "Novel sentence B"),
        pair("  MATCH   ME ", "Novel sentence C"),
        pair("Novel sentence D", "Novel sentence E"),
        pair("Novel sentence E", "Novel sentence F"),
    ] * 375, "sts13-fingerprint")
    exclusions = [Rows([pair("match me", "Already exposed")], f"exclude-{i}")
                  for i in range(6)]

    audit = heldout.build_audit(evaluation, exclusions, min_eligible=1)

    assert audit["eligible_indices"][:6] == [0, 2, 3, 4, 6, 7]
    assert audit["total_pairs"] == 1500
    assert audit["eligible_pairs"] == 1125
    assert audit["excluded_pairs"] == 375
    assert audit["exclusion_datasets"][0]["revision"] == heldout.STSB_REVISION
    assert len(audit["eligible_indices_sha256"]) == 64


def test_build_audit_rejects_missing_exclusion_split():
    evaluation = Rows([pair(f"a{i}", f"b{i}") for i in range(1500)], "eval")
    with pytest.raises(ValueError, match="all six"):
        heldout.build_audit(evaluation, [])


def test_build_audit_rejects_invalid_row_count_or_too_few_eligible():
    exclusions = [Rows([], f"exclude-{i}") for i in range(6)]
    with pytest.raises(ValueError, match="1500"):
        heldout.build_audit(Rows([pair("a", "b")], "eval"), exclusions)

    rows = [pair(f"shared-{i}", f"other-{i}") for i in range(1500)]
    evaluation = Rows(rows, "eval")
    exclusions[0].extend(pair(f"shared-{i}", f"seen-{i}") for i in range(1500))
    with pytest.raises(ValueError, match="too few"):
        heldout.build_audit(evaluation, exclusions)


def test_validate_frozen_audit_checks_exact_protocol(tmp_path):
    expected = {"dataset": heldout.STS13_NAME, "indices": [1, 3, 4]}
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(expected), encoding="utf-8")
    digest = heldout.validate_frozen_audit(path, expected)
    assert len(digest) == 64
    with pytest.raises(ValueError, match="differs"):
        heldout.validate_frozen_audit(path, {"dataset": heldout.STS13_NAME, "indices": [1]})
