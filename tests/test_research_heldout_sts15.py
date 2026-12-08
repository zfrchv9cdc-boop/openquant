import hashlib
import json

import pytest

import research_heldout_sts15 as heldout


class Rows(list):
    def __init__(self, values, fingerprint):
        super().__init__(values)
        self._fingerprint = fingerprint


def pair(a, b, score=0.5):
    return {"sentence1": a, "sentence2": b, "score": score}


def evaluation_rows():
    rows = [pair(f"fresh sentence {i}", f"fresh second {i}") for i in range(3000)]
    for index in range(0, 3000, 5):
        rows[index]["sentence2"] = f"exposed sentence {index}"
    return Rows(rows, "sts15-fingerprint")


def empty_exclusions():
    return [Rows([], f"exclusion-{index}") for index in range(8)]


def test_build_audit_filters_normalized_text_and_records_provenance():
    evaluation = evaluation_rows()
    exclusions = empty_exclusions()
    exclusions[6].extend(
        pair(f"  EXPOSED   SENTENCE {index} ", "already seen")
        for index in range(0, 3000, 5)
    )

    audit = heldout.build_audit(evaluation, exclusions)

    assert audit["dataset"] == heldout.STS15_NAME
    assert audit["revision"] == heldout.STS15_REVISION
    assert audit["eligible_pairs"] == 2400
    assert audit["excluded_pairs"] == 600
    assert 0 not in audit["eligible_indices"]
    assert audit["eligible_indices_sha256"] == hashlib.sha256(
        json.dumps(audit["eligible_indices"], separators=(",", ":")).encode("ascii")
    ).hexdigest()
    assert len(audit["exclusion_datasets"]) == 8
    assert audit["source_provenance"]["official_task_paper"].endswith("S15-2045/")
    assert audit["source_provenance"]["dataset_card_license"] == "unknown"
    assert "no raw sentence text" in audit["limitations"]


def test_build_audit_requires_all_exposed_splits_and_expected_row_count():
    with pytest.raises(ValueError, match="eight"):
        heldout.build_audit(evaluation_rows(), empty_exclusions()[:-1])
    with pytest.raises(ValueError, match="3000"):
        heldout.build_audit(Rows([pair("a", "b")], "short"), empty_exclusions())


def test_build_audit_rejects_insufficient_unseen_pairs():
    evaluation = evaluation_rows()
    exclusions = empty_exclusions()
    exclusions[0].extend(
        pair(f"fresh sentence {index}", f"other {index}")
        for index in range(3000)
    )
    with pytest.raises(ValueError, match="too few"):
        heldout.build_audit(evaluation, exclusions)


def test_build_audit_rejects_malformed_sentences():
    evaluation = evaluation_rows()
    evaluation[0]["sentence1"] = "  "
    with pytest.raises(ValueError, match="invalid evaluation sentence"):
        heldout.build_audit(evaluation, empty_exclusions())


def test_validate_frozen_audit_requires_exact_payload(tmp_path):
    expected = {"dataset": heldout.STS15_NAME, "indices": [0, 2, 8]}
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(expected), encoding="utf-8")

    assert len(heldout.validate_frozen_audit(path, expected)) == 64
    with pytest.raises(ValueError, match="differs"):
        heldout.validate_frozen_audit(path, {"dataset": heldout.STS15_NAME, "indices": [0]})
