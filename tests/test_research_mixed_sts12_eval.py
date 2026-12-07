import hashlib
import json

import numpy as np
import pytest

from research_mixed_sts12_eval import (
    json_score_vector,
    prepare_test_rows,
    validate_variant_artifacts,
)


def test_prepare_test_rows_removes_exact_casefolded_calibration_overlap():
    calibration = [{"sentence1": "A Known Sentence", "sentence2": "Other"}]
    test = [
        {"sentence1": " a known   sentence ", "sentence2": "New one", "score": 1.0},
        {"sentence1": "Unique", "sentence2": "Different", "score": 2.0},
        {"sentence1": "Third", "sentence2": "Fourth", "score": 3.0},
        {"sentence1": "Fifth", "sentence2": "Sixth", "score": 4.0},
    ]
    rows, removed = prepare_test_rows(calibration, test)
    assert removed == 1
    assert [row["sentence1"] for row in rows] == ["Unique", "Third", "Fifth"]


def test_json_score_vector_is_json_native_and_validated():
    values = json_score_vector(np.array([0.125, 1.5]))
    assert values == [0.125, 1.5]
    assert json.loads(json.dumps(values)) == values
    with pytest.raises(ValueError):
        json_score_vector([float("nan")])
    with pytest.raises(ValueError):
        json_score_vector([[1.0, 2.0]])


@pytest.mark.parametrize("rows", [
    [],
    [{"sentence1": "A", "sentence2": "B", "score": 1.0}],
    [
        {"sentence1": "A", "sentence2": "B", "score": 1.0},
        {"sentence1": "B", "sentence2": "A", "score": 1.0},
        {"sentence1": "A", "sentence2": "B", "score": 1.0},
    ],
])
def test_prepare_test_rows_rejects_too_few_or_constant_remaining_labels(rows):
    with pytest.raises(ValueError):
        prepare_test_rows([], rows)


def test_variant_artifacts_validate_pinned_source_and_correct_variant(tmp_path):
    names = ["uniform_int4", "pairwise_planned", "independent_absolute_sum",
             "unmeasured_query3"]
    variants = {"fp32": None, "fp16": None}
    for name in names:
        archive = tmp_path / (name + ".safetensors")
        archive.write_bytes(b"weights")
        archive.with_suffix(".json").write_text(json.dumps({
            "format": "openquant-int4-checkpoint-v1", "source_sha256": "source"
        }))
        if name != "uniform_int4":
            preserved = {
                "pairwise_planned": "encoder.layer.0.attention.self.query.weight",
                "independent_absolute_sum": "encoder.layer.5.attention.self.query.weight",
                "unmeasured_query3": "encoder.layer.3.attention.self.query.weight",
            }[name]
            archive.with_name(archive.stem + ".research.json").write_text(json.dumps({
                "variant": name,
                "preserved_weight_tensor_names": [preserved],
                "checkpoint_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(
                    archive.with_suffix(".json").read_bytes()).hexdigest(),
            }))
        variants[name] = archive
    assert validate_variant_artifacts(variants, "source") is True


def test_variant_artifacts_reject_wrong_source_hash(tmp_path):
    variants = {"fp32": None, "fp16": None}
    for name in ["uniform_int4", "pairwise_planned", "independent_absolute_sum",
                 "unmeasured_query3"]:
        archive = tmp_path / (name + ".safetensors")
        archive.write_bytes(b"weights")
        archive.with_suffix(".json").write_text(json.dumps({
            "format": "openquant-int4-checkpoint-v1", "source_sha256": "different"
        }))
        if name != "uniform_int4":
            preserved = {
                "pairwise_planned": "encoder.layer.0.attention.self.query.weight",
                "independent_absolute_sum": "encoder.layer.5.attention.self.query.weight",
                "unmeasured_query3": "encoder.layer.3.attention.self.query.weight",
            }[name]
            archive.with_name(archive.stem + ".research.json").write_text(json.dumps({
                "variant": name, "preserved_weight_tensor_names": [preserved]
            }))
        variants[name] = archive
    with pytest.raises(ValueError, match="different source"):
        validate_variant_artifacts(variants, "source")
