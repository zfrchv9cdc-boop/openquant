import hashlib
import json

import pytest

from research_g64_budget_evaluate import (
    validate_archive,
    validate_candidate_report,
)
from research_bnb_baseline import STSB_REVISION


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _archive(path, *, source_sha, group_size, raw_names=(), packed_count=1):
    path.write_bytes(b"packed checkpoint fixture")
    entries = [
        {"name": f"weight_{index}", "mode": "int4_groupwise", "group_size": group_size}
        for index in range(packed_count)
    ]
    manifest = {
        "format": "openquant-int4-checkpoint-v1",
        "source_sha256": source_sha,
        "entries": entries,
        "preserved_raw_names": sorted(raw_names),
    }
    path.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_validate_archive_checks_group_bytes_and_raw_inventory(tmp_path):
    source_hash = "a" * 64
    archive = tmp_path / "candidate.safetensors"
    _archive(archive, source_sha=source_hash, group_size=64,
             raw_names=("layer.0.weight",), packed_count=2)

    result = validate_archive(
        archive, source_hash, group_size=64, quantized_count=2,
        preserved_raw_names=("layer.0.weight",))

    assert result["group_size"] == 64
    assert result["quantized_tensor_count"] == 2
    assert result["preserved_raw_names"] == ["layer.0.weight"]
    assert result["total_checkpoint_manifest_bytes"] == (
        result["archive_bytes"] + result["manifest_bytes"])


@pytest.mark.parametrize(
    "source_hash,group_size,quantized_count,raw_names,error",
    [
        ("b" * 64, 64, 1, (), "source hash"),
        ("a" * 64, 32, 1, (), "group size"),
        ("a" * 64, 64, 2, (), "tensor count"),
        ("a" * 64, 64, 1, ("wrong.weight",), "preserved-weight list"),
    ],
)
def test_validate_archive_rejects_mismatched_artifact(
        tmp_path, source_hash, group_size, quantized_count, raw_names, error):
    archive = tmp_path / "candidate.safetensors"
    _archive(archive, source_sha="a" * 64, group_size=group_size,
             raw_names=raw_names, packed_count=1)

    with pytest.raises(ValueError, match=error):
        validate_archive(
            archive, source_hash, group_size=64, quantized_count=quantized_count,
            preserved_raw_names=())


def test_validate_candidate_report_binds_source_checkpoint_manifest_and_plan(tmp_path):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"fp32 source")
    source_hash = _sha(source)
    candidate = tmp_path / "candidate.safetensors"
    _archive(candidate, source_sha=source_hash, group_size=64,
             raw_names=("encoder.layer.0.attention.self.query.weight",), packed_count=38)
    report = {
        "source_sha256": source_hash,
        "checkpoint_sha256": _sha(candidate),
        "manifest_sha256": _sha(candidate.with_suffix(".json")),
        "dataset": "sentence-transformers/stsb",
        "dataset_revision": STSB_REVISION,
        "split": "train",
        "chosen": {"preserved_layers": ["encoder.layer.0.attention.self.query"]},
    }

    assert validate_candidate_report(report, source, candidate) == (
        source_hash, ["encoder.layer.0.attention.self.query.weight"])


def test_validate_candidate_report_rejects_changed_checkpoint(tmp_path):
    source = tmp_path / "model.safetensors"
    source.write_bytes(b"fp32 source")
    source_hash = _sha(source)
    candidate = tmp_path / "candidate.safetensors"
    _archive(candidate, source_sha=source_hash, group_size=64, packed_count=1)
    report = {
        "source_sha256": source_hash,
        "checkpoint_sha256": "0" * 64,
        "manifest_sha256": _sha(candidate.with_suffix(".json")),
        "dataset": "sentence-transformers/stsb",
        "dataset_revision": STSB_REVISION,
        "split": "train",
        "chosen": {"preserved_layers": []},
    }

    with pytest.raises(ValueError, match="checkpoint hash"):
        validate_candidate_report(report, source, candidate)
