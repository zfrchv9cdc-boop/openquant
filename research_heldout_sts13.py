"""Freeze an exact-overlap-filtered STS13 evaluation set before model scoring.

The filter uses text only and removes pairs sharing either normalized sentence
with any STS-B, SICK-R, STS12, or BIOSSES split already used in OpenQuant
research. It does not rule out paraphrase or pretraining overlap.
"""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

from research_bnb_baseline import SICKR_REVISION, STSB_REVISION
from research_heldout_biosses import BIOSSES_NAME, BIOSSES_REVISION, select_unseen_indices
from research_mixed_sts12_eval import STS12_NAME, STS12_REVISION


STS13_NAME = "mteb/sts13-sts"
STS13_REVISION = "7e90230a92c190f1bf69ae9002b8cea547a64cca"
EXCLUSION_SPLITS = (
    ("sentence-transformers/stsb", STSB_REVISION, "train"),
    ("sentence-transformers/stsb", STSB_REVISION, "validation"),
    ("sentence-transformers/stsb", STSB_REVISION, "test"),
    ("mteb/sickr-sts", SICKR_REVISION, "test"),
    (STS12_NAME, STS12_REVISION, "test"),
    (BIOSSES_NAME, BIOSSES_REVISION, "test"),
)


def build_audit(evaluation, exclusions, *, min_eligible=500):
    """Build a deterministic score-blind audit from pinned dataset objects."""
    if len(evaluation) != 1500:
        raise ValueError("pinned STS13 test split must contain exactly 1500 pairs")
    if len(exclusions) != len(EXCLUSION_SPLITS):
        raise ValueError("all six pre-exposed evaluation splits are required")
    indices = select_unseen_indices(evaluation, exclusions)
    if len(indices) < min_eligible:
        raise ValueError("too few STS13 pairs remain after exact-overlap filtering")
    encoded_indices = json.dumps(indices, separators=(",", ":")).encode("ascii")
    provenance = [
        {
            "dataset": name,
            "revision": revision,
            "split": split,
            "fingerprint": data._fingerprint,
            "rows": len(data),
        }
        for (name, revision, split), data in zip(EXCLUSION_SPLITS, exclusions)
    ]
    return {
        "dataset": STS13_NAME,
        "revision": STS13_REVISION,
        "split": "test",
        "fingerprint": evaluation._fingerprint,
        "total_pairs": len(evaluation),
        "eligible_pairs": len(indices),
        "excluded_pairs": len(evaluation) - len(indices),
        "eligible_indices": indices,
        "eligible_indices_sha256": hashlib.sha256(encoded_indices).hexdigest(),
        "exact_overlap_normalization": "casefold plus collapsed whitespace",
        "exclusion_datasets": provenance,
        "selection_rule": "retain a pair only when neither sentence exactly matches any exclusion sentence",
        "limitations": "Exact text overlap only; paraphrases, benchmark contamination, and model pretraining exposure remain possible.",
    }


def load_heldout():
    """Load the immutable test split and all prior-use exclusion splits."""
    evaluation = load_dataset(STS13_NAME, revision=STS13_REVISION, split="test")
    exclusions = [
        load_dataset(name, revision=revision, split=split)
        for name, revision, split in EXCLUSION_SPLITS
    ]
    audit = build_audit(evaluation, exclusions)
    return evaluation, audit["eligible_indices"], audit


def validate_frozen_audit(path, actual):
    """Require the score-blind protocol file to match the loaded datasets."""
    raw = Path(path).read_bytes()
    expected = json.loads(raw.decode("utf-8"))
    if expected != actual:
        raise ValueError("STS13 overlap audit differs from the frozen protocol")
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="new audit JSON path")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    _, _, audit = load_heldout()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: audit[key] for key in (
        "dataset", "revision", "split", "fingerprint", "total_pairs",
        "eligible_pairs", "excluded_pairs", "eligible_indices_sha256")}, indent=2))
    print("Audit:", output)


if __name__ == "__main__":
    main()
