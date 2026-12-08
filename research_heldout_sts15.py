"""Freeze an exact-overlap-filtered STS15 evaluation set before model scoring.

This file records the evaluation protocol only. It never stores sentence text
and does not rule out paraphrase or model-pretraining exposure.
"""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

from research_bnb_baseline import sentence_components
from research_heldout_biosses import select_unseen_indices
from research_heldout_sts14 import (
    EXCLUSION_SPLITS as PREVIOUSLY_EXPOSED_SPLITS,
    STS14_NAME,
    STS14_REVISION,
)


STS15_NAME = "mteb/sts15-sts"
STS15_REVISION = "ae8e1ecbd3b3bcf5c1c8fd798290033715d98b93"
STS15_PAIR_COUNT = 3000
EXCLUSION_SPLITS = PREVIOUSLY_EXPOSED_SPLITS + (
    (STS14_NAME, STS14_REVISION, "test"),
)
OFFICIAL_TASK_PAGE = "https://alt.qcri.org/semeval2015/task2/index.php?id=semantic-textual-similarity-for-english"
OFFICIAL_TASK_PAPER = "https://aclanthology.org/S15-2045/"


def build_audit(evaluation, exclusions, *, min_eligible=500):
    """Build a deterministic, score-blind audit from pinned dataset objects."""
    if len(evaluation) != STS15_PAIR_COUNT:
        raise ValueError("pinned STS15 test split must contain exactly 3000 pairs")
    if len(exclusions) != len(EXCLUSION_SPLITS):
        raise ValueError("all eight previously exposed dataset splits are required")
    indices = select_unseen_indices(evaluation, exclusions)
    if len(indices) < min_eligible:
        raise ValueError("too few STS15 pairs remain after exact-overlap filtering")

    encoded_indices = json.dumps(indices, separators=(",", ":")).encode("ascii")
    rows = [evaluation[index] for index in indices]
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
        "dataset": STS15_NAME,
        "revision": STS15_REVISION,
        "split": "test",
        "fingerprint": evaluation._fingerprint,
        "total_pairs": len(evaluation),
        "eligible_pairs": len(indices),
        "excluded_pairs": len(evaluation) - len(indices),
        "eligible_component_count": len(sentence_components(rows)),
        "eligible_indices": indices,
        "eligible_indices_sha256": hashlib.sha256(encoded_indices).hexdigest(),
        "exact_overlap_normalization": "casefold plus collapsed whitespace",
        "exclusion_datasets": provenance,
        "source_provenance": {
            "mteb_dataset_card": "https://huggingface.co/datasets/mteb/sts15-sts",
            "official_task_page": OFFICIAL_TASK_PAGE,
            "official_task_paper": OFFICIAL_TASK_PAPER,
            "dataset_card_reference_note": (
                "The MTEB card describes the SemEval 2015 STS dataset and 3000 "
                "test rows, but its generated reference points to S15-2010, "
                "a participating system paper. The official SemEval Task 2 "
                "page and overview paper S15-2045 were checked separately."
            ),
            "dataset_card_license": "unknown",
        },
        "limitations": (
            "Exact normalized string overlap only; paraphrases, benchmark "
            "contamination outside the audited datasets, and model pretraining "
            "exposure remain possible. The report stores no raw sentence text."
        ),
    }


def load_heldout():
    """Load pinned STS15 and all eight splits previously exposed in this study."""
    evaluation = load_dataset(STS15_NAME, revision=STS15_REVISION, split="test")
    exclusions = [
        load_dataset(name, revision=revision, split=split)
        for name, revision, split in EXCLUSION_SPLITS
    ]
    audit = build_audit(evaluation, exclusions)
    return evaluation, audit["eligible_indices"], audit


def validate_frozen_audit(path, actual):
    """Require a frozen score-blind protocol file to match live pinned data."""
    raw = Path(path).read_bytes()
    expected = json.loads(raw.decode("utf-8"))
    if expected != actual:
        raise ValueError("STS15 overlap audit differs from the frozen protocol")
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="new audit JSON path")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    _, _, audit = load_heldout()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    summary_keys = (
        "dataset", "revision", "split", "fingerprint", "total_pairs",
        "eligible_pairs", "excluded_pairs", "eligible_component_count",
        "eligible_indices_sha256",
    )
    print(json.dumps({key: audit[key] for key in summary_keys}, indent=2))
    print("Audit:", output)


if __name__ == "__main__":
    main()
