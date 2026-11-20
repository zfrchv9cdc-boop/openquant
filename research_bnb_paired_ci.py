"""Compute CPU-only paired correlation CIs from a saved BnB benchmark report."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

from research_bnb_baseline import STSB_REVISION, paired_correlation_deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="existing benchmark JSON")
    parser.add_argument("--output", required=True, help="new report path; never overwritten")
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--chunk-draws", type=int, default=32)
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    if not source.is_file():
        parser.error("input benchmark report does not exist")
    if output.exists():
        parser.error("output exists; choose a new path")
    report = json.loads(source.read_text(encoding="utf-8"))
    if (report.get("dataset") != "sentence-transformers/stsb"
            or report.get("dataset_revision") != STSB_REVISION
            or report.get("split") != "validation"):
        parser.error("input report is not the expected pinned STS-B validation run")
    results = report.get("results", {})
    base_key = "openquant_int4_group64"
    candidate_key = "bitsandbytes_nf4_double_quant_fp16"
    try:
        base_scores = np.asarray(results[base_key]["quality"]["cosine_scores"], dtype=np.float64)
        candidate_scores = np.asarray(results[candidate_key]["quality"]["cosine_scores"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"benchmark report lacks method scores: {exc}")

    dataset = load_dataset(
        "sentence-transformers/stsb", revision=STSB_REVISION, split="validation"
    )
    if dataset._fingerprint != report.get("dataset_fingerprint"):
        parser.error("loaded dataset fingerprint differs from the benchmark report")
    if len(dataset) != len(base_scores) or len(dataset) != len(candidate_scores):
        parser.error("saved score arrays do not match the pinned validation dataset")
    labels = np.asarray([float(row) for row in dataset["score"]], dtype=np.float64)
    metrics = paired_correlation_deltas(
        labels,
        base_scores,
        candidate_scores,
        seed=args.seed,
        draws=args.draws,
        chunk_draws=args.chunk_draws,
    )
    result = {
        "status": "cpu_paired_bootstrap_from_saved_model_outputs",
        "source_report": str(source.resolve()),
        "source_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dataset": report["dataset"],
        "dataset_revision": STSB_REVISION,
        "split": "validation",
        "dataset_fingerprint": dataset._fingerprint,
        "pair_count": len(dataset),
        "baseline": base_key,
        "candidate": candidate_key,
        "metrics": metrics,
        "caveat": (
            "Resampling is paired by STS-B row, but rows are not independent: sentences may be shared. "
            "This is a descriptive interval on the explored validation split, not an untouched-test "
            "generalization interval."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"pair_count": len(dataset), "metrics": metrics,
                      "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
