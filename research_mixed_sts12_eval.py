"""Evaluate mixed MiniLM checkpoints on the pinned, previously unused STS12 test split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID
from research_bnb_baseline import (
    STSB_REVISION,
    component_correlation_deltas,
    exclude_sentence_overlap,
    pair_scores,
    sentence_components,
    tokenize_batches,
)
from research_mixed_checkpoint_eval import (
    evaluate_quality_and_memory,
    sha256_file,
)


STS12_NAME = "mteb/sts12-sts"
STS12_REVISION = "3a51344839ec620dd3b753e0945bdf6c7e37af3e"
MIXED_VARIANTS = (
    "pairwise_planned",
    "independent_absolute_sum",
    "unmeasured_query3",
)
EXPECTED_RAW = {
    "pairwise_planned": "encoder.layer.0.attention.self.query.weight",
    "independent_absolute_sum": "encoder.layer.5.attention.self.query.weight",
    "unmeasured_query3": "encoder.layer.3.attention.self.query.weight",
}


def validate_variant_artifacts(variants, source_sha256):
    """Check each checkpoint belongs to this source and its declared variant."""
    expected = {"fp32", "fp16", "uniform_int4", *MIXED_VARIANTS}
    if set(variants) != expected:
        raise ValueError("variant mapping must contain exactly the declared model set")
    if variants["fp32"] is not None or variants["fp16"] is not None:
        raise ValueError("fp32 and fp16 variants must use the source checkpoint")

    for name in ("uniform_int4", *MIXED_VARIANTS):
        archive = Path(variants[name])
        if not archive.is_file():
            raise FileNotFoundError(archive)
        manifest_path = archive.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != "openquant-int4-checkpoint-v1":
            raise ValueError(name + " has an unrecognized checkpoint format")
        if manifest.get("source_sha256") != source_sha256:
            raise ValueError(name + " was packed from a different source checkpoint")
        if name in MIXED_VARIANTS:
            research_path = archive.with_name(archive.stem + ".research.json")
            research = json.loads(research_path.read_text(encoding="utf-8"))
            if research.get("variant") != name:
                raise ValueError(name + " checkpoint does not match its conversion report")
            if research.get("preserved_weight_tensor_names") != [EXPECTED_RAW[name]]:
                raise ValueError(name + " preserves an unexpected FP32 matrix")
            if research.get("checkpoint_sha256") != sha256_file(archive):
                raise ValueError(name + " checkpoint checksum differs from its conversion report")
            if research.get("manifest_sha256") != sha256_file(manifest_path):
                raise ValueError(name + " manifest checksum differs from its conversion report")
    return True


def prepare_test_rows(calibration_rows, test_rows):
    """Remove exact normalized sentence overlap and require a usable test set."""
    rows, removed = exclude_sentence_overlap(calibration_rows, test_rows)
    if len(rows) < 3:
        raise ValueError("fewer than three STS12 test pairs remain after overlap filtering")
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if not np.isfinite(labels).all() or np.ptp(labels) == 0:
        raise ValueError("STS12 labels must be finite and nonconstant")
    return rows, removed


def json_score_vector(values):
    """Convert a finite one-dimensional score vector to JSON-native floats."""
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("pair scores must be a finite one-dimensional array")
    return scores.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-report", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--uniform-int4", default="models/minilm/minilm_int4_g32.safetensors")
    parser.add_argument("--pairwise-checkpoint", required=True)
    parser.add_argument("--independent-checkpoint", required=True)
    parser.add_argument("--unmeasured-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1207)
    parser.add_argument("--min-free-mb", type=int, default=2048)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA is required for executable mixed-model evaluation")
    if (args.batch_size < 1 or not 4 <= args.max_length <= 512
            or args.draws < 1 or args.min_free_mb < 0):
        parser.error("invalid batch, sequence length, bootstrap, or memory settings")

    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new report path")
    source = Path(args.source)
    calibration_path = Path(args.calibration_report)
    validation = json.loads(calibration_path.read_text(encoding="utf-8"))
    if validation.get("status") != "heldout_dense_fp32_intervention_not_packed_runtime":
        parser.error("calibration report status is not recognized")
    if (validation.get("dataset") != "sentence-transformers/stsb"
            or validation.get("calibration_split") != "train"):
        raise ValueError("calibration report is not from the expected STS-B train split")
    source_sha256 = sha256_file(source)
    if source_sha256 != validation.get("checkpoint_sha256"):
        raise ValueError("source checkpoint differs from the frozen calibration report")

    variants = {
        "fp32": None,
        "fp16": None,
        "uniform_int4": Path(args.uniform_int4),
        "pairwise_planned": Path(args.pairwise_checkpoint),
        "independent_absolute_sum": Path(args.independent_checkpoint),
        "unmeasured_query3": Path(args.unmeasured_checkpoint),
    }
    validate_variant_artifacts(variants, source_sha256)

    calibration = load_dataset(
        "sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    calibration_indices = validation.get("calibration_indices")
    if not isinstance(calibration_indices, list) or not calibration_indices:
        raise ValueError("calibration report lacks explicit STS-B train indices")
    if any(isinstance(i, bool) or not isinstance(i, int)
           or i < 0 or i >= len(calibration) for i in calibration_indices):
        raise ValueError("calibration report contains invalid STS-B train indices")
    calibration_rows = [calibration[index] for index in calibration_indices]

    dataset = load_dataset(STS12_NAME, revision=STS12_REVISION, split="test")
    if not {"sentence1", "sentence2", "score"}.issubset(dataset.column_names):
        raise ValueError("unexpected pinned STS12 dataset schema")
    rows, overlap_removed = prepare_test_rows(calibration_rows, list(dataset))
    labels = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    components = sentence_components(rows)
    if torch.cuda.mem_get_info()[0] < args.min_free_mb * 1024 * 1024:
        parser.error("insufficient free GPU memory")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch_size, args.max_length)
    measured = {}
    for name, archive in variants.items():
        measured[name] = evaluate_quality_and_memory(
            name, archive, source, batches, rows, "cuda")
        print("completed STS12 quality and memory", name, flush=True)

    fp32_scores = measured["fp32"]["pair_scores"]
    int4_scores = measured["uniform_int4"]["pair_scores"]
    equal_size_control_scores = measured["unmeasured_query3"]["pair_scores"]
    quality = {}
    for name, result in measured.items():
        scores = result["pair_scores"]
        quality[name] = {
            **result["quality_vs_labels"],
            "delta_vs_fp32": component_correlation_deltas(
                labels, fp32_scores, scores, components,
                seed=args.seed, draws=args.draws),
        }
        if name != "uniform_int4":
            quality[name]["delta_vs_uniform_int4"] = component_correlation_deltas(
                labels, int4_scores, scores, components,
                seed=args.seed, draws=args.draws)
        if name in ("pairwise_planned", "independent_absolute_sum"):
            quality[name]["delta_vs_equal_size_unmeasured_query3"] = component_correlation_deltas(
                labels, equal_size_control_scores, scores, components,
                seed=args.seed, draws=args.draws)

    report = {
        "status": "exploratory_external_dataset_mixed_precision_evaluation",
        "model": MODEL_ID,
        "source_sha256": source_sha256,
        "calibration_report": str(calibration_path),
        "calibration_report_sha256": sha256_file(calibration_path),
        "calibration_dataset": "sentence-transformers/stsb",
        "calibration_dataset_revision": STSB_REVISION,
        "calibration_split": "train",
        "calibration_indices": calibration_indices,
        "evaluation_dataset": STS12_NAME,
        "evaluation_revision": STS12_REVISION,
        "evaluation_split": "test",
        "dataset_fingerprint": dataset._fingerprint,
        "evaluation_pairs_before_filter": len(dataset),
        "evaluation_pairs": len(rows),
        "exact_calibration_sentence_overlap_pairs_removed": overlap_removed,
        "sentence_component_count": len(components),
        "seed": args.seed,
        "bootstrap_draws": args.draws,
        "bootstrap_unit": "connected components of exact normalized sentence reuse",
        "batch_size_sentences": args.batch_size,
        "max_sequence_length": args.max_length,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "variants": {
            name: {
                "archive": str(path) if path is not None else None,
                "archive_sha256": sha256_file(path) if path is not None else None,
                "model_tensor_storage_bytes": measured[name]["model_unique_tensor_storage_bytes"],
                "peak_allocated_bytes_one_model_resident": measured[name]["peak_torch_allocated_bytes_one_model_resident"],
                "peak_increment_bytes": measured[name]["peak_increment_bytes"],
                "load_seconds": measured[name]["load_seconds_including_checkpoint_read"],
                "full_test_forward_wall_seconds": measured[name]["full_heldout_forward_wall_seconds"],
                "pair_scores": json_score_vector(measured[name]["pair_scores"]),
                "quality": quality[name],
            }
            for name, path in variants.items()
        },
        "limitations": (
            "STS12 test has not been used by the repository's prior model evaluations, and no STS12 "
            "scores were inspected before selecting these checkpoints. The planner itself was already "
            "explored on BIOSSES, so this is an external replication, not a pristine prospective study. "
            "Exact sentence overlap with the listed STS-B calibration rows is removed; paraphrases and "
            "dataset-level dependence may remain. The dataset card reports license unknown. Full-test "
            "wall times are single-pass diagnostic values, not latency benchmarks."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "evaluation_pairs": len(rows),
        "overlap_removed": overlap_removed,
        "spearman": {name: result["quality"]["spearman"]
                     for name, result in report["variants"].items()},
        "tensor_storage_bytes": {name: result["model_tensor_storage_bytes"]
                                 for name, result in report["variants"].items()},
    }, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
