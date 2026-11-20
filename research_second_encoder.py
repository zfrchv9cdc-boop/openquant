"""SICK-R packed INT4 clipping transfer check on a second compact encoder.

Activation importance is calibrated only on pinned STS-B train data. The
SICK-R test split is used once in full after exact sentence overlap filtering.
This tests the original and activation-weighted max-scale clipping formats on
three real intermediate Linear layers, with equal packed-array bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoTokenizer

from openquant.inference_v07 import PackedInt4Linear
from research_clipping_minilm import collect_importance
from research_minilm_sensitivity import sampled_rows
from research_packed_plan import tensor_bytes
from research_residual_sickr import (
    component_mean_interval,
    component_pearson_delta_interval,
    sentence_components,
    sentence_reuse_summary,
)
from research_task_eval import (
    STSB_REVISION,
    SICKR_REVISION,
    build_variants,
    exclude_exact_calibration_overlap,
    replace_packed,
    task_metrics,
)


MODEL_ID = "sentence-transformers/paraphrase-MiniLM-L3-v2"
MODEL_REVISION = "4ca70771034acceecb2e72475f72050fcdde4ddc"
DEFAULT_MODEL_DIR = Path(
    r"C:\Users\ahaya\.cache\huggingface\local-models\paraphrase-MiniLM-L3-v2"
)
LAYERS = [f"encoder.layer.{i}.intermediate.dense" for i in range(3)]
POOLING_CONFIG = "1_Pooling/config.json"


def resolve_layers(model):
    """Confirm the three expected BERT intermediate dense layers exist."""
    if int(getattr(model.config, "num_hidden_layers", -1)) != 3:
        raise ValueError("expected the pinned three-layer MiniLM encoder")
    for name in LAYERS:
        if type(model.get_submodule(name)) is not torch.nn.Linear:
            raise ValueError("expected an intermediate Linear layer: " + name)
    return list(LAYERS)


def mean_pool_normalize(hidden, attention_mask):
    """Sentence-Transformers mean pooling (non-padding tokens) then L2 normalize."""
    if hidden.ndim != 3 or attention_mask.ndim != 2 or hidden.shape[:2] != attention_mask.shape:
        raise ValueError("hidden states and attention mask shapes do not match")
    if not torch.isfinite(hidden).all() or not torch.isfinite(attention_mask).all():
        raise ValueError("pooling inputs must be finite")
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
    return F.normalize(pooled, p=2, dim=1)


def encode_rows(model, tokenizer, rows, device, batch, max_length):
    texts = [sentence for row in rows for sentence in (row["sentence1"], row["sentence2"])]
    result = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            tokens = tokenizer(
                texts[start:start + batch], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            hidden = model(**tokens).last_hidden_state
            result.append(mean_pool_normalize(hidden, tokens["attention_mask"]).float().cpu())
    return torch.cat(result)


def snapshot_manifest_hash(model_dir):
    """Hash the downloaded model/tokenizer/config files, excluding Hub metadata."""
    files = sorted(
        path for path in model_dir.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(model_dir).parts
    )
    if not files:
        raise FileNotFoundError("no model snapshot files in " + str(model_dir))
    digest = hashlib.sha256()
    manifest = []
    for path in files:
        relative = path.relative_to(model_dir).as_posix()
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.append({"path": relative, "sha256": file_hash, "bytes": path.stat().st_size})
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest(), manifest


def validate_pooling_config(model_dir):
    config_path = model_dir / POOLING_CONFIG
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("model pooling config differs from masked mean pooling")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--calibration-pairs", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=121)
    args = parser.parse_args()
    if args.calibration_pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512:
        parser.error("invalid calibration count, batch, or maximum length")
    if args.group_size < 2 or args.group_size % 2:
        parser.error("group size must be even and at least two")
    if not torch.cuda.is_available():
        parser.error("CUDA required for real packed execution")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    model_dir = args.model_dir
    if not model_dir.is_dir():
        parser.error("model snapshot missing: " + str(model_dir))
    pooling_config = validate_pooling_config(model_dir)
    snapshot_sha256, manifest = snapshot_manifest_hash(model_dir)

    train = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
    sick = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
    if not {"sentence1", "sentence2", "score"}.issubset(sick.column_names):
        raise ValueError("unexpected SICK-R schema")
    calibration_indices, calibration = sampled_rows(train, args.calibration_pairs, args.seed)
    evaluation, overlap_count = exclude_exact_calibration_overlap(calibration, list(sick))
    if len(evaluation) < 3:
        raise ValueError("too few SICK-R pairs remain after exact overlap filtering")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_dir, use_safetensors=True, local_files_only=True
    ).cuda().eval()
    layer_names = resolve_layers(model)
    if args.group_size < 2 or args.group_size % 2:
        parser.error("group size must be even and at least two")
    max_model_length = int(json.loads((model_dir / "sentence_bert_config.json").read_text(encoding="utf-8"))["max_seq_length"])
    if args.max_length > max_model_length:
        parser.error(f"max length exceeds model card limit {max_model_length}")

    calibration_started = time.perf_counter()
    importance = collect_importance(
        model, tokenizer, calibration, layer_names, args.batch, args.max_length
    )
    calibration_seconds = time.perf_counter() - calibration_started
    variants, byte_counts = build_variants(model, layer_names, importance, args.group_size)
    if byte_counts["baseline"] != byte_counts["activation_weighted_clipping"]:
        raise AssertionError("INT4 variants must use equal packed-array bytes")

    reference = encode_rows(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
    reference_metrics = task_metrics(evaluation, reference)
    reference_storage = tensor_bytes(model)
    results, scores, drifts, storage = {}, {}, {}, {}
    from openquant.research_sensitivity import pair_drift
    for method, quantized in variants.items():
        with replace_packed(model, quantized):
            storage[method] = tensor_bytes(model)
            embeddings = encode_rows(model, tokenizer, evaluation, "cuda", args.batch, args.max_length)
        metrics = task_metrics(evaluation, embeddings)
        drift = pair_drift(reference, embeddings)
        results[method] = {
            "pearson": metrics["pearson"],
            "spearman": metrics["spearman"],
            "pair_score_mae_vs_fp32": float(drift.mean()),
            "selected_weight_array_bytes": byte_counts[method],
            "model_tensor_storage_bytes": storage[method],
        }
        scores[method] = metrics["cosine_scores"]
        drifts[method] = drift
    if storage["activation_weighted_clipping"] > storage["baseline"]:
        raise ValueError("activation-weighted clipping exceeded baseline total tensor storage")

    labels = np.asarray([float(row["score"]) for row in evaluation], dtype=np.float64)
    components = sentence_components(evaluation)
    drift_reduction = drifts["baseline"] - drifts["activation_weighted_clipping"]
    pearson_delta = results["activation_weighted_clipping"]["pearson"] - results["baseline"]["pearson"]
    report = {
        "status": "experimental_second_encoder_packed_int4_external_task",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_snapshot_sha256": snapshot_sha256,
        "model_file_manifest": manifest,
        "pooling": "attention-mask mean over non-padding tokens; L2 normalize pooled vector",
        "pooling_config": pooling_config,
        "checkpoint_file": "model.safetensors",
        "checkpoint_sha256": next(row["sha256"] for row in manifest if row["path"] == "model.safetensors"),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "calibration_dataset": "sentence-transformers/stsb",
        "calibration_revision": STSB_REVISION,
        "calibration_split": "train",
        "calibration_fingerprint": train._fingerprint,
        "calibration_indices": calibration_indices,
        "evaluation_dataset": "mteb/sickr-sts",
        "evaluation_revision": SICKR_REVISION,
        "evaluation_split": "test",
        "evaluation_fingerprint": sick._fingerprint,
        "evaluation_pairs_before_overlap_filter": len(sick),
        "evaluation_pairs": len(evaluation),
        "exact_sentence_overlap_pairs_removed": overlap_count,
        **sentence_reuse_summary(evaluation),
        "seed": args.seed,
        "layers": layer_names,
        "batch": args.batch,
        "max_length": args.max_length,
        "group_size": args.group_size,
        "calibration_seconds": calibration_seconds,
        "equal_selected_weight_array_bytes": byte_counts,
        "fp32_model_tensor_storage_bytes": reference_storage,
        "reference_pearson": reference_metrics["pearson"],
        "reference_spearman": reference_metrics["spearman"],
        "results": results,
        "activation_weighted_minus_baseline_pearson": {
            "delta": float(pearson_delta),
            "sentence_component_bootstrap_95pct": component_pearson_delta_interval(
                labels, scores["baseline"], scores["activation_weighted_clipping"],
                components, seed=args.seed,
            ),
        },
        "baseline_minus_activation_weighted_drift": {
            "mean": float(drift_reduction.mean()),
            "sentence_component_bootstrap_95pct": component_mean_interval(
                drift_reduction, components, seed=args.seed,
            ),
        },
        "caveat": (
            "SICK-R test is external to STS-B calibration, but the dataset reuses sentences. "
            "Component bootstrap preserves exact sentence reuse; semantic paraphrase dependence can cross "
            "components and the largest component limits inference. No speed claim is measured."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"bytes": byte_counts, "results": results,
                      "pearson_delta": report["activation_weighted_minus_baseline_pearson"]}, indent=2))
    print("Report:", output)


if __name__ == "__main__":
    main()
