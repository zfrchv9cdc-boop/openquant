"""Compare real bitsandbytes NF4 inference with OpenQuant INT4 group-64.

The script runs only after explicit CUDA checks in ``main``. Unit-testable
metrics and byte accounting do not require bitsandbytes or CUDA.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from scipy.stats import pearsonr, rankdata, spearmanr
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Linear,
    encode_sentences,
    load_fp32_reference,
)


DEFAULT_LAYERS = [f"encoder.layer.{i}.intermediate.dense" for i in (0, 2, 4, 5)]
STSB_REVISION = "ab7a5ac0e35aa22088bdcf23e7fd99b220e53308"
SICKR_REVISION = "b93b4e08b707e9c9bc478e543495c3ced0b9d81e"
BNB_VERSION = "0.50.2"
GROUP_SIZE = 64


def validate_layer_names(names):
    """Require exactly four distinct layer paths."""
    if not isinstance(names, (list, tuple)) or len(names) != 4:
        raise ValueError("exactly four layer names are required")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("layer names must be nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError("layer names must be unique")
    return list(names)


def pair_scores(embeddings):
    """Cosine scores for consecutive sentence-pair embedding rows."""
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional tensor")
    if embeddings.shape[0] < 6 or embeddings.shape[0] % 2:
        raise ValueError("at least three complete sentence pairs are required")
    if not torch.isfinite(embeddings).all().item():
        raise ValueError("embeddings must be finite")
    x = embeddings.detach().float().cpu()
    return (x[0::2] * x[1::2]).sum(dim=1).numpy().astype(np.float64, copy=False)


def _corr(metric, labels, scores):
    fn = pearsonr if metric == "pearson" else spearmanr
    result = fn(labels, scores)
    value = float(result.statistic)
    if not np.isfinite(value):
        raise ValueError(f"{metric} correlation is undefined")
    return value


def paired_metrics(labels, reference_embeddings, candidate_embeddings, *, seed=42, draws=2000):
    """Return STS metrics and paired score-drift summaries vs FP16 reference."""
    gold = np.asarray(labels, dtype=np.float64)
    ref = pair_scores(reference_embeddings)
    cand = pair_scores(candidate_embeddings)
    if gold.ndim != 1 or len(gold) < 3 or gold.shape != ref.shape or ref.shape != cand.shape:
        raise ValueError("labels and embeddings must contain matching complete pairs")
    if not np.isfinite(gold).all() or np.ptp(gold) == 0:
        raise ValueError("labels must be finite and nonconstant")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    drift = np.abs(cand - ref)
    delta_drift = cand - ref
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gold), size=(draws, len(gold)))
    bootstrap_mae = drift[idx].mean(axis=1)
    return {
        "pair_count": int(len(gold)),
        "pearson": _corr("pearson", gold, cand),
        "spearman": _corr("spearman", gold, cand),
        "reference_pearson": _corr("pearson", gold, ref),
        "reference_spearman": _corr("spearman", gold, ref),
        "pearson_delta_vs_fp16": _corr("pearson", gold, cand) - _corr("pearson", gold, ref),
        "spearman_delta_vs_fp16": _corr("spearman", gold, cand) - _corr("spearman", gold, ref),
        "paired_cosine_drift_mae": float(drift.mean()),
        "paired_cosine_drift_p95": float(np.quantile(drift, 0.95)),
        "paired_cosine_drift_mean_signed": float(delta_drift.mean()),
        "paired_cosine_drift_mean_bootstrap_95pct": [
            float(v) for v in np.quantile(bootstrap_mae, [0.025, 0.975])
        ],
        "cosine_scores": cand.tolist(),
    }


def paired_correlation_deltas(
    labels, baseline_scores, candidate_scores, *, seed=42, draws=2000, chunk_draws=32
):
    """Paired bootstrap CIs for candidate-minus-baseline Pearson/Spearman.

    Resamples pair rows jointly for labels and both methods. Chunking bounds
    index/rank workspaces to O(chunk_draws * pair_count).
    """
    arrays = [np.asarray(value, dtype=np.float64) for value in
              (labels, baseline_scores, candidate_scores)]
    if any(value.ndim != 1 or len(value) < 3 or value.shape != arrays[0].shape
           or not np.isfinite(value).all() for value in arrays):
        raise ValueError("expected matching finite one-dimensional pair scores")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    if isinstance(chunk_draws, bool) or not isinstance(chunk_draws, int) or chunk_draws < 1:
        raise ValueError("chunk_draws must be a positive integer")
    gold, base, cand = arrays
    if any(np.ptp(value) == 0 for value in arrays):
        raise ValueError("correlation is undefined for constant arrays")

    point_pearson = _corr("pearson", gold, cand) - _corr("pearson", gold, base)
    point_spearman = _corr("spearman", gold, cand) - _corr("spearman", gold, base)
    deltas_pearson = np.empty(draws, dtype=np.float64)
    deltas_spearman = np.empty(draws, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(gold)
    for start in range(0, draws, chunk_draws):
        count = min(chunk_draws, draws - start)
        idx = rng.integers(0, n, size=(count, n))
        y = gold[idx]
        b = base[idx]
        c = cand[idx]

        def row_pearson(a, z):
            ac = a - a.mean(axis=1, keepdims=True)
            zc = z - z.mean(axis=1, keepdims=True)
            denom = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(zc * zc, axis=1))
            return np.divide(np.sum(ac * zc, axis=1), denom,
                             out=np.full(count, np.nan), where=denom > 0)

        pearson_delta = row_pearson(y, c) - row_pearson(y, b)
        yrank = rankdata(y, axis=1, method="average")
        brank = rankdata(b, axis=1, method="average")
        crank = rankdata(c, axis=1, method="average")
        spearman_delta = row_pearson(yrank, crank) - row_pearson(yrank, brank)
        valid = np.isfinite(pearson_delta) & np.isfinite(spearman_delta)
        if not valid.all():
            raise ValueError("a bootstrap resample has undefined correlation")
        deltas_pearson[start : start + count] = pearson_delta
        deltas_spearman[start : start + count] = spearman_delta

    return {
        "direction": "candidate_minus_baseline",
        "baseline_pearson": _corr("pearson", gold, base),
        "candidate_pearson": _corr("pearson", gold, cand),
        "pearson_delta": float(point_pearson),
        "pearson_delta_bootstrap_95pct": [
            float(value) for value in np.quantile(deltas_pearson, [0.025, 0.975])
        ],
        "baseline_spearman": _corr("spearman", gold, base),
        "candidate_spearman": _corr("spearman", gold, cand),
        "spearman_delta": float(point_spearman),
        "spearman_delta_bootstrap_95pct": [
            float(value) for value in np.quantile(deltas_spearman, [0.025, 0.975])
        ],
        "pair_count": n,
        "bootstrap_draws": draws,
        "chunk_draws": chunk_draws,
        "seed": seed,
    }


def _normal_sentence(text):
    return " ".join(str(text).casefold().split())


def exclude_sentence_overlap(calibration, evaluation):
    """Exclude SICK-R pairs sharing exact normalized sentences with calibration."""
    seen = {_normal_sentence(row[key]) for row in calibration
            for key in ("sentence1", "sentence2")}
    kept = [row for row in evaluation
            if _normal_sentence(row["sentence1"]) not in seen
            and _normal_sentence(row["sentence2"]) not in seen]
    return kept, len(evaluation) - len(kept)


def sentence_components(rows):
    """Pair-index clusters connected by exact normalized sentence reuse."""
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for row in rows:
        union(_normal_sentence(row["sentence1"]), _normal_sentence(row["sentence2"]))
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(find(_normal_sentence(row["sentence1"])), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in groups.values()]


def component_correlation_deltas(labels, baseline, candidate, components, *, seed=42, draws=1000):
    """Paired Pearson/Spearman delta CIs resampling sentence-reuse components.

    Spearman ranking is recomputed within each cluster bootstrap sample. One
    replicate is materialized at a time, bounding temporary memory to O(pairs).
    """
    arrays = [np.asarray(value, dtype=np.float64)
              for value in (labels, baseline, candidate)]
    if any(value.ndim != 1 or len(value) < 3 or value.shape != arrays[0].shape
           or not np.isfinite(value).all() for value in arrays):
        raise ValueError("expected matching finite one-dimensional scores")
    if not components or any(len(group) == 0 for group in components):
        raise ValueError("need nonempty sentence components")
    all_indices = np.concatenate(components)
    if len(all_indices) != len(arrays[0]) or not np.array_equal(
            np.sort(all_indices), np.arange(len(arrays[0]))):
        raise ValueError("sentence components must partition every pair index exactly once")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    gold, base, cand = arrays
    def corr(kind, y, x):
        if np.ptp(y) == 0 or np.ptp(x) == 0:
            raise ValueError(f"{kind} correlation is undefined")
        return _corr(kind, y, x)
    point = {
        "pearson": corr("pearson", gold, cand) - corr("pearson", gold, base),
        "spearman": corr("spearman", gold, cand) - corr("spearman", gold, base),
    }
    rng = np.random.default_rng(seed)
    pearson_draws = []
    spearman_draws = []
    attempts = 0
    max_attempts = draws * 20
    while len(pearson_draws) < draws and attempts < max_attempts:
        attempts += 1
        chosen = rng.integers(0, len(components), size=len(components))
        indices = np.concatenate([components[int(i)] for i in chosen])
        y, b, c = gold[indices], base[indices], cand[indices]
        try:
            p_delta = corr("pearson", y, c) - corr("pearson", y, b)
            s_delta = corr("spearman", y, c) - corr("spearman", y, b)
        except ValueError:
            # Some cluster draws can contain only repeated identical components,
            # making correlation undefined; redraw rather than report NaNs.
            continue
        pearson_draws.append(p_delta)
        spearman_draws.append(s_delta)
    if len(pearson_draws) != draws:
        raise ValueError("too many degenerate component bootstrap samples")
    pearson_draws = np.asarray(pearson_draws, dtype=np.float64)
    spearman_draws = np.asarray(spearman_draws, dtype=np.float64)
    return {
        "direction": "candidate_minus_baseline",
        "pearson_delta": float(point["pearson"]),
        "pearson_delta_component_bootstrap_95pct": [
            float(value) for value in np.quantile(pearson_draws, [0.025, 0.975])],
        "spearman_delta": float(point["spearman"]),
        "spearman_delta_component_bootstrap_95pct": [
            float(value) for value in np.quantile(spearman_draws, [0.025, 0.975])],
        "pair_count": int(len(gold)),
        "component_count": int(len(components)),
        "bootstrap_draws": draws,
        "bootstrap_attempts_including_degenerate": attempts,
        "seed": seed,
        "resampling_unit": "connected components of exact normalized sentence reuse",
    }


def _tensor_bytes(value):
    if not isinstance(value, torch.Tensor):
        raise TypeError("state dictionary values must be tensors")
    return int(value.numel() * value.element_size())


def bnb_quant_state_bytes(state_dict):
    """Count serialized bitsandbytes QuantState tensors by component.

    Uses ``Linear4bit.state_dict()`` output, which includes the packed
    quantization metadata tensor as well as absmax/codebook and nested state.
    Thus nested offset and scalar metadata serialized inside the packed tensor
    are counted too. Non-quant-state tensors are rejected to avoid omissions.
    """
    components = {
        "primary_absmax": 0,
        "primary_codebook": 0,
        "nested_absmax": 0,
        "nested_codebook": 0,
        "packed_metadata": 0,
        "other_quant_state": 0,
    }
    tensor_count = 0
    for name, value in state_dict.items():
        if name in ("weight", "bias"):
            continue
        if name == "weight.absmax":
            bucket = "primary_absmax"
        elif name == "weight.quant_map":
            bucket = "primary_codebook"
        elif name == "weight.nested_absmax":
            bucket = "nested_absmax"
        elif name == "weight.nested_quant_map":
            bucket = "nested_codebook"
        elif name.startswith("weight.quant_state.bitsandbytes__"):
            bucket = "packed_metadata"
        elif name.startswith("weight.quant_state."):
            bucket = "other_quant_state"
        else:
            continue
        size = _tensor_bytes(value)
        tensor_count += 1
        components[bucket] += size
    if tensor_count == 0:
        raise ValueError("no serialized bitsandbytes quant_state tensors found")
    components["total"] = sum(components.values())
    components["tensor_count"] = tensor_count
    return components


def bnb_module_storage(module):
    """Count exact per-layer serialized weight, quant state, and bias bytes."""
    state = module.state_dict()
    weight = state.get("weight")
    bias = state.get("bias")
    if weight is None or getattr(module.weight, "quant_state", None) is None:
        raise ValueError("bitsandbytes layer is not actually quantized")
    quant = bnb_quant_state_bytes(state)
    weight_bytes = _tensor_bytes(weight)
    bias_bytes = 0 if bias is None else _tensor_bytes(bias)
    return {
        "packed_weight_bytes": weight_bytes,
        "quant_state": quant,
        "bias_bytes": bias_bytes,
        "total_layer_bytes": weight_bytes + quant["total"] + bias_bytes,
    }


def openquant_module_storage(q, bias):
    """Count OpenQuant packed payload, FP32 scales, and the retained bias."""
    if not hasattr(q, "data") or not hasattr(q, "scales"):
        raise TypeError("q must be an OpenQuant Groupwise4 object")
    bias_bytes = 0 if bias is None else _tensor_bytes(bias)
    payload = int(q.data.nbytes)
    scales = int(q.scales.nbytes)
    return {
        "packed_weight_bytes": payload,
        "scale_bytes": scales,
        "bias_bytes": bias_bytes,
        "total_layer_bytes": payload + scales + bias_bytes,
    }


def tokenize_batches(tokenizer, rows, batch_size, max_length):
    """Tokenize once so every model variant consumes identical CPU tensors."""
    texts = [text for row in rows for text in (row["sentence1"], row["sentence2"])]
    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batches.append({key: value.cpu() for key, value in encoded.items()})
    return batches


@torch.inference_mode()
def encode_batches(model, batches, device):
    values = []
    for batch in batches:
        moved = {key: value.to(device) for key, value in batch.items()}
        values.append(encode_sentences(model, moved).float().cpu())
    if not values:
        raise ValueError("no tokenized batches")
    result = torch.cat(values)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("model produced nonfinite embeddings")
    return result


def time_full_inference(model, batches, *, repeats=5, warmups=1):
    """Wall-time repeated full-validation forwards, including H2D copies.

    Tokenization is excluded because the same cached token batches are reused
    for each method. Synchronization brackets every measurement.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 3:
        raise ValueError("repeats must be an integer >= 3")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be a nonnegative integer")
    def forward_only():
        outputs = []
        with torch.inference_mode():
            for batch in batches:
                moved = {key: value.to("cuda") for key, value in batch.items()}
                outputs.append(encode_sentences(model, moved))
        return outputs

    for _ in range(warmups):
        forward_only()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        forward_only()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "scope": "full_validation_model_forward_with_host_to_device_copies_no_output_copy",
        "tokenization_included": False,
        "output_copy_to_host_included": False,
        "warmups": warmups,
        "repeats": repeats,
        "samples_ms": samples,
        "median_ms": float(np.median(samples)),
        "minimum_ms": float(np.min(samples)),
        "maximum_ms": float(np.max(samples)),
    }


@contextmanager
def replace_selected(model, names, factory):
    """Temporarily replace four Linear modules and restore them on every exit."""
    names = validate_layer_names(names)
    saved = []
    try:
        for name in names:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if type(original) is not torch.nn.Linear:
                raise TypeError(f"{name} must be a standard torch.nn.Linear")
            replacement = factory(name, original)
            if replacement is original:
                raise ValueError("replacement factory returned the original layer")
            saved.append((parent, attr, original))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(saved):
            setattr(parent, attr, original)


def import_bnb(package_root):
    """Import the requested isolated package root without installing it."""
    root = Path(package_root).expanduser().resolve()
    if not (root / "bitsandbytes").is_dir():
        raise ValueError("package root must contain the bitsandbytes directory")
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    import bitsandbytes as bnb

    if bnb.__version__ != BNB_VERSION:
        raise RuntimeError(f"expected bitsandbytes {BNB_VERSION}; found {bnb.__version__}")
    return bnb


def make_bnb_factory(bnb, *, device, double_quant=True):
    """Create NF4 Linear4bit layers from the FP16 source tensors."""
    def factory(_name, original):
        layer = bnb.nn.Linear4bit(
            original.in_features,
            original.out_features,
            bias=original.bias is not None,
            compute_dtype=torch.float16,
            compress_statistics=double_quant,
            quant_type="nf4",
            quant_storage=torch.uint8,
            device="cpu",
        )
        # Match OpenQuant's FP16 source/bias exactly before Params4bit quantizes
        # on CUDA. A default-constructed Linear4bit is FP32; loading FP16 into
        # it without this cast silently upcasts weights and biases.
        layer = layer.to(dtype=original.weight.dtype)
        if layer.weight.dtype != original.weight.dtype:
            raise RuntimeError("bitsandbytes scratch layer did not retain FP16 source dtype")
        source = {"weight": original.weight.detach().cpu()}
        if original.bias is not None:
            source["bias"] = original.bias.detach().cpu()
        layer.load_state_dict(source, strict=True)
        layer = layer.to(device).eval()
        state = getattr(layer.weight, "quant_state", None)
        if (state is None or state.quant_type != "nf4" or state.blocksize != GROUP_SIZE
                or state.dtype != original.weight.dtype):
            raise RuntimeError("bitsandbytes did not create the required NF4 block-64 layer")
        if layer.bias is not None and layer.bias.dtype != original.bias.dtype:
            raise RuntimeError("bitsandbytes bias dtype differs from the FP16 reference")
        if layer.compute_dtype != torch.float16:
            raise RuntimeError("bitsandbytes layer is not using FP16 compute")
        return layer
    return factory


def make_openquant_factory(*, device, group_size=GROUP_SIZE):
    if group_size != GROUP_SIZE:
        raise ValueError("this baseline requires OpenQuant group size 64")

    def factory(_name, original):
        q = quantize_int4_groupwise(
            original.weight.detach().float().cpu().numpy(), group_size
        )
        layer = PackedInt4Linear(original, q.data, q.scales, q.shape, q.group_size)
        return layer.to(device).eval(), q

    return factory


def _make_openquant_replacer(model, names, device):
    packed = {}

    def factory(name, original):
        replacement, q = make_openquant_factory(device=device)(name, original)
        packed[name] = openquant_module_storage(q, original.bias)
        return replacement

    return factory, packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bnb-package-root", required=True,
                        help="directory containing bitsandbytes/; package is imported, not installed")
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--output", required=True,
                        help="new JSON report path; existing files are never overwritten")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--layers", nargs=4, default=DEFAULT_LAYERS)
    parser.add_argument("--evaluation", choices=("stsb-validation", "sickr-test"),
                        default="stsb-validation",
                        help="optional external SICK-R test evaluation")
    args = parser.parse_args()
    try:
        names = validate_layer_names(args.layers)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.batch < 1 or not 4 <= args.max_length <= 512
            or args.bootstrap_draws < 1 or args.timing_repeats < 3):
        parser.error("invalid batch, maximum length, or bootstrap draw count")
    if not torch.cuda.is_available():
        parser.error("CUDA is required; no fallback path is available")
    if torch.cuda.get_device_capability() != (12, 0):
        parser.error("this report is scoped to the RTX 5060 Ti SM120 baseline")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new path")
    source = Path(args.source)
    if not source.is_file():
        parser.error("local MiniLM safetensors checkpoint is missing")

    bnb = import_bnb(args.bnb_package_root)
    required = {"sentence1", "sentence2", "score"}
    calibration_indices = None
    calibration_fingerprint = None
    overlap_removed = 0
    pair_count_before_filter = None
    if args.evaluation == "stsb-validation":
        dataset = load_dataset(
            "sentence-transformers/stsb", revision=STSB_REVISION, split="validation"
        )
        if not required.issubset(dataset.column_names) or len(dataset) < 3:
            raise ValueError("unexpected or insufficient STS-B validation data")
        rows = list(dataset)
        dataset_name, dataset_revision, dataset_split = (
            "sentence-transformers/stsb", STSB_REVISION, "validation")
        dataset_fingerprint = dataset._fingerprint
    else:
        train = load_dataset("sentence-transformers/stsb", revision=STSB_REVISION, split="train")
        dataset = load_dataset("mteb/sickr-sts", revision=SICKR_REVISION, split="test")
        if not required.issubset(dataset.column_names) or len(dataset) < 3:
            raise ValueError("unexpected or insufficient pinned SICK-R test data")
        pair_count_before_filter = len(dataset)
        calibration_indices = sorted(random.Random(args.seed).sample(range(len(train)), 128))
        calibration = [train[index] for index in calibration_indices]
        rows, overlap_removed = exclude_sentence_overlap(calibration, list(dataset))
        if len(rows) < 3:
            raise ValueError("too few SICK-R pairs remain after exact overlap exclusion")
        dataset_name, dataset_revision, dataset_split = "mteb/sickr-sts", SICKR_REVISION, "test"
        dataset_fingerprint = dataset._fingerprint
        calibration_fingerprint = train._fingerprint
    if not required.issubset(dataset.column_names):
        raise ValueError("dataset schema is missing sentence1, sentence2, or score")
    labels = [float(row["score"]) for row in rows]
    if not np.isfinite(labels).all():
        raise ValueError("STS-B labels must be finite")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch, args.max_length)

    model = load_fp32_reference(source).to(device="cuda", dtype=torch.float16).eval()
    for name in names:
        module = model.get_submodule(name)
        if type(module) is not torch.nn.Linear:
            parser.error(f"selected path is not a standard Linear layer: {name}")
        if module.in_features % GROUP_SIZE:
            parser.error(f"selected input dimension is not divisible by group size 64: {name}")

    with torch.inference_mode():
        reference = encode_batches(model, batches, "cuda")
    fp16_timing = time_full_inference(
        model, batches, repeats=args.timing_repeats
    )

    results = {}
    open_factory, openquant_bytes = _make_openquant_replacer(model, names, "cuda")
    with replace_selected(model, names, open_factory):
        with torch.inference_mode():
            openquant_embeddings = encode_batches(model, batches, "cuda")
        openquant_timing = time_full_inference(
            model, batches, repeats=args.timing_repeats
        )
    results["openquant_int4_group64"] = {
        "layers": openquant_bytes,
        "selected_layer_bytes": sum(x["total_layer_bytes"] for x in openquant_bytes.values()),
        "quality": paired_metrics(
            labels, reference, openquant_embeddings, seed=args.seed, draws=args.bootstrap_draws
        ),
        "timing": openquant_timing,
    }

    bnb_storage = {}
    bnb_factory = make_bnb_factory(bnb, device="cuda", double_quant=True)
    with replace_selected(model, names, bnb_factory):
        for name in names:
            bnb_storage[name] = bnb_module_storage(model.get_submodule(name))
        with torch.inference_mode():
            bnb_embeddings = encode_batches(model, batches, "cuda")
        bnb_timing = time_full_inference(
            model, batches, repeats=args.timing_repeats
        )
    results["bitsandbytes_nf4_double_quant_fp16"] = {
        "layers": bnb_storage,
        "selected_layer_bytes": sum(x["total_layer_bytes"] for x in bnb_storage.values()),
        "quality": paired_metrics(
            labels, reference, bnb_embeddings, seed=args.seed, draws=args.bootstrap_draws
        ),
        "timing": bnb_timing,
    }

    openq_drift = np.abs(pair_scores(openquant_embeddings) - pair_scores(reference))
    bnb_drift = np.abs(pair_scores(bnb_embeddings) - pair_scores(reference))
    if args.evaluation == "sickr-test":
        components = sentence_components(rows)
        paired_quality_delta = component_correlation_deltas(
            labels,
            pair_scores(openquant_embeddings),
            pair_scores(bnb_embeddings),
            components,
            seed=args.seed,
            draws=args.bootstrap_draws,
        )
    else:
        paired_quality_delta = paired_correlation_deltas(
            labels,
            pair_scores(openquant_embeddings),
            pair_scores(bnb_embeddings),
            seed=args.seed,
            draws=args.bootstrap_draws,
            chunk_draws=32,
        )
    improvement = openq_drift - bnb_drift
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(improvement), size=(args.bootstrap_draws, len(improvement)))
    delta_ci = np.quantile(improvement[indices].mean(axis=1), [0.025, 0.975])
    report = {
        "status": "measured_cuda_model_evaluation",
        "model": MODEL_ID,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "evaluation": args.evaluation,
        "dataset": dataset_name,
        "dataset_revision": dataset_revision,
        "split": dataset_split,
        "dataset_fingerprint": dataset_fingerprint,
        "pair_count": len(rows),
        "layers": names,
        "precision": "shared FP16 backbone/inputs/compute; only the selected four Linear weights are quantized",
        "bnb": {"version": bnb.__version__, "quant_type": "nf4", "blocksize": GROUP_SIZE,
                "compute_dtype": "float16", "double_quant": True},
        "openquant": {"format": "symmetric signed INT4", "group_size": GROUP_SIZE,
                      "scale_dtype": "float32"},
        "tokenization": {"padding": "max_length", "truncation": True,
                         "max_length": args.max_length, "batch_size": args.batch,
                         "tokenized_once_and_reused": True},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "fp16_reference_timing": fp16_timing,
        "results": results,
        **({
            "calibration_dataset": "sentence-transformers/stsb",
            "calibration_revision": STSB_REVISION,
            "calibration_split": "train",
            "calibration_fingerprint": calibration_fingerprint,
            "calibration_indices_used_only_for_overlap_exclusion": calibration_indices,
            "evaluation_pairs_before_exact_overlap_filter": pair_count_before_filter,
            "exact_sentence_overlap_pairs_removed": overlap_removed,
            "sentence_component_count": len(components),
            "largest_sentence_component_pairs": max(len(group) for group in components),
        } if args.evaluation == "sickr-test" else {}),
        "paired_drift_improvement_bnb_minus_openquant": {
            "mean_abs_cosine_drift_reduction": float(improvement.mean()),
            "bootstrap_95pct": [float(v) for v in delta_ci],
            "positive_means_bnb_is_closer_to_fp16_cosines": True,
        },
        "paired_labeled_correlation_delta_bnb_minus_openquant": paired_quality_delta,
        "caveat": (
            ("SICK-R test is pinned and external to the sampled STS-B training sentences used only for "
             "exact normalized overlap exclusion. Its component bootstrap preserves exact sentence reuse, "
             "but not paraphrase or broader semantic dependence. This remains one model and one test split. "
             if args.evaluation == "sickr-test" else
             "STS-B validation is used for evaluation and may have informed earlier experiments. "
             "The interval resamples pairs independently despite shared sentence/dependency structure. ")
            + "This is a four-layer intervention; it does not establish whole-model quantization quality, "
              "speedup, or generalization to further untouched datasets."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        "pair_count": len(rows),
        "selected_layer_bytes": {name: value["selected_layer_bytes"] for name, value in results.items()},
        "quality_summary": {
            name: {key: value["quality"][key] for key in (
                "pearson", "spearman", "pearson_delta_vs_fp16", "spearman_delta_vs_fp16",
                "paired_cosine_drift_mae", "paired_cosine_drift_mean_bootstrap_95pct",
            )}
            for name, value in results.items()
        },
        "timing_medians_ms": {"fp16_reference": fp16_timing["median_ms"],
                              **{name: value["timing"]["median_ms"] for name, value in results.items()}},
        "report": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
