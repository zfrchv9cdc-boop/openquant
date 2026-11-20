"""Compare full-encoder OpenQuant INT4 and bitsandbytes NF4 checkpoints.

The comparison uses the repository's actual full MiniLM group-32 checkpoint,
all 37 BERT Linear layers, and one pinned STS-B validation evaluation. BNB
keeps embeddings, norms, and remaining tensors in FP16; the OpenQuant artifact
retains exactly the raw tensor dtypes declared by its manifest. Graph timing is
intentionally not claimed: this runner measures eager execution only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from datasets import load_dataset
from safetensors.torch import save as save_safetensors
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID,
    PackedInt4Embedding,
    PackedInt4Linear,
    encode_sentences,
    load_fp32_reference,
    load_packed_model,
)
from research_bnb_baseline import (
    BNB_VERSION,
    STSB_REVISION,
    SICKR_REVISION,
    bnb_module_storage,
    pair_scores,
    paired_metrics,
    paired_correlation_deltas,
    component_correlation_deltas,
    sentence_components,
    tokenize_batches,
    validate_layer_names,
)


OPENQUANT_FORMAT = "openquant-int4-checkpoint-v1"
GROUP_SIZE = 64
EXPECTED_LINEAR_COUNT = 37
DEFAULT_OPENQUANT = Path("models/minilm/minilm_int4_g32.safetensors")
DEFAULT_SOURCE = Path("models/minilm/model.safetensors")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_openquant_manifest(manifest, source_sha256):
    """Verify source provenance and full MiniLM quantization inventory."""
    if not isinstance(manifest, dict) or manifest.get("format") != OPENQUANT_FORMAT:
        raise ValueError("unsupported OpenQuant checkpoint manifest")
    if manifest.get("source_sha256") != source_sha256:
        raise ValueError("OpenQuant checkpoint was built from a different source")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("OpenQuant manifest has no tensor entries")
    compressed = [entry for entry in entries if entry.get("mode") == "int4_groupwise"]
    embeddings = [entry for entry in compressed if entry.get("name", "").startswith("embeddings.")]
    linears = [entry for entry in compressed if entry.get("name", "").startswith("encoder.layer.")
               or entry.get("name") == "pooler.dense.weight"]
    if (len(compressed) != 39 or len(embeddings) != 2
            or len(linears) != EXPECTED_LINEAR_COUNT):
        raise ValueError("OpenQuant artifact is not the expected 37-linear, 2-embedding full pack")
    if any(entry.get("group_size") != 32 for entry in compressed):
        raise ValueError("OpenQuant artifact is not the expected group-32 checkpoint")
    if manifest.get("quantized_count") != len(compressed):
        raise ValueError("OpenQuant manifest quantized_count does not match entries")
    return {
        "compressed_tensor_count": len(compressed),
        "packed_linear_count": len(linears),
        "packed_embedding_count": len(embeddings),
        "group_sizes": sorted({int(entry["group_size"]) for entry in compressed}),
    }


def model_tensor_storage_bytes(model):
    """Count distinct registered parameter/buffer storages (not CUDA allocator use)."""
    seen = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor is None or tensor.is_meta:
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


def serialized_state_report(model):
    """Measure exact in-memory SafeTensors serialization incl. all BNB metadata."""
    state = model.state_dict()
    cpu_state = {
        name: tensor.detach().to(device="cpu").contiguous().clone()
        for name, tensor in state.items()
    }
    payload = save_safetensors(cpu_state)
    tensor_bytes = sum(int(t.numel() * t.element_size()) for t in cpu_state.values())
    return {
        "serialization": "safetensors in-memory serialization of model.state_dict()",
        "serialized_bytes_including_header": len(payload),
        "tensor_payload_bytes": tensor_bytes,
        "tensor_count": len(cpu_state),
        "sha256_of_ephemeral_serialization": hashlib.sha256(payload).hexdigest(),
    }


def module_paths(model, predicate):
    return [name for name, module in model.named_modules() if name and predicate(module)]


def replace_with_bnb_nf4(model, bnb, *, device):
    """Replace every standard encoder Linear with actual NF4 double-quant FP16."""
    names = module_paths(model, lambda module: type(module) is torch.nn.Linear)
    if len(names) != EXPECTED_LINEAR_COUNT:
        raise ValueError(f"expected {EXPECTED_LINEAR_COUNT} standard Linear modules; found {len(names)}")
    replaced = []
    storage = {}
    started = time.perf_counter()
    try:
        for name in names:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if original.weight.dtype != torch.float16:
                raise ValueError("BNB conversion source Linear must be FP16")
            layer = bnb.nn.Linear4bit(
                original.in_features,
                original.out_features,
                bias=original.bias is not None,
                compute_dtype=torch.float16,
                compress_statistics=True,
                quant_type="nf4",
                quant_storage=torch.uint8,
                device="cpu",
            ).to(dtype=torch.float16)
            source = {"weight": original.weight.detach().cpu()}
            if original.bias is not None:
                source["bias"] = original.bias.detach().cpu()
            layer.load_state_dict(source, strict=True)
            layer = layer.to(device).eval()
            state = getattr(layer.weight, "quant_state", None)
            if (state is None or state.quant_type != "nf4" or state.blocksize != GROUP_SIZE
                    or state.dtype != torch.float16 or layer.compute_dtype != torch.float16):
                raise RuntimeError(f"BNB layer did not quantize as NF4 block-64 FP16: {name}")
            if layer.bias is not None and layer.bias.dtype != torch.float16:
                raise RuntimeError(f"BNB layer bias was not retained as FP16: {name}")
            replaced.append((parent, attr, original))
            setattr(parent, attr, layer)
            storage[name] = bnb_module_storage(layer)
    except Exception:
        for parent, attr, original in reversed(replaced):
            setattr(parent, attr, original)
        raise
    return {
        "layer_names": names,
        "layer_count": len(names),
        "conversion_seconds": time.perf_counter() - started,
        "per_layer_serialized_storage": storage,
        "selected_layer_serialized_bytes": sum(
            entry["total_layer_bytes"] for entry in storage.values()
        ),
    }


def encode_batches(model, batches):
    """Run identical pretokenized batches and return CPU embeddings."""
    outputs = []
    with torch.inference_mode():
        for batch in batches:
            tokens = {key: value.to("cuda") for key, value in batch.items()}
            outputs.append(encode_sentences(model, tokens).float().cpu())
    result = torch.cat(outputs)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("encoder produced nonfinite sentence embeddings")
    return result


def time_eager_full_dataset(model, batches, *, repeats=5, warmups=1):
    """Time complete eager forwards with H2D copies; excludes tokenization and D2H."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 3:
        raise ValueError("repeats must be an integer >= 3")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be a nonnegative integer")

    def forward():
        with torch.inference_mode():
            for batch in batches:
                tokens = {key: value.to("cuda") for key, value in batch.items()}
                encode_sentences(model, tokens)

    for _ in range(warmups):
        forward()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        forward()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1000.0)
    return {
        "mode": "eager",
        "scope": "prepared_evaluation_forward_including_host_to_device_copies",
        "tokenization_included": False,
        "embedding_copy_to_host_included": False,
        "warmups": warmups,
        "repeats": repeats,
        "samples_ms": samples,
        "median_ms": float(np.median(samples)),
        "minimum_ms": float(np.min(samples)),
        "maximum_ms": float(np.max(samples)),
    }


def load_bnb(bnb_package_root):
    root = Path(bnb_package_root).expanduser().resolve()
    if not (root / "bitsandbytes").is_dir():
        raise ValueError("bnb-package-root must contain bitsandbytes/")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import bitsandbytes as bnb
    if bnb.__version__ != BNB_VERSION:
        raise RuntimeError(f"expected bitsandbytes {BNB_VERSION}; found {bnb.__version__}")
    return bnb


def evaluate_model(name, model, batches, rows, reference_embeddings, *, seed, draws, timing_repeats):
    embeddings = encode_batches(model, batches)
    labels = [float(row["score"]) for row in rows]
    quality = paired_metrics(labels, reference_embeddings, embeddings, seed=seed, draws=draws)
    # The shared helper calls its reference FP16; this runner supplies FP32.
    quality = {key.replace('_vs_fp16', '_vs_fp32'): value for key, value in quality.items()}
    timing = time_eager_full_dataset(model, batches, repeats=timing_repeats)
    return embeddings, {"quality_vs_fp32": quality, "timing": timing,
                       "registered_unique_tensor_storage_bytes": model_tensor_storage_bytes(model),
                       "state_dict_serialization": serialized_state_report(model)}


def validate_biosses_protocol(args):
    """Fail closed if a run is not the frozen additional-domain protocol."""
    expected = {'pairs': 0, 'max_length': 128, 'batch': 16,
                'seed': 149, 'bootstrap_draws': 2000, 'timing_repeats': 5}
    if any(getattr(args, key) != value for key, value in expected.items()):
        raise ValueError('BIOSSES protocol requires pairs=0, max-length=128, batch=16, '
                         'seed=149, bootstrap-draws=2000 and timing-repeats=5')
    if not args.biosses_audit:
        raise ValueError('BIOSSES protocol requires --biosses-audit from the frozen sample')


def run(args):
    gpu_preflight = None
    if args.evaluation == 'biosses-test':
        validate_biosses_protocol(args)
        # The interleaved harness has a conservative Windows game/GPU guard.
        # These checks cannot detect every workload, and timings remain diagnostic.
        from research_bnb_interleaved import check_idle_gpu, check_no_known_game
        gpu_preflight = check_idle_gpu(20)
    else:
        def check_no_known_game():
            return None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; this benchmark has no CPU fallback")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("this benchmark is scoped to the RTX 5060 Ti SM120")
    for path in (args.source, args.openquant_checkpoint):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("output exists; choose a new report path")
    source_sha = sha256_file(args.source)
    manifest_path = Path(args.openquant_checkpoint).with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    oq_inventory = validate_openquant_manifest(manifest, source_sha)
    bnb = load_bnb(args.bnb_package_root)

    heldout_audit = None
    if args.evaluation == 'biosses-test':
        from research_heldout_biosses import load_heldout, validate_frozen_audit
        dataset, indices, heldout_audit = load_heldout()
        heldout_audit['frozen_audit_sha256'] = validate_frozen_audit(args.biosses_audit, heldout_audit)
        dataset_name, revision, split = (heldout_audit['dataset'],
                                         heldout_audit['revision'], heldout_audit['split'])
    elif args.evaluation == 'sickr-test':
        dataset_name, revision, split = 'mteb/sickr-sts', SICKR_REVISION, 'test'
    else:
        dataset_name, revision, split = 'sentence-transformers/stsb', STSB_REVISION, 'validation'
    if heldout_audit is None:
        dataset = load_dataset(dataset_name, revision=revision, split=split)
    required = {"sentence1", "sentence2", "score"}
    if not required.issubset(dataset.column_names) or len(dataset) < 3:
        raise ValueError("unexpected or insufficient pinned STS-B validation data")
    if args.pairs and args.pairs > len(dataset):
        raise ValueError('requested pairs exceed dataset size')
    if heldout_audit is None:
        indices = (sorted(random.Random(args.seed).sample(range(len(dataset)), args.pairs))
                   if args.pairs else list(range(len(dataset))))
    rows = [dataset[i] for i in indices]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch, args.max_length)
    if heldout_audit is not None:
        texts = [row[key] for row in rows for key in ('sentence1', 'sentence2')]
        tokenized = tokenizer(texts, truncation=False, padding=False)
        lengths = [len(ids) for ids in tokenized['input_ids']]
        heldout_audit['truncated_sentence_count'] = sum(length > args.max_length for length in lengths)
        heldout_audit['longest_untruncated_tokens'] = max(lengths)

    # Establish full-precision task reference first, then unload it before the
    # other model variants to keep device memory low and avoid model overlap.
    load_started = time.perf_counter()
    fp32 = load_fp32_reference(args.source).to("cuda").eval()
    fp32_load_seconds = time.perf_counter() - load_started
    fp32_embeddings = encode_batches(fp32, batches)
    fp32_timing = time_eager_full_dataset(fp32, batches, repeats=args.timing_repeats)
    fp32_storage = model_tensor_storage_bytes(fp32)
    del fp32
    check_no_known_game()

    results = {}
    embeddings_by_method = {}
    load_started = time.perf_counter()
    fp16 = load_fp32_reference(args.source).to(device="cuda", dtype=torch.float16).eval()
    fp16_load_seconds = time.perf_counter() - load_started
    fp16_emb, results["fp16_full_model"] = evaluate_model(
        "fp16_full_model", fp16, batches, rows, fp32_embeddings,
        seed=args.seed, draws=args.bootstrap_draws, timing_repeats=args.timing_repeats)
    embeddings_by_method["fp16_full_model"] = fp16_emb
    del fp16
    check_no_known_game()

    load_started = time.perf_counter()
    oq, oq_counts = load_packed_model(args.openquant_checkpoint)
    oq = oq.cuda().eval()
    oq_load_seconds = time.perf_counter() - load_started
    if oq_counts != {"linear": EXPECTED_LINEAR_COUNT, "embedding": 2}:
        raise RuntimeError(f"loaded OpenQuant module counts differ from expected: {oq_counts}")
    oq_emb, results["openquant_full_packed_group32"] = evaluate_model(
        "openquant_full_packed_group32", oq, batches, rows, fp32_embeddings,
        seed=args.seed, draws=args.bootstrap_draws, timing_repeats=args.timing_repeats)
    embeddings_by_method["openquant_full_packed_group32"] = oq_emb
    oq_state_serialization = results["openquant_full_packed_group32"]["state_dict_serialization"]
    del oq
    check_no_known_game()

    load_started = time.perf_counter()
    bnb_model = load_fp32_reference(args.source).to(device="cuda", dtype=torch.float16).eval()
    bnb_model_load_seconds = time.perf_counter() - load_started
    bnb_conversion = replace_with_bnb_nf4(bnb_model, bnb, device="cuda")
    bnb_emb, results["bitsandbytes_full_linear_nf4_fp16"] = evaluate_model(
        "bitsandbytes_full_linear_nf4_fp16", bnb_model, batches, rows, fp32_embeddings,
        seed=args.seed, draws=args.bootstrap_draws, timing_repeats=args.timing_repeats)
    embeddings_by_method["bitsandbytes_full_linear_nf4_fp16"] = bnb_emb
    check_no_known_game()

    labels = [float(row["score"]) for row in rows]
    if args.evaluation in ('sickr-test', 'biosses-test'):
        paired = component_correlation_deltas(labels, pair_scores(oq_emb), pair_scores(bnb_emb),
                                               sentence_components(rows), seed=args.seed, draws=args.bootstrap_draws)
    else:
        paired = paired_correlation_deltas(labels, pair_scores(oq_emb), pair_scores(bnb_emb),
                                            seed=args.seed, draws=args.bootstrap_draws)
    fp16_comparison = None
    if heldout_audit is not None:
        fp16_comparison = component_correlation_deltas(
            labels, pair_scores(fp16_emb), pair_scores(oq_emb), sentence_components(rows),
            seed=args.seed, draws=args.bootstrap_draws)
    oq_path = Path(args.openquant_checkpoint)
    oq_file_bytes = oq_path.stat().st_size
    oq_manifest_bytes = manifest_path.stat().st_size
    bnb_state_serialization = results["bitsandbytes_full_linear_nf4_fp16"]["state_dict_serialization"]
    bnb_quantized_layer_storage = sum(
        entry["total_layer_bytes"] for entry in bnb_conversion["per_layer_serialized_storage"].values()
    )
    report = {
        "status": "measured_cuda_full_encoder_comparison",
        "model": MODEL_ID,
        "source_checkpoint": str(Path(args.source).resolve()),
        "source_sha256": source_sha,
        "openquant_checkpoint": str(oq_path.resolve()),
        "openquant_manifest": str(manifest_path.resolve()),
        "openquant_source_sha256_matches_current_source": True,
        "openquant_manifest_inventory": oq_inventory,
        "openquant_artifact_bytes": {
            "safetensors_file_bytes": oq_file_bytes,
            "manifest_file_bytes": oq_manifest_bytes,
            "total_on_disk_bytes": oq_file_bytes + oq_manifest_bytes,
        },
        "dataset": dataset_name,
        "dataset_revision": revision,
        "split": split,
        "dataset_fingerprint": dataset._fingerprint,
        "heldout_sample_audit": heldout_audit,
        "biosses_gpu_preflight_utilization_percent": gpu_preflight,
        "sample_indices": indices,
        "pair_count": len(rows),
        "precision_and_scope": {
            "fp32_reference": "all model parameters in FP32 from verified original checkpoint",
            "fp16_reference": "all floating model parameters converted to FP16",
            "openquant": "actual archived INT4 group32 Linear and word/position Embedding tensors; raw tensors retain manifest dtypes, including FP32 norms and most biases",
            "bitsandbytes": "all 37 Linear layers NF4 block64 with double quantization and FP16 compute/bias; embeddings, norms, and remaining tensors FP16",
            "not_equal_precision_claim": True,
        },
        "bitsandbytes": {"version": bnb.__version__, "quant_type": "nf4",
                          "blocksize": GROUP_SIZE, "double_quant": True,
                          "compute_dtype": "float16", "linear_layer_count": EXPECTED_LINEAR_COUNT,
                          "conversion_seconds": bnb_conversion["conversion_seconds"]},
        "openquant_loaded_module_counts": oq_counts,
        "tokenization": {"padding": "max_length", "truncation": True,
                         "max_length": args.max_length, "batch_size": args.batch,
                         "tokenized_once_and_reused": True},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "model_load_seconds": {"fp32_reference": fp32_load_seconds,
                               "fp16_reference": fp16_load_seconds,
                               "openquant_packed": oq_load_seconds,
                               "bnb_fp16_backbone": bnb_model_load_seconds},
        "fp32_reference": {"registered_unique_tensor_storage_bytes": fp32_storage,
                           "timing": fp32_timing},
        "results": results,
        "paired_labeled_correlation_delta_bnb_minus_openquant": paired,
        "paired_labeled_correlation_delta_openquant_minus_fp16": fp16_comparison,
        "storage_accounting": {
            "definition": "exact Safetensors bytes for OpenQuant archived artifact; exact in-memory Safetensors serialization of full state_dict for FP16/BnB variants; BNB per-layer state_dict accounting includes packed weight and quant_state tensors. Registered storage excludes BNB quant_state attributes unless registered, so state serialization is authoritative for BNB total.",
            "openquant_full_checkpoint_disk_bytes_including_manifest": oq_file_bytes + oq_manifest_bytes,
            "openquant_loaded_full_state_dict": oq_state_serialization,
            "bnb_quantized_linear_layers_serialized_bytes": bnb_quantized_layer_storage,
            "bnb_quantized_linear_layer_details": bnb_conversion["per_layer_serialized_storage"],
            "bnb_full_model_state_dict": bnb_state_serialization,
            "fp16_full_model_state_dict": results["fp16_full_model"]["state_dict_serialization"],
        },
        "timing_scope": {
            "measured_mode": "eager only",
            "graph_timing": "not measured; current comparison isolates eager full-encoder execution and avoids asserting graph compatibility for all variants",
            "conversion_seconds": "reported separately for BNB layer quantization; OpenQuant timing includes loading the already packed checkpoint, not repacking",
        },
        "caveat": (
            "This compares different full-model formats and precisions by design. STS-B and SICK-R have been explored in earlier work; BIOSSES is a small additional-domain check. "
            "SICK-R and BIOSSES use exact-sentence connected-component bootstrap; STS-B uses pair bootstrap. Neither captures all semantic dependence. Storage describes serialized tensors/artifact bytes, not allocator peak or package/runtime overhead. "
            "Eager timings are fixed-order, include H2D copies, exclude tokenization and output copies, and do not establish CUDA graph performance."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    summary = {
        "pair_count": len(rows),
        "quality": {name: {key: value["quality_vs_fp32"][key] for key in (
            "pearson", "spearman", "pearson_delta_vs_fp32", "spearman_delta_vs_fp32",
            "paired_cosine_drift_mae")}
            for name, value in results.items()},
        "serialized_bytes": {
            "openquant_checkpoint_and_manifest": oq_file_bytes + oq_manifest_bytes,
            "bnb_full_state_dict": bnb_state_serialization["serialized_bytes_including_header"],
            "fp16_full_state_dict": results["fp16_full_model"]["state_dict_serialization"]["serialized_bytes_including_header"],
        },
        "eager_medians_ms": {"fp32": fp32_timing["median_ms"], **{
            name: value["timing"]["median_ms"] for name, value in results.items()}},
        "bnb_conversion_seconds": bnb_conversion["conversion_seconds"],
        "paired_bnb_minus_openquant": {key: value for key, value in paired.items()
                                       if "bootstrap_95pct" in key or key.endswith("_delta")},
        "report": str(output),
    }
    print(json.dumps(summary, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bnb-package-root", required=True,
                        help="isolated package directory containing bitsandbytes/; no installation is performed")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--openquant-checkpoint", default=str(DEFAULT_OPENQUANT))
    parser.add_argument("--output", required=True, help="new report path; existing files are never overwritten")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--evaluation", choices=('stsb-validation', 'sickr-test', 'biosses-test'), default='stsb-validation')
    parser.add_argument("--biosses-audit", help='previously frozen sample-audit JSON for BIOSSES protocol')
    parser.add_argument("--pairs", type=int, default=0, help='sample count; zero means full split')
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--timing-repeats", type=int, default=5)
    args = parser.parse_args(argv)
    if args.batch < 1 or args.pairs < 0 or 0 < args.pairs < 3 or not 4 <= args.max_length <= 512:
        parser.error("invalid batch or maximum length")
    if args.bootstrap_draws < 1 or args.timing_repeats < 3:
        parser.error("bootstrap draws must be positive and timing repeats >= 3")
    try:
        run(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
