"""Materialize calibration-selected raw/INT4 MiniLM checkpoint variants."""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors.numpy import load_file

from openquant.checkpoint import pack_checkpoint


VARIANTS = ("pairwise_planned", "independent_absolute_sum", "unmeasured_query3")
UNMEASURED_QUERY = "encoder.layer.3.attention.self.query"


def source_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_preserved_layers(report, variant):
    if variant not in VARIANTS:
        raise ValueError("unsupported mixed checkpoint variant")
    candidates = {row["layer"] for row in report["calibration_plan"]["layers"]}
    if variant == "unmeasured_query3":
        selected = {UNMEASURED_QUERY}
    else:
        result = report["results"].get(variant)
        if not isinstance(result, dict):
            raise ValueError("calibration report lacks variant " + variant)
        quantized = set(result["quantized_layers"])
        if not quantized <= candidates:
            raise ValueError("reported quantized layers exceed the measured candidate set")
        selected = candidates - quantized
    if len(selected) != 1:
        raise ValueError("this controlled experiment expects exactly one preserved layer")
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-report", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--backend", choices=("numpy", "rust"), default="rust")
    parser.add_argument("--rust-library", default=None)
    parser.add_argument("--min-elements", type=int, default=4096)
    args = parser.parse_args()
    output = Path(args.output)
    report_path = output.with_name(output.stem + ".research.json")
    if output.exists() or output.with_suffix(".json").exists() or report_path.exists():
        parser.error("checkpoint or report already exists; choose new output paths")
    calibration_path = Path(args.calibration_report)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if calibration.get("status") != "heldout_dense_fp32_intervention_not_packed_runtime":
        parser.error("input must be the frozen pairwise validation report")
    source = Path(args.source)
    source_hash = source_digest(source)
    if source_hash != calibration["checkpoint_sha256"]:
        raise ValueError("source checkpoint differs from calibration checkpoint")
    preserved_layers = select_preserved_layers(calibration, args.variant)
    weights = load_file(str(source))
    preserve_names = [layer + ".weight" for layer in preserved_layers]
    shapes = {name: list(weights[name].shape) for name in preserve_names}
    expected_query_shape = list(weights["encoder.layer.0.attention.self.query.weight"].shape)
    if any(shape != expected_query_shape for shape in shapes.values()):
        raise ValueError("equal-byte control must retain same-shaped query weights")

    stats = pack_checkpoint(
        source, output, group_size=int(calibration["group_size"]),
        min_elements=args.min_elements, backend=args.backend,
        rust_library=args.rust_library, keep_raw_names=preserve_names)
    report = {
        "status": "experimental_executable_mixed_int4_checkpoint",
        "variant": args.variant,
        "calibration_report": str(calibration_path),
        "calibration_report_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        "calibration_split": calibration["calibration_split"],
        "evaluation_split_seen_by_earlier_dense_check": calibration["evaluation_split"],
        "evaluation_pair_count": calibration["pairs"],
        "source_sha256": source_hash,
        "quantizer_backend": args.backend,
        "preserved_fp32_layer_names": preserved_layers,
        "preserved_weight_tensor_names": preserve_names,
        "preserved_weight_shapes": shapes,
        "uniform_int4_compressed_layers_except_preserved_raw": True,
        "checkpoint_path": str(output),
        "checkpoint_sha256": source_digest(output),
        "manifest_sha256": source_digest(output.with_suffix(".json")),
        "checkpoint_and_manifest_bytes": stats["packed_bytes_with_manifest"],
        "quantized_tensors": stats["quantized_tensors"],
        "preserved_raw_weight_count": stats["preserved_raw_weight_count"],
        "rust_rayon_threads": stats.get("rust_rayon_threads"),
        "limitations": (
            "Calibration choices came from STS-B train. The same frozen BIOSSES test sample has "
            "already been used in dense intervention research, so subsequent packed evaluation is "
            "exploratory rather than untouched confirmation. This report describes conversion only; "
            "quality, allocated GPU memory, and latency require the evaluation script."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "variant", "preserved_fp32_layer_names", "checkpoint_and_manifest_bytes",
        "quantized_tensors", "quantizer_backend")}, indent=2))
    print("Report:", report_path)


if __name__ == "__main__":
    main()
