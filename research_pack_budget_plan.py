"""Convert a measured byte-budget plan into a loadable mixed INT4 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from openquant.checkpoint import pack_checkpoint
from openquant.inference_v07 import PackedInt4Linear, load_packed_model
from research_evaluate_plan import validate_plan
from torch import nn


def source_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_storage_bytes(model):
    """Count each parameter/buffer storage once."""
    seen = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return int(total)


def select_raw_layers(plan, measurements, override_layer=None):
    """Resolve raw FP32 layers and validate an equal-array-cost control."""
    layers = validate_plan(plan)
    candidates = measurements.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("sensitivity report has no candidate inventory")
    cost = {}
    for row in candidates:
        name = row.get("layer")
        packed = row.get("packed_array_bytes")
        dense = row.get("dense_weight_bytes")
        if (not isinstance(name, str) or isinstance(packed, bool)
                or not isinstance(packed, int) or isinstance(dense, bool)
                or not isinstance(dense, int) or packed <= 0 or dense <= 0):
            raise ValueError("sensitivity candidate has invalid identity or byte counts")
        if name in cost:
            raise ValueError("sensitivity report contains duplicate candidate layers")
        cost[name] = (packed, dense)

    layer_names = {row["layer"] for row in layers}
    if not layer_names <= set(cost):
        raise ValueError("plan includes a layer absent from its sensitivity report")
    planned_raw = sorted(row["layer"] for row in layers if row["choice"] == "original")
    if override_layer is None:
        selected = planned_raw
    else:
        if not isinstance(override_layer, str) or override_layer not in layer_names:
            raise ValueError("override layer must be one of the measured plan layers")
        if len(planned_raw) != 1:
            raise ValueError("equal-byte swap requires exactly one planned raw layer")
        if cost[override_layer] != cost[planned_raw[0]]:
            raise ValueError("override layer does not have equal packed and dense byte costs")
        selected = [override_layer]
    return {
        "planned_raw_layers": planned_raw,
        "selected_raw_layers": selected,
        "is_equal_byte_swap": bool(
            override_layer is not None and selected != planned_raw),
        "candidate_costs": cost,
    }


def build_checkpoint(plan_path, source_path, output_path, *, backend="auto",
                     rust_library=None, min_elements=4096, preserve_layer=None):
    plan_path = Path(plan_path)
    source_path = Path(source_path)
    output_path = Path(output_path)
    report_path = output_path.with_name(output_path.stem + ".research.json")
    manifest_path = output_path.with_suffix(".json")
    if output_path.exists() or manifest_path.exists() or report_path.exists():
        raise FileExistsError("checkpoint, manifest, or report already exists")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    layers = validate_plan(plan)
    source_report_path = Path(plan["source_report"])
    measurements = json.loads(source_report_path.read_text(encoding="utf-8"))
    source_hash = source_digest(source_path)
    if source_hash != measurements.get("source_sha256"):
        raise ValueError("source checkpoint differs from the sensitivity report")
    if measurements.get("group_size") is None:
        raise ValueError("sensitivity report has no group size")
    selection = select_raw_layers(plan, measurements, preserve_layer)
    raw_tensor_names = [name + ".weight" for name in selection["selected_raw_layers"]]

    stats = pack_checkpoint(
        source_path, output_path,
        group_size=int(measurements["group_size"]),
        min_elements=min_elements,
        backend=backend,
        rust_library=rust_library,
        keep_raw_names=raw_tensor_names,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != source_hash:
        raise ValueError("packed manifest source digest does not match")
    manifest_raw_names = manifest.get("preserved_raw_names", [])
    if manifest_raw_names != sorted(raw_tensor_names):
        raise ValueError("packed manifest raw-layer inventory does not match the plan")

    model, counts = load_packed_model(output_path)
    for row in layers:
        module = model.get_submodule(row["layer"])
        should_be_raw = row["layer"] in selection["selected_raw_layers"]
        if should_be_raw and type(module) is not nn.Linear:
            raise ValueError("selected raw layer did not load as a standard Linear")
        if not should_be_raw and not isinstance(module, PackedInt4Linear):
            raise ValueError("planned INT4 layer did not load as PackedInt4Linear")
    report = {
        "status": "experimental_mixed_budget_checkpoint",
        "meaning": "loadable full-model checkpoint created from an experimental planner report; quality and performance require separate evaluation",
        "plan_path": str(plan_path),
        "plan_sha256": source_digest(plan_path),
        "sensitivity_source_report": str(source_report_path),
        "sensitivity_source_report_sha256": source_digest(source_report_path),
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": source_hash,
        "group_size": int(measurements["group_size"]),
        "budget_bytes": plan.get("budget_bytes"),
        "planned_weight_array_bytes": plan.get("planned_weight_array_bytes"),
        "planned_raw_layers": selection["planned_raw_layers"],
        "preserved_raw_layers": selection["selected_raw_layers"],
        "preserved_raw_tensor_names": sorted(raw_tensor_names),
        "equal_byte_control": selection["is_equal_byte_swap"],
        "plan_layer_choices": [
            {"layer": row["layer"],
             "choice": "original" if row["layer"] in selection["selected_raw_layers"] else "int4",
             "packed_array_bytes": selection["candidate_costs"][row["layer"]][0],
             "dense_weight_bytes": selection["candidate_costs"][row["layer"]][1]}
            for row in layers
        ],
        "checkpoint_sha256": source_digest(output_path),
        "manifest_sha256": source_digest(manifest_path),
        "checkpoint_file_bytes": output_path.stat().st_size,
        "manifest_bytes": manifest_path.stat().st_size,
        "checkpoint_and_manifest_bytes": stats["packed_bytes_with_manifest"],
        "model_unique_tensor_storage_bytes": tensor_storage_bytes(model),
        "loader_counts": counts,
        "quantized_tensor_count": stats["quantized_tensors"],
        "preserved_raw_weight_count": stats.get("preserved_raw_weight_count", 0),
        "quantization_backend": stats.get("quantization_backend", "numpy"),
        "limitations": [
            "The planner sees only the listed layer arrays; the rest of the model is packed uniformly at this group size.",
            "The report does not establish semantic quality, end-to-end latency, or peak GPU memory.",
            "The preserved layer remains full precision; every other eligible matrix is groupwise INT4.",
        ],
    }
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--source", default="models/minilm/model.safetensors")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("auto", "numpy", "rust"), default="auto")
    parser.add_argument("--rust-library", default=None)
    parser.add_argument("--min-elements", type=int, default=4096)
    parser.add_argument("--preserve-layer", default=None,
                        help="equal-byte swap control; layer path without '.weight'")
    args = parser.parse_args()
    if args.min_elements < 1:
        parser.error("min-elements must be positive")
    try:
        report = build_checkpoint(
            args.plan, args.source, args.output, backend=args.backend,
            rust_library=args.rust_library, min_elements=args.min_elements,
            preserve_layer=args.preserve_layer)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: report[key] for key in (
        "status", "preserved_raw_layers", "equal_byte_control",
        "checkpoint_and_manifest_bytes", "model_unique_tensor_storage_bytes",
        "loader_counts", "quantization_backend")}, indent=2))
    print("Checkpoint:", args.output)
    print("Report:", Path(args.output).with_name(Path(args.output).stem + ".research.json"))


if __name__ == "__main__":
    main()
