"""Pack and unpack experimental groupwise INT4 Safetensors checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from openquant.groupwise import (
    Groupwise4,
    dequantize_int4_groupwise,
    quantize_int4_groupwise,
)

FORMAT = "openquant-int4-checkpoint-v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_checkpoint(source, output, group_size=32, min_elements=4096, *,
                    backend="numpy", rust_library=None, keep_raw_names=None):
    """Pack an experimental INT4 checkpoint, optionally preserving named matrices raw.

    ``keep_raw_names`` is intended for research-controlled mixed-precision
    experiments. It does not imply that a calibration planner has found a
    quality/latency/memory win for the selected matrices.
    """
    source = Path(source).resolve()
    output = Path(output).resolve()
    manifest_path = output.with_suffix(".json")

    if source.suffix != ".safetensors" or output.suffix != ".safetensors":
        raise ValueError("Input and output must be .safetensors files")
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == output or output.exists() or manifest_path.exists():
        raise FileExistsError("Choose a new, unused output filename")
    if group_size < 2 or group_size % 2 or min_elements < 1:
        raise ValueError("Group size must be even >= 2; min_elements >= 1")
    if backend not in ("numpy", "rust", "auto"):
        raise ValueError("backend must be 'numpy', 'rust', or 'auto'")
    if backend == "numpy" and rust_library is not None:
        raise ValueError("rust_library is only valid with backend='rust' or 'auto'")
    if keep_raw_names is None:
        keep_raw_names = set()
    elif isinstance(keep_raw_names, (str, bytes)) or not isinstance(
            keep_raw_names, (list, tuple, set, frozenset)):
        raise TypeError("keep_raw_names must be a collection of tensor names")
    else:
        if len(keep_raw_names) != len(set(keep_raw_names)):
            raise ValueError("keep_raw_names must not contain duplicates")
        keep_raw_names = set(keep_raw_names)
    if any(not isinstance(name, str) or not name for name in keep_raw_names):
        raise ValueError("keep_raw_names must contain nonempty strings")

    quantizer = quantize_int4_groupwise
    rust_quantizer = None
    if backend in ("rust", "auto"):
        from openquant.rust_groupwise import RustGroupwiseQuantizer
        try:
            rust_quantizer = RustGroupwiseQuantizer(rust_library)
        except FileNotFoundError:
            if backend == "rust" or rust_library is not None:
                raise
        else:
            quantizer = rust_quantizer.quantize
    selected_backend = "rust" if rust_quantizer is not None else "numpy"

    tensors = load_file(str(source))
    eligible_names = {
        name for name, array in tensors.items()
        if array.ndim == 2 and array.size >= min_elements
        and array.dtype in (np.float16, np.float32)
    }
    unknown_raw = keep_raw_names - set(tensors)
    if unknown_raw:
        raise ValueError("keep_raw_names contains unknown tensors: " + ", ".join(sorted(unknown_raw)))
    noneligible_raw = keep_raw_names - eligible_names
    if noneligible_raw:
        raise ValueError("only quantizable matrices can be kept raw: "
                         + ", ".join(sorted(noneligible_raw)))
    encoded = {}
    entries = []
    quantized = 0
    preserved_raw = 0

    for index, (name, array) in enumerate(sorted(tensors.items())):
        key = f"tensor_{index:05d}"
        eligible = (
            array.ndim == 2
            and array.size >= min_elements
            and array.dtype in (np.float16, np.float32)
        )
        entry = {"name": name, "key": key, "dtype": str(array.dtype)}

        if eligible:
            if name in keep_raw_names:
                encoded[key + ".raw"] = np.ascontiguousarray(array)
                entry["mode"] = "raw"
                preserved_raw += 1
            else:
                q = quantizer(array, group_size)
                encoded[key + ".data"] = np.ascontiguousarray(q.data)
                encoded[key + ".scales"] = np.ascontiguousarray(q.scales)
                entry.update({
                    "mode": "int4_groupwise",
                    "shape": list(array.shape),
                    "group_size": group_size,
                })
                quantized += 1
        else:
            encoded[key + ".raw"] = np.ascontiguousarray(array)
            entry["mode"] = "raw"

        entries.append(entry)

    manifest = {
        "format": FORMAT,
        "source_filename": source.name,
        "source_sha256": file_sha256(source),
        "source_bytes": source.stat().st_size,
        "quantized_count": quantized,
        "total_tensors": len(entries),
        "entries": entries,
    }
    if selected_backend == "rust":
        manifest["quantization_backend"] = "rust-rayon-abi-v1"
    if keep_raw_names:
        manifest["preserved_raw_names"] = sorted(keep_raw_names)

    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(encoded, str(output))
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    stored_bytes = output.stat().st_size + manifest_path.stat().st_size
    result = {
        "quantized_tensors": quantized,
        "total_tensors": len(entries),
        "original_bytes": source.stat().st_size,
        "packed_bytes_with_manifest": stored_bytes,
        "reduction_pct": round(
            100 * (1 - stored_bytes / source.stat().st_size), 3
        ),
        "packed_file": str(output),
    }
    if backend != "numpy":
        result["quantization_backend"] = selected_backend
    if selected_backend == "rust":
        result["rust_rayon_threads"] = rust_quantizer.rayon_thread_count
    if keep_raw_names:
        result["preserved_raw_weight_count"] = preserved_raw
    return result


def unpack_checkpoint(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    manifest_path = source.with_suffix(".json")

    if output.suffix != ".safetensors" or source == output or output.exists():
        raise ValueError("Choose a new .safetensors output filename")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError("Unrecognized OpenQuant checkpoint format")

    encoded = load_file(str(source))
    restored = {}

    for entry in manifest["entries"]:
        key = entry["key"]

        if entry["mode"] == "raw":
            array = encoded[key + ".raw"]
        elif entry["mode"] == "int4_groupwise":
            q = Groupwise4(
                data=encoded[key + ".data"],
                scales=encoded[key + ".scales"],
                shape=tuple(entry["shape"]),
                group_size=int(entry["group_size"]),
            )
            array = dequantize_int4_groupwise(q).astype(entry["dtype"])
        else:
            raise ValueError("Unknown encoding mode")

        restored[entry["name"]] = np.ascontiguousarray(array)

    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(restored, str(output))
    return {
        "restored_tensors": len(restored),
        "restored_file": str(output),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="OpenQuant checkpoint compression"
    )
    parser.add_argument("action", choices=["pack", "unpack"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--min-elements", type=int, default=4096)
    parser.add_argument("--backend", choices=("auto", "numpy", "rust"), default="auto",
                        help="auto uses the optional Rust packer when installed; otherwise uses NumPy")
    parser.add_argument("--rust-library", default=None,
                        help="Rust DLL/shared-library path for --backend rust or auto")
    parser.add_argument("--keep-raw", action="append", default=[],
                        help="EXPERIMENTAL: keep this matrix raw; repeat for multiple tensors")
    args = parser.parse_args(argv)

    if args.action == "pack":
        result = pack_checkpoint(
            args.input, args.output, args.group_size, args.min_elements,
            backend=args.backend, rust_library=args.rust_library,
            keep_raw_names=args.keep_raw,
        )
    else:
        result = unpack_checkpoint(args.input, args.output)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
