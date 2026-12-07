"""Experimental INT4/INT8 layer selection for existing PyTorch models.

This module combines OpenQuant's existing formats and kernels. It is a research
adapter, not a novel quantization algorithm or a stable checkpoint format.
"""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import PackedInt4Embedding, PackedInt4Linear
from openquant.torch_int8 import PackedInt8Linear


def mixed_int4_int8_copy(model, int8_linear_paths=(), *, group_size=32,
                         min_elements=4096):
    """Copy a CPU eval model and quantize eligible matrices to INT4/INT8.

    Standard ``nn.Linear`` modules named in ``int8_linear_paths`` use the
    existing per-output-channel INT8 layer. All other eligible Linear weights
    and large embeddings use the existing groupwise INT4 implementation.
    Small embeddings and non-quantized state remain at their original dtype.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if model.training:
        raise ValueError("model must be in eval mode")
    if (isinstance(group_size, bool) or not isinstance(group_size, int)
            or group_size < 2 or group_size % 2):
        raise ValueError("group_size must be an even integer >= 2")
    if (isinstance(min_elements, bool) or not isinstance(min_elements, int)
            or min_elements < 1):
        raise ValueError("min_elements must be a positive integer")
    if isinstance(int8_linear_paths, (str, bytes)):
        raise TypeError("int8_linear_paths must be a collection of module paths")
    try:
        int8_paths = tuple(int8_linear_paths)
    except TypeError as error:
        raise TypeError("int8_linear_paths must be a collection of module paths") from error
    if any(not isinstance(path, str) or not path for path in int8_paths):
        raise ValueError("INT8 paths must be nonempty strings")
    if len(int8_paths) != len(set(int8_paths)):
        raise ValueError("INT8 paths must be unique")

    state_tensors = list(model.parameters()) + list(model.buffers())
    if any(value.device.type != "cpu" for value in state_tensors):
        raise ValueError("model must be on CPU before conversion")

    linears = [(name, module) for name, module in model.named_modules()
               if type(module) is nn.Linear and module.weight.numel() >= min_elements]
    eligible_linear_names = {name for name, _ in linears}
    unknown = set(int8_paths) - eligible_linear_names
    if unknown:
        raise ValueError("INT8 paths must name eligible Linear layers: "
                         + ", ".join(sorted(unknown)))
    embeddings = [(name, module) for name, module in model.named_modules()
                  if type(module) is nn.Embedding
                  and module.weight.numel() >= min_elements]
    if not linears or not embeddings:
        raise ValueError("model needs eligible Linear and Embedding layers")

    candidate = deepcopy(model)
    candidate_modules = dict(candidate.named_modules())
    counts = {"int4_linear": 0, "int8_linear": 0, "int4_embedding": 0}
    layer_storage = []

    def install(path, replacement):
        if not path:
            raise ValueError("root modules cannot be replaced")
        parent_path, _, attribute = path.rpartition(".")
        parent = candidate.get_submodule(parent_path) if parent_path else candidate
        setattr(parent, attribute, replacement)

    for name, original in linears:
        copied = candidate_modules[name]
        weights = np.ascontiguousarray(
            copied.weight.detach().to(dtype=torch.float32).numpy())
        if not np.isfinite(weights).all():
            raise ValueError("quantizable weights must be finite: " + name)
        if name in int8_paths:
            replacement = PackedInt8Linear(copied).eval()
            bits = 8
            payload = replacement.packed.numel() * replacement.packed.element_size()
            scale_bytes = replacement.scales.numel() * replacement.scales.element_size()
            counts["int8_linear"] += 1
        else:
            quantized = quantize_int4_groupwise(weights, group_size)
            replacement = PackedInt4Linear(
                copied, quantized.data, quantized.scales,
                quantized.shape, group_size).eval()
            bits = 4
            payload = replacement.packed.numel() * replacement.packed.element_size()
            scale_bytes = replacement.scales.numel() * replacement.scales.element_size()
            counts["int4_linear"] += 1
        bias_bytes = (0 if replacement.bias is None else
                      replacement.bias.numel() * replacement.bias.element_size())
        layer_storage.append({"path": name, "bits": bits,
                              "payload_bytes": int(payload),
                              "scale_bytes": int(scale_bytes),
                              "bias_bytes": int(bias_bytes)})
        install(name, replacement)

    for name, _ in embeddings:
        copied = candidate_modules[name]
        weights = np.ascontiguousarray(
            copied.weight.detach().to(dtype=torch.float32).numpy())
        if not np.isfinite(weights).all():
            raise ValueError("quantizable weights must be finite: " + name)
        quantized = quantize_int4_groupwise(weights, group_size)
        replacement = PackedInt4Embedding(
            copied, quantized.data, quantized.scales,
            quantized.shape, group_size)
        layer_storage.append({
            "path": name + ".weight", "bits": 4,
            "payload_bytes": int(replacement.packed.numel()
                                  * replacement.packed.element_size()),
            "scale_bytes": int(replacement.scales.numel()
                                * replacement.scales.element_size()),
            "bias_bytes": 0,
        })
        counts["int4_embedding"] += 1
        install(name, replacement)

    return candidate.eval(), {
        "counts": counts,
        "int8_linear_paths": sorted(int8_paths),
        "group_size": group_size,
        "min_elements": min_elements,
        "quantized_layer_storage": layer_storage,
        "quantized_weight_and_scale_bytes": sum(
            row["payload_bytes"] + row["scale_bytes"] for row in layer_storage),
        "quantized_bias_bytes": sum(row["bias_bytes"] for row in layer_storage),
        "int8_method": "symmetric per-output-channel; existing PackedInt8Linear",
        "int4_method": "symmetric groupwise; existing PackedInt4Linear",
    }
