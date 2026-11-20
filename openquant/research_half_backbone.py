"""Experimental FP16 backbone around an existing packed INT4 checkpoint.

The stable inference path is unchanged. Packed integers, FP32 quantization
scales, and packed-linear FP32 biases are copied without numeric conversion.
This changes other floating parameters and activations to FP16, so quality
must be measured on each workload; it is not a lossless conversion.
"""
from copy import deepcopy

import torch
from openquant.inference_v07 import PackedInt4Embedding, PackedInt4Linear


class HalfOutputPackedEmbedding(torch.nn.Module):
    """Reuse existing packed lookup and convert its FP32 output to FP16."""
    def __init__(self, base):
        super().__init__()
        if not isinstance(base, PackedInt4Embedding):
            raise TypeError('expected PackedInt4Embedding')
        self.base = base
        self.num_embeddings = base.num_embeddings
        self.embedding_dim = base.embedding_dim
        self.padding_idx = base.padding_idx

    def forward(self, ids):
        return self.base(ids).to(torch.float16)


def half_backbone_copy(model):
    """Deep-copy and convert backbone, preserving packed decode precision.

    Requires a packed model already on CPU; caller moves the returned model to
    its device after conversion. This avoids GPU allocation during conversion.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError('expected torch module')
    tensors = list(model.parameters()) + list(model.buffers())
    if any(t.device.type != 'cpu' for t in tensors):
        raise ValueError('model must be on CPU before conversion')
    source = [(name, module) for name, module in model.named_modules()
              if isinstance(module, (PackedInt4Embedding, PackedInt4Linear))]
    if not source or not any(isinstance(module, PackedInt4Embedding) for _, module in source):
        raise ValueError('model needs packed embedding and linear modules')
    if not any(isinstance(module, PackedInt4Linear) for _, module in source):
        raise ValueError('model needs packed embedding and linear modules')
    candidate = deepcopy(model)
    original = dict(candidate.named_modules())
    preserved = {}
    for name, _ in source:
        module = original[name]
        if module.scales.dtype != torch.float32:
            raise ValueError('packed scales must be FP32')
        preserved[name] = {'scales': module.scales.detach().clone()}
        if isinstance(module, PackedInt4Linear) and module.bias is not None:
            if module.bias.dtype != torch.float32:
                raise ValueError('packed linear biases must be FP32')
            preserved[name]['bias'] = module.bias.detach().clone()
    candidate.half()
    for name, _ in source:
        module = candidate.get_submodule(name)
        for key, value in preserved[name].items():
            setattr(module, key, value)
    embedding_paths = []
    for name, source_module in source:
        if not isinstance(source_module, PackedInt4Embedding):
            continue
        parent_path, _, attribute = name.rpartition('.')
        if not attribute:
            raise ValueError('root packed embedding is unsupported')
        parent = candidate.get_submodule(parent_path) if parent_path else candidate
        setattr(parent, attribute, HalfOutputPackedEmbedding(getattr(parent, attribute)))
        embedding_paths.append(name)
    return candidate, {'converted_embedding_paths': embedding_paths,
                       'packed_linear_count': sum(isinstance(module, PackedInt4Linear) for _, module in source),
                       'packed_embedding_count': len(embedding_paths),
                       'scale_dtype': 'float32', 'packed_linear_bias_dtype': 'float32',
                       'backbone_dtype': 'float16', 'backbone_conversion': 'deepcopy'}
