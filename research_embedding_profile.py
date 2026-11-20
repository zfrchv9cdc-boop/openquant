"""CPU operator profile of actual MiniLM packed embedding lookups.

This investigates the execution graph and numerical contract, not GPU latency.
It never moves weights or inputs to CUDA and does not modify stable inference.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, PackedInt4Embedding, load_packed_model
from research_bnb_baseline import STSB_REVISION
from research_bnb_full_encoder import sha256_file, validate_openquant_manifest


def numpy_decode(ids, packed, scales, dimension, group_size):
    """Independent scalar-layout NumPy reference for selected packed rows."""
    indices = np.asarray(ids)
    if not isinstance(packed, np.ndarray) or packed.ndim != 2 or packed.dtype != np.uint8:
        raise ValueError('invalid packed array')
    if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= packed.shape[0]):
        raise ValueError('embedding indices must be in range and integer')
    if (isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1
            or isinstance(group_size, bool) or not isinstance(group_size, int)
            or group_size < 2 or group_size % 2):
        raise ValueError('invalid embedding dimensions or group size')
    padded = ((dimension + group_size - 1) // group_size) * group_size
    if packed.shape[1] != padded // 2:
        raise ValueError('invalid packed array')
    if (not isinstance(scales, np.ndarray) or scales.dtype != np.float32
            or scales.shape != (packed.shape[0], padded // group_size)):
        raise ValueError('invalid scale array')
    selected = packed[indices.reshape(-1)]
    positions = np.arange(dimension, dtype=np.int64)
    nibbles = (selected[:, positions // 2] >> ((positions % 2) * 4)) & 15
    signed = np.where(nibbles < 8, nibbles, nibbles.astype(np.int16) - 16).astype(np.float32)
    out = signed * scales[indices.reshape(-1)[:, None], positions[None, :] // group_size]
    return out.reshape((*indices.shape, dimension))


def profile_lookup(embedding, ids):
    if not isinstance(embedding, PackedInt4Embedding) or ids.device.type != 'cpu':
        raise ValueError('requires CPU PackedInt4Embedding and CPU token ids')
    if embedding.packed.device.type != 'cpu' or embedding.scales.device.type != 'cpu':
        raise ValueError('embedding weights must be on CPU')
    reference = numpy_decode(ids.numpy(), embedding.packed.numpy(), embedding.scales.numpy(),
                             embedding.embedding_dim, embedding.group_size)
    with torch.inference_mode():
        for _ in range(3):
            embedding(ids)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    profile_memory=True) as prof:
            output = embedding(ids)
    difference = np.abs(output.numpy() - reference)
    if not np.isfinite(difference).all() or not np.array_equal(output.numpy(), reference):
        raise RuntimeError('packed embedding differs from independent NumPy reference')
    ops = sorted(({'name': item.key, 'calls': int(item.count),
                   'self_cpu_time_us': float(item.self_cpu_time_total),
                   'net_self_cpu_allocation_bytes': int(item.self_cpu_memory_usage)}
                  for item in prof.key_averages()), key=lambda item: item['name'])
    return {'input_shape': list(ids.shape), 'output_shape': list(output.shape),
            'output_bytes': output.numel() * output.element_size(),
            'max_abs_error_vs_numpy': float(difference.max()) if difference.size else 0.0,
            'profiled_operator_calls_including_nested': sum(op['calls'] for op in ops),
            'operators': ops}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=151)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--length', type=int, default=64)
    parser.add_argument('--source', default='models/minilm/model.safetensors')
    parser.add_argument('--archive', default='models/minilm/minilm_int4_g32.safetensors')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error('output exists; choose a new file')
    if args.batch < 1 or not 1 <= args.length <= 512:
        parser.error('batch must be positive and length must be 1..512')
    torch.set_num_threads(1)
    archive = Path(args.archive)
    manifest = json.loads(archive.with_suffix('.json').read_text(encoding='utf-8-sig'))
    inventory = validate_openquant_manifest(manifest, sha256_file(args.source))
    dataset = load_dataset('sentence-transformers/stsb', revision=STSB_REVISION, split='validation')
    if args.batch > len(dataset):
        parser.error('batch is larger than dataset')
    indices = sorted(random.Random(args.seed).sample(range(len(dataset)), args.batch))
    texts = [dataset[i]['sentence1'] for i in indices]
    tokens = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)(
        texts, padding='max_length', truncation=True, max_length=args.length, return_tensors='pt')
    model, counts = load_packed_model(archive)
    if counts != {'linear': 37, 'embedding': 2}:
        raise ValueError('unexpected packed model inventory')
    word = model.embeddings.word_embeddings
    position = model.embeddings.position_embeddings
    word_result = profile_lookup(word, tokens['input_ids'])
    position_result = profile_lookup(position, torch.arange(args.length, dtype=torch.int64)[None, :])
    report = {'status': 'cpu_operator_diagnostic_not_gpu_performance', 'model': MODEL_ID,
              'source_sha256': sha256_file(args.source), 'archive_sha256': sha256_file(archive),
              'manifest_inventory': inventory, 'dataset': 'sentence-transformers/stsb',
              'dataset_revision': STSB_REVISION, 'dataset_fingerprint': dataset._fingerprint,
              'sample_indices': indices, 'seed': args.seed, 'cpu_threads': torch.get_num_threads(),
              'word_embedding': word_result, 'position_embedding': position_result,
              'limitations': 'CPU operator and allocator events only; nested calls are included; '
                             'operator memory is net self allocation, not peak memory or GPU traffic. '
                             'Profiler timings are not GPU or end-to-end latency evidence.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({name: {k: value[k] for k in ('input_shape', 'output_shape',
          'max_abs_error_vs_numpy', 'profiled_operator_calls_including_nested')}
          for name, value in [('word', word_result), ('position', position_result)]}, indent=2))
    print('Report:', output)


if __name__ == '__main__':
    main()
