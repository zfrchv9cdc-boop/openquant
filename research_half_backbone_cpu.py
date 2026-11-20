"""CPU emulation screening for the experimental FP16 packed backbone.

Real MiniLM weights and text are used, but dense CPU emulation is NOT a CUDA
correctness or performance result and does not use compressed model storage.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.groupwise import Groupwise4, dequantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, encode_sentences, load_fp32_reference, load_packed_model
from openquant.research_half_backbone import half_backbone_copy
from research_bnb_baseline import STSB_REVISION, SICKR_REVISION, component_correlation_deltas, pair_scores, paired_metrics, sentence_components, tokenize_batches
from research_bnb_full_encoder import sha256_file, validate_openquant_manifest


class CpuEmulatedInt4Linear(torch.nn.Module):
    """Emulate FP16 operands and FP32 accumulation; not bit-identical to Triton."""
    def __init__(self, base):
        super().__init__()
        if not isinstance(base, PackedInt4Linear) or base.packed.device.type != 'cpu':
            raise ValueError('expected a CPU packed INT4 linear')
        q = Groupwise4(base.packed.numpy().copy(), base.scales.numpy().copy(),
                       (base.out_features, base.in_features), base.group_size)
        weights = dequantize_int4_groupwise(q)
        self.register_buffer('weight32', torch.from_numpy(weights.copy()).half().float())
        self.register_buffer('bias32', None if base.bias is None else base.bias.detach().float().clone())
        self.in_features = base.in_features

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError('Linear input dimension mismatch')
        operands = x.to(torch.float16).float()
        return F.linear(operands, self.weight32, self.bias32).to(x.dtype)


def emulate_packed_linears(model):
    paths = [name for name, module in model.named_modules() if isinstance(module, PackedInt4Linear)]
    if not paths:
        raise ValueError('no packed linears to emulate')
    for path in paths:
        parent_path, _, attribute = path.rpartition('.')
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attribute, CpuEmulatedInt4Linear(getattr(parent, attribute)))
    return paths


def encode_cpu(model, batches):
    chunks = []
    with torch.inference_mode():
        for batch in batches:
            value = encode_sentences(model, batch).float()
            if not torch.isfinite(value).all():
                raise ValueError('nonfinite embeddings')
            chunks.append(value.cpu())
    return torch.cat(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source', default='models/minilm/model.safetensors')
    parser.add_argument('--archive', default='models/minilm/minilm_int4_g32.safetensors')
    parser.add_argument('--evaluation', choices=('stsb-validation', 'sickr-test'), default='stsb-validation')
    parser.add_argument('--pairs', type=int, default=64)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=32)
    parser.add_argument('--seed', type=int, default=167)
    parser.add_argument('--draws', type=int, default=500)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        parser.error('output exists; choose a new file')
    if not 3 <= args.pairs <= 128 or args.batch < 1 or not 4 <= args.max_length <= 512 or args.draws < 1:
        parser.error('invalid pairs, batch, max-length or draws')
    torch.set_num_threads(1)
    source, archive = Path(args.source), Path(args.archive)
    source_sha = sha256_file(source)
    manifest = json.loads(archive.with_suffix('.json').read_text(encoding='utf-8-sig'))
    inventory = validate_openquant_manifest(manifest, source_sha)
    if args.evaluation == 'sickr-test':
        dataset_name, dataset_revision, split = 'mteb/sickr-sts', SICKR_REVISION, 'test'
    else:
        dataset_name, dataset_revision, split = 'sentence-transformers/stsb', STSB_REVISION, 'validation'
    dataset = load_dataset(dataset_name, revision=dataset_revision, split=split)
    if args.pairs > len(dataset):
        parser.error('requested pairs exceed dataset size')
    indices = sorted(random.Random(args.seed).sample(range(len(dataset)), args.pairs))
    rows = [dataset[i] for i in indices]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch, args.max_length)
    packed, counts = load_packed_model(archive)
    if counts != {'linear': 37, 'embedding': 2}:
        raise ValueError('unexpected packed checkpoint inventory')
    candidate, conversion = half_backbone_copy(packed)
    baseline_paths = emulate_packed_linears(packed)
    candidate_paths = emulate_packed_linears(candidate)
    if baseline_paths != candidate_paths or len(baseline_paths) != 37:
        raise ValueError('emulated Linear paths do not match')
    fp32 = load_fp32_reference(source)
    reference = encode_cpu(fp32, batches)
    original = encode_cpu(packed, batches)
    mixed = encode_cpu(candidate, batches)
    labels = [float(row['score']) for row in rows]
    original_quality = {key.replace('_vs_fp16', '_vs_fp32'): value for key, value in
                        paired_metrics(labels, reference, original, seed=args.seed, draws=args.draws).items()}
    mixed_quality = {key.replace('_vs_fp16', '_vs_fp32'): value for key, value in
                     paired_metrics(labels, reference, mixed, seed=args.seed, draws=args.draws).items()}
    change = component_correlation_deltas(labels, pair_scores(original), pair_scores(mixed),
                                           sentence_components(rows), seed=args.seed, draws=args.draws)
    report = {'status': 'exploratory_dense_cpu_emulation_not_cuda', 'model': MODEL_ID,
              'source_sha256': source_sha, 'archive_sha256': sha256_file(archive), 'inventory': inventory,
              'conversion': conversion, 'dataset': dataset_name, 'split': split,
              'dataset_revision': dataset_revision, 'dataset_fingerprint': dataset._fingerprint,
              'sample_indices': indices, 'pairs': len(rows), 'batch': args.batch, 'max_length': args.max_length,
              'seed': args.seed, 'cpu_threads': torch.get_num_threads(), 'fp32_backbone_emulated': original_quality,
              'fp16_backbone_emulated': mixed_quality, 'fp16_minus_fp32_backbone_task_delta': change,
              'limitations': 'Dense CPU emulation casts quantized weights and inputs to FP16 then accumulates '
                             'FP32; it may differ from actual GPU kernels. This is a previously explored '
                             'validation sample, not independent quality, real packed model memory, latency, '
                             'VRAM or CUDA correctness evidence.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'fp32_backbone_spearman': original_quality['spearman'],
                      'fp16_backbone_spearman': mixed_quality['spearman'],
                      'delta': change['spearman_delta'],
                      'component_interval': change['spearman_delta_component_bootstrap_95pct']}, indent=2))
    print('Report:', out)


if __name__ == '__main__':
    main()
