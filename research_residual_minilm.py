"""Evaluate low-rank residual recovery at no greater selected-weight bytes."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from openquant.groupwise import quantize_int4_groupwise, dequantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, load_fp32_reference
from openquant.research_residual import low_rank_residual
from openquant.research_sensitivity import pair_drift, bootstrap_mean_interval
from research_clipping_minilm import collect_importance, split_without_exact_sentence_overlap, paired_spearman_delta_interval
from research_minilm_sensitivity import sampled_rows, get_embeddings, quality
from research_packed_plan import timed_inference, tensor_bytes


class ResidualLinear(torch.nn.Module):
    """Packed INT4 plus a separate FP16 low-rank branch; no fused kernel."""
    def __init__(self, original, q, factors):
        super().__init__()
        self.base = PackedInt4Linear(original, q.data, q.scales, q.shape, q.group_size)
        self.register_buffer('left', factors[0].clone())
        self.register_buffer('right', factors[1].clone())

    def forward(self, x):
        base = self.base(x)
        z = F.linear(x.to(torch.float16), self.right)
        recovery = F.linear(z, self.left).to(base.dtype)
        return base + recovery


@contextmanager
def replace_modules(model, specs):
    originals = []
    try:
        for name, (q, factors) in specs.items():
            parent_name, _, attr = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if type(original) is not torch.nn.Linear:
                raise ValueError('expected standard Linear')
            if factors is None:
                replacement = PackedInt4Linear(original, q.data, q.scales, q.shape, q.group_size)
            else:
                replacement = ResidualLinear(original, q, factors)
            replacement = replacement.to(original.weight.device).eval()
            originals.append((parent, attr, original))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(originals):
            setattr(parent, attr, original)


def spec_bytes(q, factors):
    return q.data.nbytes + q.scales.nbytes + (0 if factors is None else sum(x.numel()*x.element_size() for x in factors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--source', default='models/minilm/model.safetensors')
    p.add_argument('--calibration-pairs', type=int, default=128)
    p.add_argument('--validation-pairs', type=int, default=512)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--max-length', type=int, default=64)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--layers', nargs='+', default=[f'encoder.layer.{i}.intermediate.dense' for i in (0, 2, 4, 5)])
    a = p.parse_args()
    if min(a.calibration_pairs, a.validation_pairs) < 10 or a.batch < 1 or a.repeats < 2 or a.rank < 1 or not 4 <= a.max_length <= 512:
        p.error('invalid experiment arguments')
    if len(set(a.layers)) != len(a.layers) or not torch.cuda.is_available():
        p.error('unique layers and CUDA are required')
    out = Path(a.output)
    if out.exists():
        p.error('output exists; select a new file')
    source = Path(a.source)
    train = load_dataset('sentence-transformers/stsb', split='train')
    valid = load_dataset('sentence-transformers/stsb', split='validation')
    train_ids, cal = sampled_rows(train, a.calibration_pairs, a.seed)
    val_ids, val = split_without_exact_sentence_overlap(cal, valid, a.validation_pairs, a.seed + 1)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    for name in a.layers:
        layer = model.get_submodule(name)
        if type(layer) is not torch.nn.Linear or a.rank > min(layer.weight.shape):
            p.error('selected layers must be Linear with compatible rank')
    start = time.perf_counter()
    importance = collect_importance(model, tok, cal, a.layers, a.batch, a.max_length)
    variants = {'int4_g32': {}, 'int4_g64': {}, 'g64_unweighted_residual': {}, 'g64_weighted_residual': {}}
    for name in a.layers:
        w = model.get_submodule(name).weight.detach()
        array = w.float().cpu().numpy()
        q32, q64 = quantize_int4_groupwise(array, 32), quantize_int4_groupwise(array, 64)
        r = w.float() - torch.from_numpy(dequantize_int4_groupwise(q64).copy()).cuda()
        unweighted = low_rank_residual(r, torch.ones(r.shape[1], device=r.device), a.rank)
        weighted = low_rank_residual(r, torch.from_numpy(importance[name]).to(r.device), a.rank)
        variants['int4_g32'][name] = (q32, None)
        variants['int4_g64'][name] = (q64, None)
        variants['g64_unweighted_residual'][name] = (q64, tuple(x.cpu() for x in unweighted))
        variants['g64_weighted_residual'][name] = (q64, tuple(x.cpu() for x in weighted))
    array_bytes = {k: sum(spec_bytes(*value) for value in v.values()) for k, v in variants.items()}
    if any(array_bytes[name] > array_bytes['int4_g32'] for name in ('g64_unweighted_residual', 'g64_weighted_residual')):
        raise ValueError('rank and shapes exceed the INT4 g32 selected-weight byte budget')
    setup_seconds = time.perf_counter() - start
    reference = get_embeddings(model, tok, val, 'cuda', a.batch, a.max_length)
    texts = [s for row in val for s in (row['sentence1'], row['sentence2'])]
    tokens = tok(texts[:a.batch], padding=True, truncation=True, max_length=a.max_length, return_tensors='pt')
    tokens = {k: v.cuda() for k, v in tokens.items()}
    results, drifts, scores = {}, {}, {}
    for method, specs in variants.items():
        with replace_modules(model, specs):
            embeddings = get_embeddings(model, tok, val, 'cuda', a.batch, a.max_length)
            timing = timed_inference(model, tokens, a.repeats)
            storage = tensor_bytes(model)
        drift = pair_drift(reference, embeddings)
        drifts[method] = drift
        scores[method] = (embeddings[0::2] * embeddings[1::2]).sum(dim=1).numpy()
        results[method] = {'pair_score_mae': float(drift.mean()), 'spearman': quality(val, embeddings),
                           'model_tensor_storage_bytes': storage, 'gpu_eager_timing': timing}
        print(method, results[method]['pair_score_mae'], results[method]['spearman'], timing['median_ms'], flush=True)
    comparisons = {}
    for name in ('int4_g64', 'g64_unweighted_residual', 'g64_weighted_residual'):
        improvement = drifts['int4_g32'] - drifts[name]
        comparisons[name] = {'drift_reduction_vs_g32': float(improvement.mean()),
            'paired_drift_95pct': bootstrap_mean_interval(improvement, seed=a.seed),
            'spearman_difference_vs_g32': results[name]['spearman'] - results['int4_g32']['spearman'],
            'paired_spearman_95pct': paired_spearman_delta_interval([r['score'] for r in val], scores['int4_g32'], scores[name], a.seed)}
    report = {'status': 'experimental_packed_int4_plus_unfused_low_rank', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'model': MODEL_ID, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'train_fingerprint': train._fingerprint, 'validation_fingerprint': valid._fingerprint,
              'train_indices': train_ids, 'validation_indices': val_ids, 'seed': a.seed,
              'layers': a.layers, 'rank': a.rank, 'group_sizes': [32, 64], 'batch': a.batch,
              'max_length': a.max_length, 'setup_seconds': setup_seconds, 'selected_weight_and_factor_bytes': array_bytes,
              'reference_spearman': quality(val, reference), 'results': results, 'comparisons': comparisons,
              'caveat': 'Validation has been explored; exact sentence overlap excluded but paraphrases remain. Low-rank correction is established prior art. Branch is unfused, includes extra FP16 GEMMs; not a checkpoint. Timings are fixed-order and shared-GPU; original modules retained. Single model and seed.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'bytes': array_bytes, 'comparisons': comparisons}, indent=2))
    print('report', out)


if __name__ == '__main__':
    main()
