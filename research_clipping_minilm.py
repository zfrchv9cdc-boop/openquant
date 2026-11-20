"""Equal-format clipping ablation on pretrained MiniLM; experimental research only."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from scipy.stats import rankdata
from datasets import load_dataset
from transformers import AutoTokenizer
from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, load_fp32_reference
from openquant.research_clipping import quantize_clipped
from openquant.research_sensitivity import pair_drift, bootstrap_mean_interval
from research_minilm_sensitivity import sampled_rows, get_embeddings, quality
from research_packed_plan import timed_inference, tensor_bytes


def normal(text):
    return ' '.join(text.casefold().split())


def paired_spearman_delta_interval(gold, base, candidate, seed, draws=1000):
    """Paired bootstrap for candidate-minus-baseline Spearman; descriptive."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (gold, base, candidate)]
    if any(x.ndim != 1 or len(x) < 3 or x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays):
        raise ValueError('expected matching finite scores for at least three pairs')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arrays[0]), size=(draws, len(arrays[0])))
    ranks = [rankdata(x[indices], axis=1) for x in arrays]
    centered = [r - r.mean(axis=1, keepdims=True) for r in ranks]
    def correlation(a, b):
        numerator = np.sum(a * b, axis=1)
        denom = np.sqrt(np.sum(a*a, axis=1) * np.sum(b*b, axis=1))
        return np.divide(numerator, denom, out=np.full_like(numerator, np.nan), where=denom != 0)
    delta = correlation(centered[0], centered[2]) - correlation(centered[0], centered[1])
    # Some resamples can be constant even when the original scores vary.
    # Drop those draws; intervals are conditional on nonconstant resamples.
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        raise ValueError('all bootstrap samples have undefined correlation')
    return [float(v) for v in np.quantile(delta, [.025, .975])]


def split_without_exact_sentence_overlap(calibration, validation, count, seed):
    used = {normal(row[key]) for row in calibration for key in ('sentence1', 'sentence2')}
    eligible = [i for i, row in enumerate(validation)
                if normal(row['sentence1']) not in used and normal(row['sentence2']) not in used]
    if len(eligible) < count:
        raise ValueError('not enough validation pairs after removing exact sentence overlap')
    ids = sorted(random.Random(seed).sample(eligible, count))
    return ids, [validation[i] for i in ids]


def collect_importance(model, tokenizer, rows, names, batch, length):
    totals, counts, hooks = {}, {}, []
    active_mask = None
    for name in names:
        module = model.get_submodule(name)
        def capture(_module, inputs, name=name):
            x = inputs[0].detach().float()
            selected = x[active_mask.bool()]
            value = selected.square().sum(dim=0).cpu().numpy().astype(np.float64)
            totals[name] = totals.get(name, np.zeros_like(value)) + value
            counts[name] = counts.get(name, 0) + selected.shape[0]
        hooks.append(module.register_forward_pre_hook(capture))
    texts = [s for row in rows for s in (row['sentence1'], row['sentence2'])]
    try:
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                tokens = tokenizer(texts[i:i+batch], padding=True, truncation=True,
                                   max_length=length, return_tensors='pt')
                tokens = {k: v.cuda() for k, v in tokens.items()}
                active_mask = tokens['attention_mask']
                model(**tokens)
    finally:
        for hook in hooks:
            hook.remove()
    if any(counts.get(name, 0) == 0 for name in names):
        raise ValueError('missing calibration activations')
    return {name: (totals[name] / counts[name]).astype(np.float32) for name in names}


@contextmanager
def replace_with_quantized(model, qs):
    originals = []
    try:
        for name, q in qs.items():
            parent_name, _, attr = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, attr)
            if type(original) is not torch.nn.Linear:
                raise ValueError('expected standard Linear')
            new = PackedInt4Linear(original, q.data, q.scales, q.shape, q.group_size).cuda().eval()
            originals.append((parent, attr, original))
            setattr(parent, attr, new)
        yield
    finally:
        for parent, attr, original in reversed(originals):
            setattr(parent, attr, original)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--source', default='models/minilm/model.safetensors')
    p.add_argument('--calibration-pairs', type=int, default=128)
    p.add_argument('--validation-pairs', type=int, default=256)
    p.add_argument('--eval-split', choices=('validation', 'test'), default='validation')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--max-length', type=int, default=64)
    p.add_argument('--group-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=81)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--layers', nargs='+', default=[f'encoder.layer.{i}.intermediate.dense' for i in (0, 2, 4, 5)])
    a = p.parse_args()
    if min(a.calibration_pairs, a.validation_pairs) < 3 or a.batch < 1 or a.repeats < 2 or not 4 <= a.max_length <= 512 or a.group_size < 2 or a.group_size % 2:
        p.error('invalid experiment arguments')
    if len(set(a.layers)) != len(a.layers):
        p.error('duplicate layer names')
    if not torch.cuda.is_available():
        p.error('CUDA required')
    out = Path(a.output)
    if out.exists():
        p.error('output exists; select a new file')
    source = Path(a.source)
    train = load_dataset('sentence-transformers/stsb', split='train')
    valid = load_dataset('sentence-transformers/stsb', split=a.eval_split)
    train_ids, calibration = sampled_rows(train, a.calibration_pairs, a.seed)
    valid_ids, heldout = split_without_exact_sentence_overlap(calibration, valid, a.validation_pairs, a.seed + 1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    for name in a.layers:
        if type(model.get_submodule(name)) is not torch.nn.Linear:
            p.error('all selected layers must be standard Linear')
    begin = time.perf_counter()
    importance = collect_importance(model, tokenizer, calibration, a.layers, a.batch, a.max_length)
    cal_seconds = time.perf_counter() - begin
    formats = {'baseline': {}, 'weight_mse_clipping': {}, 'activation_weighted_clipping': {}}
    quant_seconds = {}
    for name in a.layers:
        weights = model.get_submodule(name).weight.detach().float().cpu().numpy()
        for method in formats:
            start = time.perf_counter()
            if method == 'baseline':
                q = quantize_int4_groupwise(weights, a.group_size)
            else:
                imp = np.ones(weights.shape[1], np.float32) if method == 'weight_mse_clipping' else importance[name]
                q = quantize_clipped(weights, imp, a.group_size)
            formats[method][name] = q
            quant_seconds[method] = quant_seconds.get(method, 0.0) + time.perf_counter() - start
    bytes_by_method = {k: sum(q.data.nbytes + q.scales.nbytes for q in v.values()) for k, v in formats.items()}
    if len(set(bytes_by_method.values())) != 1:
        raise AssertionError('formats must have identical array sizes')
    reference = get_embeddings(model, tokenizer, heldout, 'cuda', a.batch, a.max_length)
    texts = [s for row in heldout for s in (row['sentence1'], row['sentence2'])]
    tokens = tokenizer(texts[:a.batch], padding=True, truncation=True, max_length=a.max_length, return_tensors='pt')
    tokens = {k: v.cuda() for k, v in tokens.items()}
    results, drifts, scores = {}, {}, {}
    for method, qs in formats.items():
        with replace_with_quantized(model, qs):
            out_embeddings = get_embeddings(model, tokenizer, heldout, 'cuda', a.batch, a.max_length)
            drift = pair_drift(reference, out_embeddings)
            timing = timed_inference(model, tokens, a.repeats)
            results[method] = {'score_drift_mae': float(drift.mean()),
                               'drift_bootstrap_95pct': bootstrap_mean_interval(drift, seed=a.seed),
                               'spearman': quality(heldout, out_embeddings),
                               'model_tensor_storage_bytes': tensor_bytes(model),
                               'gpu_eager_timing': timing}
            drifts[method] = drift
            scores[method] = (out_embeddings[0::2] * out_embeddings[1::2]).sum(dim=1).numpy()
        print(method, 'drift', results[method]['score_drift_mae'], 'spearman', results[method]['spearman'], flush=True)
    paired = {}
    for method in ('weight_mse_clipping', 'activation_weighted_clipping'):
        delta = drifts['baseline'] - drifts[method]
        paired[method] = {'mean_baseline_minus_candidate_absolute_drift': float(delta.mean()),
                          'paired_bootstrap_95pct': bootstrap_mean_interval(delta, seed=a.seed),
                          'spearman_candidate_minus_baseline': results[method]['spearman'] - results['baseline']['spearman'],
                          'spearman_delta_paired_bootstrap_95pct': paired_spearman_delta_interval(
                              [row['score'] for row in heldout], scores['baseline'], scores[method], a.seed)}
    report = {'status': 'experimental_packed_int4_clipping_ablation',
              'prior_art': 'Clipping search and activation-weighted objectives are established; no originality claim.',
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'model': MODEL_ID,
              'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'layers': a.layers,
              'train_fingerprint': train._fingerprint, 'evaluation_split': a.eval_split, 'evaluation_fingerprint': valid._fingerprint,
              'train_indices': train_ids, 'evaluation_indices': valid_ids, 'seed': a.seed,
              'exact_normalized_sentence_overlap_excluded': True, 'batch': a.batch,
              'max_length': a.max_length, 'group_size': a.group_size,
              'ratios': [1., .95, .90, .85, .80, .75], 'weight_array_bytes': bytes_by_method,
              'calibration_seconds': cal_seconds, 'quantization_seconds': quant_seconds,
              'reference_spearman': quality(heldout, reference), 'results': results, 'paired_drift_differences': paired,
              'caveat': 'Exact sentence filtering does not exclude paraphrases. Validation was explored previously; test is used only when explicitly requested. Timings are eager on shared GPU in fixed order, no FP16 or external baseline; original modules retained for restoration. Intervals resample pairs, not independent datasets.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print('reference spearman', report['reference_spearman'])
    print('paired differences', json.dumps(paired))
    print('report', out)


if __name__ == '__main__':
    main()
