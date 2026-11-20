"""Explore task-label selection of equal-format packed INT4 layer configurations.

Experimental exhaustive search; not a production converter or novelty claim.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from openquant.groupwise import quantize_int4_groupwise
from openquant.inference_v07 import MODEL_ID, load_fp32_reference
from openquant.research_clipping import quantize_clipped
from openquant.research_sensitivity import pair_drift, bootstrap_mean_interval
from research_clipping_minilm import (collect_importance, replace_with_quantized,
    split_without_exact_sentence_overlap, paired_spearman_delta_interval)
from research_minilm_sensitivity import sampled_rows, get_embeddings, quality
from research_packed_plan import tensor_bytes


def choose_calibration_candidate(measured):
    """Maximize observed labeled Spearman; deterministic tie -> fewer changes."""
    if not measured:
        raise ValueError('no candidates')
    for row in measured:
        value = row['calibration_spearman']
        if value is None or not np.isfinite(value):
            raise ValueError('calibration Spearman is undefined')
    return min(measured, key=lambda row: (-row['calibration_spearman'], sum(row['bits']), row['bits']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--source', default='models/minilm/model.safetensors')
    p.add_argument('--calibration-pairs', type=int, default=128)
    p.add_argument('--validation-pairs', type=int, default=512)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--max-length', type=int, default=64)
    p.add_argument('--group-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=91)
    p.add_argument('--layers', nargs='+', default=[f'encoder.layer.{i}.intermediate.dense' for i in (0, 2, 4, 5)])
    a = p.parse_args()
    if min(a.calibration_pairs, a.validation_pairs) < 10 or a.batch < 1 or not 4 <= a.max_length <= 512 or a.group_size < 2 or a.group_size % 2:
        p.error('invalid arguments; require at least 10 pairs')
    if len(a.layers) > 6 or len(set(a.layers)) != len(a.layers):
        p.error('choose one to six unique layers')
    if not torch.cuda.is_available():
        p.error('CUDA required')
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
        if type(model.get_submodule(name)) is not torch.nn.Linear:
            p.error('layers must be standard Linear')
    start = time.perf_counter()
    importance = collect_importance(model, tok, cal, a.layers, a.batch, a.max_length)
    baseline, weighted = {}, {}
    for name in a.layers:
        w = model.get_submodule(name).weight.detach().float().cpu().numpy()
        baseline[name] = quantize_int4_groupwise(w, a.group_size)
        weighted[name] = quantize_clipped(w, importance[name], a.group_size)
        if baseline[name].data.nbytes + baseline[name].scales.nbytes != weighted[name].data.nbytes + weighted[name].scales.nbytes:
            raise AssertionError('candidate representations differ in size')
    def encode(rows):
        return get_embeddings(model, tok, rows, 'cuda', a.batch, a.max_length)
    measured = []
    for bits in itertools.product((0, 1), repeat=len(a.layers)):
        qs = {name: weighted[name] if bit else baseline[name] for name, bit in zip(a.layers, bits)}
        with replace_with_quantized(model, qs):
            embeds = encode(cal)
        score = quality(cal, embeds)
        measured.append({'bits': bits, 'calibration_spearman': score})
        print('calibration', ''.join(map(str,bits)), score, flush=True)
    chosen = choose_calibration_candidate(measured)
    methods = {'baseline': (0,) * len(a.layers), 'weighted_all': (1,) * len(a.layers), 'task_selected': chosen['bits']}
    fp32 = encode(val)
    metrics, drift, scores = {}, {}, {}
    for method, bits in methods.items():
        qs = {name: weighted[name] if bit else baseline[name] for name, bit in zip(a.layers, bits)}
        with replace_with_quantized(model, qs):
            storage = tensor_bytes(model)
            embeds = encode(val)
        drift[method] = pair_drift(fp32, embeds)
        scores[method] = (embeds[0::2] * embeds[1::2]).sum(dim=1).numpy()
        metrics[method] = {'choices': list(bits), 'spearman': quality(val, embeds),
                           'score_drift_mae': float(drift[method].mean()),
                           'model_tensor_storage_bytes': storage}
    if len({x['model_tensor_storage_bytes'] for x in metrics.values()}) != 1:
        raise AssertionError('model storage differs between candidates')
    comparisons = {}
    for method in ('weighted_all', 'task_selected'):
        if metrics[method]['spearman'] is None or metrics['baseline']['spearman'] is None:
            raise ValueError('validation correlation undefined')
        comparisons[method] = {
            'spearman_delta_vs_baseline': metrics[method]['spearman'] - metrics['baseline']['spearman'],
            'paired_bootstrap_95pct': paired_spearman_delta_interval([r['score'] for r in val], scores['baseline'], scores[method], a.seed),
            'drift_improvement_vs_baseline': float((drift['baseline'] - drift[method]).mean()),
            'drift_improvement_paired_95pct': bootstrap_mean_interval(drift['baseline'] - drift[method], seed=a.seed)}
    report = {'status': 'exploratory_task_selection_real_packed_int4', 'dataset': 'sentence-transformers/stsb',
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'model': MODEL_ID,
              'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'train_fingerprint': train._fingerprint,
              'validation_fingerprint': valid._fingerprint, 'calibration_indices': train_ids, 'validation_indices': val_ids,
              'seed': a.seed, 'layers': a.layers, 'batch': a.batch, 'max_length': a.max_length, 'group_size': a.group_size,
              'array_bytes': sum(q.data.nbytes + q.scales.nbytes for q in baseline.values()),
              'search_candidates': measured, 'chosen': chosen, 'validation_fp32_spearman': quality(val, fp32),
              'validation_results': metrics, 'comparisons': comparisons, 'wall_seconds': time.perf_counter() - start,
              'caveat': 'Exploratory validation previously used; train-selected configurations can overfit. Exact text overlap filtered, paraphrases may remain. Same model bytes and kernel, but latency and peak VRAM not measured; no independent model/dataset or external baseline. Selection on labels is established prior art.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'chosen': chosen, 'validation_results': metrics, 'comparisons': comparisons}, indent=2))
    print('report', out)


if __name__ == '__main__':
    main()
