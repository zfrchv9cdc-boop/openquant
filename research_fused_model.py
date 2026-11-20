"""Compare existing and experimental fused INT4 bias inside real MiniLM."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import statistics

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from openquant.inference_v07 import MODEL_ID, PackedInt4Linear, encode_sentences, load_fp32_reference
from openquant.research_fused_bias import int4_linear_fused_bias
from research_evaluate_plan import validate_plan
from research_minilm_sensitivity import sampled_rows, get_embeddings, quality
from research_packed_plan import packed_layers


class FusedBiasLinear(torch.nn.Module):
    """Experimental adapter: same packed weights; GEMV falls back to existing path."""
    def __init__(self, base):
        super().__init__()
        if not isinstance(base, PackedInt4Linear):
            raise TypeError('expected PackedInt4Linear')
        self.base = base
        self.register_buffer('bias32', None if base.bias is None else base.bias.float())

    def forward(self, x):
        if x.shape[-1] != self.base.in_features:
            raise ValueError('Linear input dimension mismatch')
        flat = x.reshape(-1, self.base.in_features)
        if flat.shape[0] <= 4 and self.base.in_features <= 8192:
            return self.base(x)
        result = int4_linear_fused_bias(flat.to(torch.float16).contiguous(), self.base.packed,
                                        self.base.scales, self.base.out_features,
                                        self.base.group_size, self.bias32)
        return result.reshape(*x.shape[:-1], self.base.out_features).to(x.dtype)


@contextmanager
def fused_replacements(model, layer_rows):
    originals = []
    try:
        for row in layer_rows:
            if row['choice'] != 'int4':
                continue
            path, _, attr = row['layer'].rpartition('.')
            parent = model.get_submodule(path) if path else model
            original = getattr(parent, attr)
            replacement = FusedBiasLinear(original).eval()
            originals.append((parent, attr, original))
            setattr(parent, attr, replacement)
        yield
    finally:
        for parent, attr, original in reversed(originals):
            setattr(parent, attr, original)


def batch_timings(fn_a, fn_b, repeats, seed):
    """Interleave fixed-shape eager GPU timings; returned samples are not independent."""
    with torch.inference_mode():
        for _ in range(5):
            fn_a(); fn_b()
        torch.cuda.synchronize()
        rng = random.Random(seed)
        events = []
        for _ in range(repeats):
            order = [('existing', fn_a), ('fused', fn_b)]
            rng.shuffle(order)
            for name, fn in order:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(); fn(); end.record()
                events.append((name, begin, end))
        torch.cuda.synchronize()
    values = {'existing': [], 'fused': []}
    for name, begin, end in events:
        values[name].append(float(begin.elapsed_time(end)))
    return {name: {'median_ms': statistics.median(v), 'min_ms': min(v), 'max_ms': max(v), 'samples_ms': v}
            for name, v in values.items()}


def paired_timing_difference(existing, fused, seed, draws=2000):
    """Paired per-iteration median difference; positive favors fused."""
    x, y = np.asarray(existing, dtype=np.float64), np.asarray(fused, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('need equal finite timing samples')
    delta = x - y
    rng = np.random.default_rng(seed)
    medians = np.median(delta[rng.integers(0, x.size, size=(draws, x.size))], axis=1)
    return {'paired_median_existing_minus_fused_ms': float(np.median(delta)),
            'paired_bootstrap_95pct_ms': [float(v) for v in np.quantile(medians, [.025, .975])]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--source', default='models/minilm/model.safetensors')
    p.add_argument('--pairs', type=int, default=128)
    p.add_argument('--seed', type=int, default=117)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--repeats', type=int, default=40)
    a = p.parse_args()
    if a.pairs < 3 or a.batch < 1 or a.repeats < 2 or not torch.cuda.is_available():
        p.error('CUDA, at least 3 pairs and positive batch/repeats required')
    out = Path(a.output)
    if out.exists():
        p.error('output exists; choose a new path')
    plan = json.loads(Path(a.plan).read_text(encoding='utf-8'))
    layers = validate_plan(plan)
    measurement = json.loads(Path(plan['source_report']).read_text(encoding='utf-8'))
    source = Path(a.source)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != measurement['source_sha256']:
        raise ValueError('checkpoint differs from calibration report')
    ds = load_dataset('sentence-transformers/stsb', split='validation')
    ids, rows = sampled_rows(ds, a.pairs, a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = load_fp32_reference(source).cuda().eval()
    texts = [s for row in rows for s in (row['sentence1'], row['sentence2'])]
    tokens = tok(texts[:a.batch], padding=True, truncation=True,
                 max_length=measurement['max_length'], return_tensors='pt')
    tokens = {k: v.cuda() for k, v in tokens.items()}
    with packed_layers(model, layers, measurement['group_size']):
        existing = get_embeddings(model, tok, rows, 'cuda', a.batch, measurement['max_length'])
        with fused_replacements(model, layers):
            fused = get_embeddings(model, tok, rows, 'cuda', a.batch, measurement['max_length'])
            torch.testing.assert_close(fused, existing, rtol=.003, atol=.003)
        slots = []
        for row in layers:
            if row['choice'] != 'int4':
                continue
            path, _, attr = row['layer'].rpartition('.')
            parent = model.get_submodule(path) if path else model
            base = getattr(parent, attr)
            slots.append((parent, attr, base, FusedBiasLinear(base).eval()))
        def run(use_fused):
            for parent, attr, base, replacement in slots:
                setattr(parent, attr, replacement if use_fused else base)
            return encode_sentences(model, tokens)
        try:
            timing = batch_timings(lambda: run(False), lambda: run(True), a.repeats, a.seed)
        finally:
            for parent, attr, base, _ in slots:
                setattr(parent, attr, base)
    report = {'status': 'experimental_end_to_end_fused_bias_eager', 'model': MODEL_ID,
              'source_sha256': sha, 'plan': a.plan, 'gpu': torch.cuda.get_device_name(),
              'torch': torch.__version__, 'dataset': 'sentence-transformers/stsb',
              'split': 'validation', 'fingerprint': ds._fingerprint, 'indices': ids,
              'seed': a.seed, 'token_shape': list(tokens['input_ids'].shape),
              'existing_spearman': quality(rows, existing), 'fused_spearman': quality(rows, fused),
              'max_abs_embedding_difference': float((existing-fused).abs().max()),
              'mean_abs_embedding_difference': float((existing-fused).abs().mean()),
              'repeats': a.repeats, 'timings': timing,
              'paired_timing_difference': paired_timing_difference(timing['existing']['samples_ms'], timing['fused']['samples_ms'], a.seed),
              'caveat': 'Experimental eager comparison; event timings include model execution and pooling, exclude tokenization and H2D. Both calls switch prebuilt modules inside event regions; CPU gaps and shared GPU may affect timings. No new checkpoint, external comparison, standalone VRAM or independent task evaluation.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: report[k] for k in ('token_shape', 'existing_spearman', 'fused_spearman', 'max_abs_embedding_difference', 'mean_abs_embedding_difference', 'paired_timing_difference', 'timings')}, indent=2))
    print('report', out)


if __name__ == '__main__':
    main()
