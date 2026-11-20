"""Interleaved full-encoder OpenQuant vs bitsandbytes latency diagnostic."""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from openquant.inference_v07 import MODEL_ID, encode_sentences, load_fp32_reference, load_packed_model
from research_bnb_baseline import SICKR_REVISION
from research_bnb_full_encoder import load_bnb, replace_with_bnb_nf4, sha256_file, validate_openquant_manifest
from research_fused_bias_end_to_end import (parse_shape, tokenize_shape, eager_measure, median_interval,
    paired_delta_stats, capture_graph, graph_measure_interleaved)
from research_packed_plan import tensor_bytes


def sample_texts(dataset, count, seed):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > len(dataset):
        raise ValueError('invalid sample count')
    ids = sorted(random.Random(seed).sample(range(len(dataset)), count))
    return ids, [dataset[i]['sentence1'] for i in ids]


def parse_gpu_utilization(text):
    """Parse one nvidia-smi utilization sample and fail closed if ambiguous."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError('expected exactly one GPU utilization sample')
    try:
        value = int(lines[0].removesuffix('%').strip())
    except ValueError as exc:
        raise ValueError('unavailable GPU utilization') from exc
    if not 0 <= value <= 100:
        raise ValueError('invalid GPU utilization')
    return value


def parse_running_game_names(text):
    """Identify known active user games from Windows tasklist CSV output."""
    known = {'fc27.exe', 'oar-win64-shipping.exe', 'rob run.exe'}
    return sorted({row[0] for row in csv.reader(text.splitlines()) if row and row[0].casefold() in known})


def check_no_known_game():
    proc = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'], capture_output=True,
                          text=True, timeout=10, check=True)
    games = parse_running_game_names(proc.stdout)
    if games:
        raise RuntimeError('benchmark deferred while known user game is running: ' + ', '.join(games))


def check_idle_gpu(max_utilization, samples=3):
    """Avoid starting a latency run while a visible workload is active."""
    observations = []
    check_no_known_game()
    for i in range(samples):
        proc = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=utilization.gpu',
                               '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=10, check=True)
        observations.append(parse_gpu_utilization(proc.stdout))
        if i + 1 < samples:
            time.sleep(1)
    if max(observations) > max_utilization:
        raise RuntimeError(f'GPU busy; observed utilization {observations}%, limit {max_utilization}%')
    check_no_known_game()
    return observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--bnb-package-root', required=True)
    p.add_argument('--source', default='models/minilm/model.safetensors')
    p.add_argument('--archive', default='models/minilm/minilm_int4_g32.safetensors')
    p.add_argument('--shapes', nargs='+', default=['1x16', '4x32', '8x64'])
    p.add_argument('--repeats', type=int, default=40)
    p.add_argument('--seed', type=int, default=139)
    p.add_argument('--min-free-mb', type=int, default=2048)
    p.add_argument('--max-gpu-utilization', type=int, default=20)
    p.add_argument('--skip-graphs', action='store_true')
    a = p.parse_args()
    if not torch.cuda.is_available() or a.repeats < 2 or a.min_free_mb < 0 or not 0 <= a.max_gpu_utilization <= 100:
        p.error('CUDA, at least 2 repeats, a nonnegative memory gate and utilization limit 0..100 are required')
    out = Path(a.output)
    if out.exists():
        p.error('output exists; choose a new path')
    shapes = [parse_shape(s) for s in a.shapes]
    if len(set(shapes)) != len(shapes):
        p.error('duplicate shapes')
    source, archive = Path(a.source), Path(a.archive)
    manifest = json.loads(archive.with_suffix('.json').read_text(encoding='utf-8-sig'))
    source_hash = sha256_file(source)
    inventory = validate_openquant_manifest(manifest, source_hash)
    observed_utilization = check_idle_gpu(a.max_gpu_utilization)
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < a.min_free_mb * 1024 * 1024:
        p.error('not enough free GPU memory for requested safety threshold')
    bnb = load_bnb(a.bnb_package_root)
    ds = load_dataset('mteb/sickr-sts', revision=SICKR_REVISION, split='test')
    ids, texts = sample_texts(ds, max(x[0] for x in shapes), a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    fp16 = load_fp32_reference(source).to(device='cuda', dtype=torch.float16).eval()
    oq, counts = load_packed_model(archive)
    oq = oq.cuda().eval()
    bn = load_fp32_reference(source).to(device='cuda', dtype=torch.float16).eval()
    start = time.perf_counter()
    conversion = replace_with_bnb_nf4(bn, bnb, device='cuda')
    torch.cuda.synchronize()
    conversion_seconds = time.perf_counter() - start
    models = {'fp16': fp16, 'openquant': oq, 'bnb_nf4': bn}
    results = []
    for index, (batch, sequence) in enumerate(shapes):
        # This catches known user games launched after initial preflight.
        check_no_known_game()
        tokens = tokenize_shape(tok, texts, batch, sequence, 'cuda')
        ops = {name: (lambda model=model: encode_sentences(model, tokens)) for name, model in models.items()}
        with torch.inference_mode():
            outputs = {name: fn() for name, fn in ops.items()}
            if any(not torch.isfinite(x).all().item() for x in outputs.values()):
                raise ValueError('nonfinite model output')
        values = eager_measure(ops, a.repeats, a.seed + index)
        eager = {name: {'median_ms': statistics.median(v), 'median_bootstrap_95pct_ms': median_interval(v, a.seed + index),
                        'samples_ms': v} for name, v in values.items()}
        eager_paired = {name: paired_delta_stats(values['bnb_nf4'], values[name], a.seed + index)
                        for name in ('openquant', 'fp16')}
        graphs, graph_paired = {}, {}
        if not a.skip_graphs:
            captures = {name: capture_graph(model, tokens, a.min_free_mb * 1024 * 1024)
                        for name, model in models.items()}
            graphs = graph_measure_interleaved(captures, a.repeats, a.seed + index)
            if graphs['bnb_nf4'].get('status') == 'captured':
                for name in ('openquant', 'fp16'):
                    if graphs[name].get('status') == 'captured':
                        graph_paired[name] = paired_delta_stats(graphs['bnb_nf4']['samples_ms'], graphs[name]['samples_ms'], a.seed + index)
            del captures
        row = {'shape': [batch, sequence], 'eager': eager, 'eager_delta_vs_bnb': eager_paired,
               'graphs': graphs, 'graph_delta_vs_bnb': graph_paired}
        results.append(row)
        print(batch, sequence, {name: round(v['median_ms'], 4) for name, v in eager.items()},
              {name: (round(v['median_ms'], 4) if v.get('status') == 'captured' else v.get('status'))
               for name, v in graphs.items()}, flush=True)
    check_no_known_game()
    report = {'status': 'experimental_interleaved_full_encoder', 'model': MODEL_ID,
              'source_sha256': source_hash, 'archive_sha256': sha256_file(archive), 'manifest_inventory': inventory,
              'dataset': 'mteb/sickr-sts', 'dataset_revision': SICKR_REVISION, 'dataset_fingerprint': ds._fingerprint,
              'sample_indices': ids, 'seed': a.seed, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'preflight_gpu_utilization_percent': observed_utilization,
              'bnb_version': bnb.__version__, 'bnb_conversion_seconds': conversion_seconds,
              'bnb_linear_count': conversion['layer_count'], 'openquant_counts': counts,
              'registered_tensor_bytes': {name: tensor_bytes(model) for name, model in models.items()},
              'repeats': a.repeats, 'shapes': results,
              'caveat': 'Registered BNB storage omits unregistered quantization-state tensors; use serialized state report for comparison. Different quantizers and embedding precision. The known-game check is not exhaustive and utilization samples cannot guarantee an uncontended run. CUDA events exclude tokenization/H2D, include model+pooling; randomized interleaving reduces but does not eliminate temporal noise. Graph capture failure is reported. One machine; quality and standalone peak VRAM not measured in this timing study.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print('report', out)


if __name__ == '__main__':
    main()
