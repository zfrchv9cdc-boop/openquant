"""Experimental fused packed-embedding benchmark on the real MiniLM checkpoint.

Reports matched eager and graph inference, against original OpenQuant and FP16.
Requires an idle CUDA GPU and never changes production model implementations.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import (MODEL_ID, PackedInt4Embedding, encode_sentences,
                                    load_fp32_reference, load_packed_model)
from openquant.research_fused_embedding import fused_packed_embedding
from research_bnb_baseline import STSB_REVISION
from research_bnb_full_encoder import sha256_file, validate_openquant_manifest
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (capture_graph, eager_measure, graph_measure_interleaved,
                                            median_interval, paired_delta_stats, parse_shape, tokenize_shape)
from research_packed_plan import tensor_bytes


class ResearchFusedEmbedding(torch.nn.Module):
    """Adapter for validated tokenizer and model-generated position IDs only."""
    def __init__(self, base):
        super().__init__()
        if not isinstance(base, PackedInt4Embedding):
            raise TypeError('expected packed embedding')
        self.base = base
        self.embedding_dim = base.embedding_dim
        self.num_embeddings = base.num_embeddings
        self.padding_idx = base.padding_idx

    def forward(self, ids):
        return fused_packed_embedding(ids, self.base.packed, self.base.scales,
                                      self.base.embedding_dim, self.base.group_size,
                                      trusted_indices=True)


def replace_embeddings(model):
    paths = [name for name, module in model.named_modules()
             if name and isinstance(module, PackedInt4Embedding)]
    if set(paths) != {'embeddings.word_embeddings', 'embeddings.position_embeddings'}:
        raise ValueError('unexpected packed embedding inventory')
    for name in paths:
        parent_path, _, attribute = name.rpartition('.')
        parent = model.get_submodule(parent_path)
        setattr(parent, attribute, ResearchFusedEmbedding(getattr(parent, attribute)).eval())
    return paths


def summary(values, seed):
    return {name: {'median_ms': statistics.median(samples),
                   'median_bootstrap_95pct_ms': median_interval(samples, seed),
                   'samples_ms': samples} for name, samples in values.items()}


def first_call(fn):
    """Wall time including synchronization and compilation on cache misses."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, (time.perf_counter() - start) * 1000.0


def text_to_ready_embedding_wall_ms(model, tokenizer, texts, length):
    """Measure a real text request through tokenization and CPU-ready output."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    encoded = tokenizer(texts, padding='max_length', truncation=True,
                        max_length=length, return_tensors='pt')
    tokens = {key: value.cuda().contiguous() for key, value in encoded.items()}
    with torch.inference_mode():
        output = encode_sentences(model, tokens)
    torch.cuda.synchronize()
    ready = output.cpu()
    torch.cuda.synchronize()
    if not torch.isfinite(ready).all().item():
        raise RuntimeError('text request produced nonfinite embeddings')
    return (time.perf_counter() - start) * 1000.0


def interleaved_text_request_measure(models, tokenizer, texts, length, repeats, seed):
    """Interleave tokenizer-to-CPU-output timings for matched model variants."""
    if repeats < 3 or len(texts) < 1:
        raise ValueError('text timing requires at least three repeats and one text')
    samples = {name: [] for name in models}
    for model in models.values():
        text_to_ready_embedding_wall_ms(model, tokenizer, texts, length)
    torch.cuda.synchronize()
    rng = random.Random(seed)
    for _ in range(repeats):
        order = list(models)
        rng.shuffle(order)
        for name in order:
            samples[name].append(text_to_ready_embedding_wall_ms(
                models[name], tokenizer, texts, length))
    return {
        name: {
            'median_ms': statistics.median(values),
            'derived_texts_per_second': len(texts) * 1000.0 / statistics.median(values),
            'throughput_definition': 'batch size divided by median synchronous text-to-CPU-output request time; not concurrent saturation throughput',
            'median_bootstrap_95pct_ms': median_interval(values, seed),
            'samples_ms': values,
            'scope': 'tokenize text + host-to-device + encoder + synchronization + output-to-CPU',
        }
        for name, values in samples.items()
    }


def evaluate_screen(results):
    """Apply the fixed exploratory graph screen; missing evidence is inconclusive."""
    required = {(1, 16), (4, 32), (8, 64)}
    if len(results) != len(required) or {tuple(row['shape']) for row in results} != required:
        return {'status': 'inconclusive', 'reason': 'required shapes not all measured'}
    ratios, significant_gain = {}, False
    for row in results:
        graphs = row.get('cuda_graph', {})
        reference, candidate = graphs.get('openquant', {}), graphs.get('fused_embedding', {})
        delta = row.get('graph_delta_vs_openquant', {}).get('fused_embedding', {})
        if (reference.get('status') != 'captured' or candidate.get('status') != 'captured'
                or reference.get('replay_validation', {}).get('status') != 'passed'
                or candidate.get('replay_validation', {}).get('status') != 'passed'):
            return {'status': 'inconclusive', 'reason': 'missing validated CUDA graph'}
        base_ms, candidate_ms = reference.get('median_ms'), candidate.get('median_ms')
        interval = delta.get('paired_median_bootstrap_95pct_ms')
        if (not isinstance(base_ms, (int, float)) or not isinstance(candidate_ms, (int, float))
                or not math.isfinite(base_ms) or not math.isfinite(candidate_ms)
                or base_ms <= 0 or candidate_ms <= 0 or not isinstance(interval, list)
                or len(interval) != 2 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in interval)):
            return {'status': 'inconclusive', 'reason': 'invalid graph timing evidence'}
        ratio = candidate_ms / base_ms
        ratios['x'.join(str(value) for value in row['shape'])] = ratio
        significant_gain |= ratio <= .90 and interval[1] < 0
    passed = max(ratios.values()) <= 1.05 and significant_gain
    return {'status': 'pass' if passed else 'fail', 'fused_to_original_graph_median_ratios': ratios,
            'one_shape_at_least_10pct_faster_with_negative_interval': significant_gain,
            'meaning': 'exploratory single-session screen, not production or Pareto validation'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--source', default='models/minilm/model.safetensors')
    p.add_argument('--archive', default='models/minilm/minilm_int4_g32.safetensors')
    p.add_argument('--shapes', nargs='+', default=['1x16', '4x32', '8x64'])
    p.add_argument('--repeats', type=int, default=40)
    p.add_argument('--text-repeats', type=int, default=25)
    p.add_argument('--seed', type=int, default=157)
    p.add_argument('--min-free-mb', type=int, default=2048)
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        p.error('output exists; choose a new path')
    if args.repeats < 2 or args.text_repeats < 3 or args.min_free_mb < 0:
        p.error('graph repeats >= 2, text repeats >= 3, and min-free-mb >= 0 are required')
    shapes = [parse_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes):
        p.error('duplicate shape')
    utilization = check_idle_gpu(20)
    if not torch.cuda.is_available():
        p.error('CUDA required')
    if torch.cuda.mem_get_info()[0] < args.min_free_mb * 1024 * 1024:
        p.error('insufficient free GPU memory')
    source, archive = Path(args.source), Path(args.archive)
    manifest = json.loads(archive.with_suffix('.json').read_text(encoding='utf-8-sig'))
    inventory = validate_openquant_manifest(manifest, sha256_file(source))
    dataset = load_dataset('sentence-transformers/stsb', revision=STSB_REVISION, split='validation')
    count = max(batch for batch, _ in shapes)
    indices = sorted(random.Random(args.seed).sample(range(len(dataset)), count))
    texts = [dataset[index]['sentence1'] for index in indices]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    original, counts = load_packed_model(archive)
    if counts != {'linear': 37, 'embedding': 2}:
        raise ValueError('unexpected packed checkpoint inventory')
    fused = deepcopy(original)
    replaced = replace_embeddings(fused)
    fp16 = load_fp32_reference(source).half().eval()
    models = {'openquant': original.cuda().eval(), 'fused_embedding': fused.cuda().eval(),
              'fp16': fp16.cuda().eval()}
    model_storage = {name: tensor_bytes(model) for name, model in models.items()}
    results = []
    for number, (batch, length) in enumerate(shapes):
        check_no_known_game()
        tokens = tokenize_shape(tokenizer, texts, batch, length, 'cuda')
        # Validate once outside the timed region; kernels receive trusted IDs.
        word_ids = tokens['input_ids']
        if word_ids.min().item() < 0 or word_ids.max().item() >= fused.embeddings.word_embeddings.num_embeddings:
            raise ValueError('tokenizer produced an invalid word ID')
        if length > fused.embeddings.position_embeddings.num_embeddings:
            raise ValueError('position ID exceeds the packed embedding')
        with torch.inference_mode():
            positions = torch.arange(length, dtype=torch.int64, device='cuda')[None, :]
            first_calls = {}
            for slot, token_ids in (('word_embeddings', word_ids), ('position_embeddings', positions)):
                reference_lookup, original_ms = first_call(lambda: getattr(original.embeddings, slot)(token_ids))
                fused_lookup, fused_ms = first_call(lambda: getattr(fused.embeddings, slot)(token_ids))
                torch.testing.assert_close(fused_lookup, reference_lookup, rtol=0, atol=0)
                first_calls[slot] = {'original_wall_ms': original_ms, 'fused_wall_ms': fused_ms,
                                     'max_abs_error': float((fused_lookup - reference_lookup).abs().max().item())}
            outputs = {name: encode_sentences(model, tokens) for name, model in models.items()}
            torch.testing.assert_close(outputs['fused_embedding'], outputs['openquant'], rtol=1e-5, atol=1e-6)
        error = (outputs['fused_embedding'] - outputs['openquant']).abs()
        ops = {name: (lambda model=model: encode_sentences(model, tokens)) for name, model in models.items()}
        eager = eager_measure(ops, args.repeats, args.seed + number)
        captures = {name: capture_graph(model, tokens, args.min_free_mb * 1024 * 1024)
                    for name, model in models.items()}
        graphs = graph_measure_interleaved(captures, args.repeats, args.seed + number)
        graph_deltas = {name: paired_delta_stats(graphs['openquant']['samples_ms'], graphs[name]['samples_ms'], args.seed + number)
                        for name in ('fused_embedding', 'fp16')
                        if graphs['openquant'].get('status') == 'captured' and graphs[name].get('status') == 'captured'}
        request_texts = texts[:batch]
        text_wall = interleaved_text_request_measure(
            models, tokenizer, request_texts, length,
            args.text_repeats, args.seed + number)
        text_deltas = {name: paired_delta_stats(
            text_wall['openquant']['samples_ms'], text_wall[name]['samples_ms'],
            args.seed + number)
            for name in ('fused_embedding', 'fp16')}
        results.append({'shape': [batch, length], 'max_abs_embedding_error_vs_openquant': float(error.max().item()),
                        'first_embedding_calls': first_calls,
                        'eager': summary(eager, args.seed + number),
                        'eager_delta_vs_openquant': {name: paired_delta_stats(eager['openquant'], eager[name], args.seed + number)
                                                    for name in ('fused_embedding', 'fp16')},
                        'cuda_graph': graphs, 'graph_delta_vs_openquant': graph_deltas,
                        'text_to_ready_embedding_wall': {
                            'request_sentence_count': len(request_texts),
                            'results': text_wall,
                            'paired_delta_vs_openquant': text_deltas,
                        }})
        del captures
        print('completed shape', batch, length, flush=True)
    check_no_known_game()
    report = {'status': 'experimental_fused_packed_embedding', 'gpu': torch.cuda.get_device_name(),
              'torch': torch.__version__, 'source_sha256': sha256_file(source), 'archive_sha256': sha256_file(archive),
              'inventory': inventory, 'replaced_paths': replaced, 'dataset_revision': STSB_REVISION,
              'dataset_fingerprint': dataset._fingerprint, 'sample_indices': indices, 'seed': args.seed,
              'preflight_utilization_percent': utilization, 'model_tensor_bytes': model_storage,
              'results': results, 'exploratory_screen': evaluate_screen(results),
              'limitations': 'CUDA Graph and eager sections use pretokenized device-resident inputs; '
              'text_to_ready_embedding_wall includes tokenization, transfers, synchronization and output copy. '
              'Matched execution modes only. CUDA events can include host scheduling gaps. '
              'Interleaved samples are correlated; no independent dataset task or peak VRAM evaluation. '
              'First-call wall time includes synchronization and compilation only on cache misses. '
              'Trusted index mode relies on the model/tokenizer validation performed outside timing. '
              'The idle guard cannot detect all GPU workloads.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('Report:', out)


if __name__ == '__main__':
    main()
