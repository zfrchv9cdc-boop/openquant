"""GPU research screen for FP16 backbone using an actual packed checkpoint."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import statistics

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from openquant.inference_v07 import MODEL_ID, encode_sentences, load_fp32_reference, load_packed_model
from openquant.research_half_backbone import half_backbone_copy, fuse_half_embeddings
from research_bnb_baseline import STSB_REVISION, component_correlation_deltas, pair_scores, paired_metrics, sentence_components, tokenize_batches
from research_bnb_full_encoder import encode_batches, sha256_file, validate_openquant_manifest
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (capture_graph, eager_measure, graph_measure_interleaved,
                                            median_interval, paired_delta_stats, tokenize_shape)
from research_fused_embedding_benchmark import evaluate_screen
from research_packed_plan import tensor_bytes


def half_screen(rows, quality_delta, protocol):
    """Combine the fixed graph screen and paired task noninferiority screen."""
    expected = {'pairs': 256, 'seed': 171, 'batch': 8, 'max_length': 64, 'draws': 2000,
                'repeats': 40, 'include_fused_embedding': False}
    if protocol != expected:
        return {'status': 'inconclusive', 'reason': 'run differs from the frozen protocol'}
    mapped = []
    for row in rows:
        graph = row.get('cuda_graph', {})
        fp16_graph = graph.get('fp16', {})
        if (fp16_graph.get('status') != 'captured'
                or fp16_graph.get('replay_validation', {}).get('status') != 'passed'):
            return {'status': 'inconclusive', 'reason': 'missing validated FP16 graph'}
        delta = row.get('graph_delta_vs_openquant', {})
        mapped.append({'shape': row['shape'],
                       'cuda_graph': {'openquant': graph.get('openquant', {}),
                                      'fused_embedding': graph.get('half_backbone', {})},
                       'graph_delta_vs_openquant': {'fused_embedding': delta.get('half_backbone', {})}})
    speed = evaluate_screen(mapped)
    interval = quality_delta.get('spearman_delta_component_bootstrap_95pct')
    if (not isinstance(interval, list) or len(interval) != 2 or
            any(not isinstance(value, (float, int)) or not math.isfinite(value) for value in interval)
            or interval[0] > interval[1]):
        return {'status': 'inconclusive', 'reason': 'missing quality interval', 'speed': speed}
    quality_pass = interval[0] >= -.01
    if speed['status'] == 'inconclusive':
        status = 'inconclusive'
    else:
        status = 'pass' if speed['status'] == 'pass' and quality_pass else 'fail'
    return {'status': status, 'speed': speed, 'quality_noninferiority_pass': quality_pass,
            'minimum_permitted_spearman_delta': -.01,
            'quality_delta_component_bootstrap_95pct': interval,
            'meaning': 'exploratory single-model screen; not independent validation or production approval'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source', default='models/minilm/model.safetensors')
    parser.add_argument('--archive', default='models/minilm/minilm_int4_g32.safetensors')
    parser.add_argument('--pairs', type=int, default=256)
    parser.add_argument('--seed', type=int, default=171)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--repeats', type=int, default=40)
    parser.add_argument('--min-free-mb', type=int, default=2048)
    parser.add_argument('--include-fused-embedding', action='store_true',
                        help='add experimental fused FP16 embedding path; frozen screen becomes inconclusive')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error('output exists; choose a new report path')
    if (args.pairs < 3 or args.batch < 1 or not 4 <= args.max_length <= 512
            or args.draws < 1 or args.repeats < 2 or args.min_free_mb < 0):
        parser.error('invalid pair, batch, length, draw, repeat or memory setting')
    utilization = check_idle_gpu(20)
    if not torch.cuda.is_available():
        parser.error('CUDA required')
    if torch.cuda.mem_get_info()[0] < args.min_free_mb * 1024 * 1024:
        parser.error('insufficient free GPU memory')
    source, archive = Path(args.source), Path(args.archive)
    source_sha = sha256_file(source)
    manifest = json.loads(archive.with_suffix('.json').read_text(encoding='utf-8-sig'))
    inventory = validate_openquant_manifest(manifest, source_sha)
    dataset = load_dataset('sentence-transformers/stsb', revision=STSB_REVISION, split='validation')
    if args.pairs > len(dataset):
        parser.error('requested pairs exceed split')
    ids = sorted(random.Random(args.seed).sample(range(len(dataset)), args.pairs))
    rows = [dataset[index] for index in ids]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    batches = tokenize_batches(tokenizer, rows, args.batch, args.max_length)
    original, counts = load_packed_model(archive)
    if counts != {'linear': 37, 'embedding': 2}:
        raise ValueError('unexpected packed checkpoint inventory')
    candidate, conversion = half_backbone_copy(original)
    fused_candidate = None
    fused_paths = []
    if args.include_fused_embedding:
        vocabulary = candidate.embeddings.word_embeddings.num_embeddings
        position_count = candidate.embeddings.position_embeddings.num_embeddings
        for batch in batches:
            word_ids = batch['input_ids']
            if (word_ids.min().item() < 0 or word_ids.max().item() >= vocabulary
                    or word_ids.shape[1] > position_count):
                raise ValueError('token or generated position IDs are outside embedding bounds')
        fused_candidate = deepcopy(candidate)
        fused_paths = fuse_half_embeddings(fused_candidate, trusted_indices=True)
        if set(fused_paths) != {'embeddings.word_embeddings', 'embeddings.position_embeddings'}:
            raise ValueError('unexpected fused-embedding coverage')
    fp32 = load_fp32_reference(source)
    fp16 = load_fp32_reference(source).half()
    models = {'fp32': fp32.cuda().eval(), 'fp16': fp16.cuda().eval(),
              'openquant': original.cuda().eval(), 'half_backbone': candidate.cuda().eval()}
    if fused_candidate is not None:
        models['half_fused_embedding'] = fused_candidate.cuda().eval()
    storage = {name: tensor_bytes(model) for name, model in models.items()}
    outputs = {}
    for name, model in models.items():
        check_no_known_game()
        outputs[name] = encode_batches(model, batches)
    if fused_candidate is not None:
        torch.testing.assert_close(outputs['half_fused_embedding'], outputs['half_backbone'], rtol=1e-5, atol=1e-6)
    labels = [float(row['score']) for row in rows]
    quality_names = ['fp16', 'openquant', 'half_backbone'] + (['half_fused_embedding'] if fused_candidate is not None else [])
    quality = {name: {key.replace('_vs_fp16', '_vs_fp32'): value for key, value in
                      paired_metrics(labels, outputs['fp32'], outputs[name], seed=args.seed, draws=args.draws).items()}
               for name in quality_names}
    quality_delta = component_correlation_deltas(labels, pair_scores(outputs['openquant']),
        pair_scores(outputs['half_backbone']), sentence_components(rows), seed=args.seed, draws=args.draws)
    results = []
    shapes = [(1, 16), (4, 32), (8, 64)]
    texts = [row['sentence1'] for row in rows]
    for number, (batch, sequence) in enumerate(shapes):
        check_no_known_game()
        tokens = tokenize_shape(tokenizer, texts, batch, sequence, 'cuda')
        if fused_candidate is not None:
            word_ids = tokens['input_ids']
            if word_ids.min().item() < 0 or word_ids.max().item() >= vocabulary or sequence > position_count:
                raise ValueError('timed token or position IDs are outside embedding bounds')
        selected = {name: model for name, model in models.items() if name != 'fp32'}
        operations = {name: (lambda model=model: encode_sentences(model, tokens))
                      for name, model in selected.items()}
        eager = eager_measure(operations, args.repeats, args.seed + number)
        captures = {name: capture_graph(model, tokens, args.min_free_mb * 1024 * 1024)
                    for name, model in selected.items()}
        graphs = graph_measure_interleaved(captures, args.repeats, args.seed + number)
        comparison_names = ['half_backbone', 'fp16'] + (['half_fused_embedding'] if fused_candidate is not None else [])
        graph_delta = {name: paired_delta_stats(graphs['openquant']['samples_ms'], graphs[name]['samples_ms'], args.seed + number)
                       for name in comparison_names
                       if graphs['openquant'].get('status') == 'captured' and graphs[name].get('status') == 'captured'}
        results.append({'shape': [batch, sequence],
            'eager': {name: {'median_ms': statistics.median(values),
                              'median_bootstrap_95pct_ms': median_interval(values, args.seed + number),
                              'samples_ms': values} for name, values in eager.items()},
            'eager_delta_vs_openquant': {name: paired_delta_stats(eager['openquant'], eager[name], args.seed + number)
                                         for name in comparison_names},
            'cuda_graph': graphs, 'graph_delta_vs_openquant': graph_delta})
        del captures
        print('completed shape', batch, sequence, flush=True)
    check_no_known_game()
    protocol = {name: getattr(args, name) for name in ('pairs', 'seed', 'batch', 'max_length', 'draws', 'repeats', 'include_fused_embedding')}
    report = {'status': 'experimental_half_backbone_cuda', 'model': MODEL_ID,
              'source_sha256': source_sha, 'archive_sha256': sha256_file(archive),
              'inventory': inventory, 'conversion': conversion, 'fused_embedding_paths': fused_paths,
              'gpu': torch.cuda.get_device_name(),
              'torch': torch.__version__, 'dataset_revision': STSB_REVISION, 'dataset_fingerprint': dataset._fingerprint,
              'sample_indices': ids, 'pairs': args.pairs, 'batch': args.batch, 'max_length': args.max_length,
              'seed': args.seed, 'preflight_utilization_percent': utilization, 'model_tensor_bytes': storage,
              'quality_vs_fp32': quality, 'half_minus_openquant_task_delta': quality_delta,
              'shapes': results, 'exploratory_screen': half_screen(results, quality_delta, protocol),
              'limitations': 'Exploratory prior-used validation split and single GPU session; '
              'tensor bytes are not peak VRAM. Timing excludes tokenization and transfers; '
              'GPU event samples may be correlated. The game/utilization guard cannot detect all workloads. '
              'No external quantizer or independent task is included.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'quality_delta': quality_delta, 'screen': report['exploratory_screen']}, indent=2))
    print('Report:', output)


if __name__ == '__main__':
    main()
