"""Real MiniLM benchmark for packed BERT embedding-plus-LayerNorm fusion.

This research-only benchmark compares the current INT4 model, the existing
single-table fused lookup, the new full embedding fusion, and FP16. It evaluates
the pinned STS-B validation split, CUDA Graph replay, and text-to-CPU-output
request time. It never modifies the production loader.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from openquant.inference_v07 import (
    MODEL_ID, encode_sentences, load_fp32_reference, load_packed_model,
)
from openquant.research_fused_bert_embeddings import ResearchFusedBertEmbeddings
from research_bnb_baseline import (
    SICKR_REVISION, STSB_REVISION, component_correlation_deltas,
    pair_scores, sentence_components,
)
from research_bnb_full_encoder import sha256_file, validate_openquant_manifest
from research_bnb_interleaved import check_idle_gpu, check_no_known_game
from research_fused_bias_end_to_end import (
    capture_graph, eager_measure, graph_measure_interleaved, median_interval,
    paired_delta_stats, parse_shape, tokenize_shape,
)
from research_fused_embedding_benchmark import (
    ResearchFusedEmbedding, interleaved_text_request_measure, replace_embeddings,
)
from research_packed_plan import tensor_bytes
from research_heldout_sts13 import load_heldout as load_sts13_heldout
from research_heldout_sts13 import validate_frozen_audit as validate_sts13_audit


def move_models_to_cuda_with_memory(models):
    """Move CPU models one at a time and record incremental tensor allocation."""
    moved = {}
    allocated_bytes = {}
    for name, model in models.items():
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        moved_model = model.cuda().eval()
        torch.cuda.synchronize()
        allocated_bytes[name] = int(torch.cuda.memory_allocated() - before)
        moved[name] = moved_model
    return moved, allocated_bytes


def embedding_stage_operation(model, tokens):
    """Return one BERT embedding-stage call for the supplied fixed token batch."""
    kwargs = {key: value for key, value in tokens.items()
              if key in ('input_ids', 'token_type_ids')}
    return lambda: model.embeddings(**kwargs)


def capture_embedding_stage_graph(operation, reference, min_free_bytes):
    """Capture an embedding-only CUDA Graph and validate replay against eager."""
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < min_free_bytes:
        return {'status': 'skipped_low_free_memory', 'free_bytes': int(free_bytes),
                'required_free_bytes': int(min_free_bytes), 'total_bytes': int(total_bytes)}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        for _ in range(3):
            operation()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        output = operation()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-4)
    error = (output.float() - reference.float()).abs()
def replace_full_embeddings(model):
    base = model.embeddings
    replacement = ResearchFusedBertEmbeddings(base, trusted_indices=True).eval()
    model.embeddings = replacement
    return replacement


def validate_changed_token_graph(model, tokens, vocabulary_size):
    """Capture the real encoder, mutate a valid token ID, and verify replay."""
    static = {key: value.clone() for key, value in tokens.items()}
    with torch.inference_mode():
        for _ in range(3):
            encode_sentences(model, static)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = encode_sentences(model, static)
        original = static['input_ids'].clone()
        column = 1 if static['input_ids'].shape[1] > 1 else 0
        static['input_ids'][:, column].copy_(
            (original[:, column] + 1).remainder(vocabulary_size))
        graph.replay()
        torch.cuda.synchronize()
        expected = encode_sentences(model, static)
        torch.testing.assert_close(captured, expected, rtol=1e-5, atol=1e-5)
    return {
        'status': 'passed',
        'mutated_column': column,
        'all_mutated_ids_in_range': bool(
            (static['input_ids'][:, column] >= 0).all().item()
            and (static['input_ids'][:, column] < vocabulary_size).all().item()),
        'max_abs_error_after_changed_token_replay': float(
            (captured - expected).abs().max().item()),
    }


def encode_dataset(model, tokenizer, rows, sequence, batch_size):
    texts = [sentence for row in rows
             for sentence in (row['sentence1'], row['sentence2'])]
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start:start + batch_size], padding='max_length',
                truncation=True, max_length=sequence, return_tensors='pt')
            tokens = {key: value.to('cuda').contiguous()
                      for key, value in encoded.items()}
            chunks.append(encode_sentences(model, tokens).detach().cpu())
    return torch.cat(chunks, dim=0)


def quality_report(reference_embeddings, candidate_embeddings, fp16_embeddings,
                   fp32_embeddings, rows, seed, draws):
    labels = np.asarray([float(row['score']) for row in rows], dtype=np.float64)
    reference_scores = pair_scores(reference_embeddings)
    candidate_scores = pair_scores(candidate_embeddings)
    fp16_scores = pair_scores(fp16_embeddings)
    fp32_scores = pair_scores(fp32_embeddings)
    delta = component_correlation_deltas(
        labels, reference_scores, candidate_scores, sentence_components(rows),
        seed=seed, draws=draws)
    absolute = np.abs(candidate_scores - reference_scores)
    return {
        'pair_count': len(rows),
        'sentence_embedding_rows': int(reference_embeddings.shape[0]),
        'baseline_task_spearman': float(spearmanr(labels, reference_scores).statistic),
        'candidate_task_spearman': float(spearmanr(labels, candidate_scores).statistic),
        'baseline_task_pearson': float(pearsonr(labels, reference_scores).statistic),
        'candidate_task_pearson': float(pearsonr(labels, candidate_scores).statistic),
        'fp16_stsb_spearman': float(spearmanr(labels, fp16_scores).statistic),
        'fp32_stsb_spearman': float(spearmanr(labels, fp32_scores).statistic),
        'baseline_pair_cosine_score_mae_vs_fp32': float(np.abs(reference_scores - fp32_scores).mean()),
        'candidate_pair_cosine_score_mae_vs_fp32': float(np.abs(candidate_scores - fp32_scores).mean()),
        'pair_cosine_score_mae_candidate_vs_baseline': float(absolute.mean()),
        'pair_cosine_score_abs_error_p95': float(np.quantile(absolute, .95)),
        'component_bootstrap_candidate_minus_baseline': delta,
    }


def screen(results, quality, quality_margin):
    required = {(1, 16), (4, 32), (8, 64)}
    if len(results) != len(required) or {tuple(row['shape']) for row in results} != required:
        return {'status': 'inconclusive', 'reason': 'screen requires 1x16, 4x32 and 8x64'}
    quality_ci = quality['component_bootstrap_candidate_minus_baseline'][
        'spearman_delta_component_bootstrap_95pct']
    quality_ok = quality_ci[0] >= -quality_margin
    numerical_ok = all(
        row['stage_output_max_abs_error_vs_openquant'] <= 1e-4
        and row['sentence_output_max_abs_error_vs_openquant'] <= 1e-4
        and row['sentence_output_cosine_similarity_min'] >= .999999
        for row in results)
    graph_ratios = {}
    graph_gain = False
    request_ratios = {}
    request_gain = False
    for row in results:
        key = 'x'.join(str(value) for value in row['shape'])
        baseline = row['cuda_graph'].get('openquant', {})
        candidate = row['cuda_graph'].get('fused_full_embeddings', {})
        delta = row['graph_delta_vs_openquant'].get('fused_full_embeddings', {})
        if baseline.get('status') != 'captured' or candidate.get('status') != 'captured':
            return {'status': 'inconclusive', 'reason': f'graph capture failed at {key}'}
        graph_ratios[key] = candidate['median_ms'] / baseline['median_ms']
        interval = delta['paired_median_bootstrap_95pct_ms']
        graph_gain |= graph_ratios[key] <= .90 and interval[1] < 0

        request = row['text_to_ready_embedding_wall']
        base_wall = request['results']['openquant']['median_ms']
        candidate_wall = request['results']['fused_full_embeddings']['median_ms']
        request_ratios[key] = candidate_wall / base_wall
        request_interval = request['paired_delta_vs_openquant'][
            'fused_full_embeddings']['paired_median_bootstrap_95pct_ms']
        request_gain |= request_ratios[key] <= .90 and request_interval[1] < 0

    graph_no_regressions = max(graph_ratios.values()) <= 1.05
    request_no_regressions = max(request_ratios.values()) <= 1.05
    passed = numerical_ok and quality_ok and graph_no_regressions and request_no_regressions and (graph_gain or request_gain)
    return {
        'status': 'pass' if passed else 'fail',
        'quality_noninferiority_margin_spearman': quality_margin,
        'quality_noninferiority_passed': quality_ok,
        'numerical_tolerance_passed': numerical_ok,
        'numerical_limits': {'stage_max_abs': 1e-4, 'sentence_max_abs': 1e-4,
                             'minimum_sentence_cosine': .999999},
        'graph_ratios_candidate_over_openquant': graph_ratios,
        'graph_no_shape_over_5pct_slower': graph_no_regressions,
        'graph_at_least_10pct_faster_with_negative_ci': graph_gain,
        'text_request_ratios_candidate_over_openquant': request_ratios,
        'text_requests_no_shape_over_5pct_slower': request_no_regressions,
        'text_request_at_least_10pct_faster_with_negative_ci': request_gain,
        'meaning': 'research screen only; not a deployment or novelty claim',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source', default='models/minilm/model.safetensors')
    parser.add_argument('--archive', default='models/minilm/minilm_int4_g32.safetensors')
    parser.add_argument('--dataset', choices=('stsb-validation', 'sickr-test', 'sts13-unseen'),
                        default='stsb-validation')
    parser.add_argument('--sts13-audit', default='reports/research_sts13_overlap_audit_20261208.json')
    parser.add_argument('--shapes', nargs='+', default=['1x16', '4x32', '8x64'])
    parser.add_argument('--repeats', type=int, default=40)
    parser.add_argument('--text-repeats', type=int, default=25)
    parser.add_argument('--quality-batch', type=int, default=32)
    parser.add_argument('--quality-draws', type=int, default=1000)
    parser.add_argument('--quality-margin', type=float, default=.002)
    parser.add_argument('--seed', type=int, default=782)
    parser.add_argument('--min-free-mb', type=int, default=2048)
    parser.add_argument('--max-gpu-utilization', type=int, default=20)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        parser.error('output exists; choose a new path')
    if (args.repeats < 3 or args.text_repeats < 3 or args.quality_batch < 1
            or args.quality_draws < 100 or args.quality_margin < 0
            or args.min_free_mb < 0 or not 0 <= args.max_gpu_utilization <= 100):
        parser.error('invalid repeat count, quality setting, margin, memory gate, or utilization limit')
    shapes = [parse_shape(value) for value in args.shapes]
    if len(set(shapes)) != len(shapes):
        parser.error('duplicate shape')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    utilization = check_idle_gpu(args.max_gpu_utilization)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_mb * 1024 * 1024:
        parser.error('insufficient free GPU memory')

    source, archive = Path(args.source), Path(args.archive)
    source_sha = sha256_file(source)
    manifest = json.loads(archive.with_suffix('.json').read_text(encoding='utf-8-sig'))
    inventory = validate_openquant_manifest(manifest, source_sha)
    dataset_audit = None
    dataset_audit_sha256 = None
    if args.dataset == 'stsb-validation':
        dataset_id, dataset_revision, dataset_split = (
            'sentence-transformers/stsb', STSB_REVISION, 'validation')
        dataset = load_dataset(dataset_id, revision=dataset_revision, split=dataset_split)
    elif args.dataset == 'sickr-test':
        dataset_id, dataset_revision, dataset_split = (
            'mteb/sickr-sts', SICKR_REVISION, 'test')
        dataset = load_dataset(dataset_id, revision=dataset_revision, split=dataset_split)
    else:
        dataset_full, selected_indices, dataset_audit = load_sts13_heldout()
        dataset_audit_sha256 = validate_sts13_audit(args.sts13_audit, dataset_audit)
        dataset_id, dataset_revision, dataset_split = (
            dataset_audit['dataset'], dataset_audit['revision'],
            dataset_audit['split'] + ' (exact-overlap filtered)')
        dataset = dataset_full.select(selected_indices)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    timing_indices = sorted(random.Random(args.seed).sample(
        range(len(dataset)), max(batch for batch, _ in shapes)))
    timing_texts = [dataset[index]['sentence1'] for index in timing_indices]

    original, counts = load_packed_model(archive)
    if counts != {'linear': 37, 'embedding': 2}:
        raise ValueError('unexpected packed MiniLM checkpoint inventory')
    lookup = deepcopy(original)
    replace_embeddings(lookup)
    fused_full = deepcopy(original)
    adapter = replace_full_embeddings(fused_full)
    fp32 = load_fp32_reference(source).eval()
    fp16 = deepcopy(fp32).half().eval()
    host_models = {
        'openquant': original,
        'fused_lookup': lookup,
        'fused_full_embeddings': fused_full,
        'fp16': fp16,
        'fp32': fp32,
    }
    models, model_cuda_allocation_delta_bytes = move_models_to_cuda_with_memory(host_models)
    storage = {name: tensor_bytes(model) for name, model in models.items()}
    torch.cuda.reset_peak_memory_stats()
    # Keep CUDA context startup out of the per-model first-forward measurements.
    torch.empty(1, device='cuda')
    torch.cuda.synchronize()

    results = []
    for shape_index, (batch, sequence) in enumerate(shapes):
        check_no_known_game()
        tokens = tokenize_shape(tokenizer, timing_texts, batch, sequence, 'cuda')
        # Validate all caller-controlled indices before trusted graph execution.
        vocabulary = models['fused_full_embeddings'].embeddings.base.word_embeddings.num_embeddings
        if int(tokens['input_ids'].min().item()) < 0 or int(tokens['input_ids'].max().item()) >= vocabulary:
            raise ValueError('tokenizer produced an invalid word ID')
        if 'token_type_ids' in tokens:
            if int(tokens['token_type_ids'].min().item()) < 0 or int(tokens['token_type_ids'].max().item()) >= 2:
                raise ValueError('tokenizer produced an invalid token type ID')
        if sequence > 512:
            raise ValueError('sequence exceeds MiniLM position table')

        # Measure first invocation before any model/embedding warmup at this shape.
        first_calls = {}
        operations = {
            name: (lambda model=model: encode_sentences(model, tokens))
            for name, model in models.items()
        }
        for name, operation in operations.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            operation()
            torch.cuda.synchronize()
            first_calls[name] = (time.perf_counter() - start) * 1000.0

        with torch.inference_mode():
            baseline_stage = models['openquant'].embeddings(**{
                key: value for key, value in tokens.items()
                if key in ('input_ids', 'token_type_ids')})
            candidate_stage = models['fused_full_embeddings'].embeddings(**{
                key: value for key, value in tokens.items()
                if key in ('input_ids', 'token_type_ids')})
            torch.cuda.synchronize()
            stage_error = (candidate_stage.float() - baseline_stage.float()).abs()
            sentence_outputs = {
                name: encode_sentences(model, tokens)
                for name, model in models.items()
            }
            if (not torch.isfinite(candidate_stage).all()
                    or not torch.isfinite(sentence_outputs['fused_full_embeddings']).all()):
                raise RuntimeError('fused BERT embedding path produced nonfinite output')
            torch.testing.assert_close(
                sentence_outputs['fused_full_embeddings'], sentence_outputs['openquant'],
                rtol=0, atol=1e-4)
        sentence_error = (sentence_outputs['fused_full_embeddings'].float()
                          - sentence_outputs['openquant'].float()).abs()
        cosine = torch.nn.functional.cosine_similarity(
            sentence_outputs['fused_full_embeddings'].float(),
            sentence_outputs['openquant'].float(), dim=1)

        stage_operations = {
            name: embedding_stage_operation(models[name], tokens)
            for name in ('openquant', 'fused_full_embeddings')
        }
        stage_eager_values = eager_measure(
            stage_operations, args.repeats, args.seed + 100 + shape_index)
        stage_eager = {
            name: {'median_ms': statistics.median(values),
                   'median_bootstrap_95pct_ms': median_interval(
                       values, args.seed + 200 + shape_index),
                   'samples_ms': values}
            for name, values in stage_eager_values.items()}
        stage_eager_delta = paired_delta_stats(
            stage_eager_values['openquant'],
            stage_eager_values['fused_full_embeddings'],
            args.seed + 300 + shape_index)
        stage_references = {
            'openquant': baseline_stage,
            'fused_full_embeddings': candidate_stage,
        }
        stage_captures = {
            name: capture_embedding_stage_graph(
                stage_operations[name], stage_references[name],
                args.min_free_mb * 1024 * 1024)
            for name in stage_operations}
        stage_graph = graph_measure_interleaved(
            stage_captures, args.repeats, args.seed + 400 + shape_index)
        stage_graph_delta = (
            paired_delta_stats(
                stage_graph['openquant']['samples_ms'],
                stage_graph['fused_full_embeddings']['samples_ms'],
                args.seed + 500 + shape_index)
            if stage_graph['openquant'].get('status') == 'captured'
            and stage_graph['fused_full_embeddings'].get('status') == 'captured'
            else None)
        del stage_captures
        torch.cuda.synchronize()

        eager_samples = eager_measure(operations, args.repeats, args.seed + shape_index)
        captures = {
            name: capture_graph(model, tokens, args.min_free_mb * 1024 * 1024)
            for name, model in models.items()
        }
        graph_samples = graph_measure_interleaved(
            captures, args.repeats, args.seed + shape_index)
        graph_delta = {
            name: paired_delta_stats(
                graph_samples['openquant']['samples_ms'], graph_samples[name]['samples_ms'],
                args.seed + shape_index)
            for name in ('fused_lookup', 'fused_full_embeddings', 'fp16', 'fp32')
            if graph_samples['openquant'].get('status') == 'captured'
            and graph_samples[name].get('status') == 'captured'
        }
        text_requests = interleaved_text_request_measure(
            models, tokenizer, timing_texts[:batch], sequence,
            args.text_repeats, args.seed + shape_index)
        text_delta = {
            name: paired_delta_stats(
                text_requests['openquant']['samples_ms'], text_requests[name]['samples_ms'],
                args.seed + shape_index)
            for name in ('fused_lookup', 'fused_full_embeddings', 'fp16', 'fp32')
        }
        changed_replay = validate_changed_token_graph(
            models['fused_full_embeddings'], tokens, vocabulary)
        results.append({
            'shape': [batch, sequence],
            'stage_output_max_abs_error_vs_openquant': float(stage_error.max().item()),
            'stage_output_rmse_vs_openquant': float(
                torch.sqrt(torch.mean((candidate_stage.float() - baseline_stage.float()) ** 2)).item()),
            'sentence_output_max_abs_error_vs_openquant': float(sentence_error.max().item()),
            'sentence_output_mean_abs_error_vs_openquant': float(sentence_error.mean().item()),
            'sentence_output_cosine_similarity_min': float(cosine.min().item()),
            'embedding_stage_eager_cuda_event': stage_eager,
            'embedding_stage_eager_delta_vs_openquant': stage_eager_delta,
            'embedding_stage_cuda_graph': stage_graph,
            'embedding_stage_graph_delta_vs_openquant': stage_graph_delta,
            'first_call_wall_ms_including_compile_if_needed': first_calls,
            'eager_cuda_event': {
                name: {'median_ms': statistics.median(values),
                       'median_bootstrap_95pct_ms': median_interval(values, args.seed),
                       'samples_ms': values}
                for name, values in eager_samples.items()},
            'cuda_graph': graph_samples,
            'graph_delta_vs_openquant': graph_delta,
            'text_to_ready_embedding_wall': {
                'request_sentence_count': batch,
                'results': text_requests,
                'paired_delta_vs_openquant': text_delta},
            'changed_token_graph_replay': changed_replay,
        })
        del captures
        print('completed', batch, 'x', sequence, flush=True)

    # Full selected task split quality check; fusion changes no weights.
    quality_embeddings = {
        name: encode_dataset(models[name], tokenizer, dataset, 128, args.quality_batch)
        for name in ('openquant', 'fused_full_embeddings', 'fp16', 'fp32')
    }
    quality = quality_report(
        quality_embeddings['openquant'], quality_embeddings['fused_full_embeddings'],
        quality_embeddings['fp16'], quality_embeddings['fp32'],
        dataset, args.seed, args.quality_draws)
    del quality_embeddings
    torch.cuda.synchronize()

    check_no_known_game()
    report = {
        'status': 'experimental_fused_packed_bert_embeddings_layernorm',
        'prior_art_boundary': 'Fused embedding plus LayerNorm and packed embedding decode have prior art; no novelty claim.',
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'source_sha256': source_sha, 'archive_sha256': sha256_file(archive),
        'dataset': dataset_id, 'dataset_split': dataset_split,
        'dataset_revision': dataset_revision, 'dataset_fingerprint': dataset._fingerprint,
        'dataset_overlap_audit': dataset_audit,
        'dataset_overlap_audit_sha256': dataset_audit_sha256,
        'timing_sample_indices': timing_indices, 'seed': args.seed,
        'preflight_gpu_utilization_samples': utilization,
        'free_bytes_before_run': free_bytes, 'total_bytes': total_bytes,
        'model_tensor_storage_bytes': storage,
        'model_cuda_allocation_delta_bytes': model_cuda_allocation_delta_bytes,
        'peak_allocated_vram_all_variants_bytes': torch.cuda.max_memory_allocated(),
        'adapter_last_dispatch': adapter.last_dispatch,
        'quality': quality, 'quality_noninferiority_margin': args.quality_margin,
        'results': results,
        'screen': screen(results, quality, args.quality_margin),
        'limitations': 'Research-only single-session benchmark. CUDA Graph timings are graph replay only; text request timings include tokenization, host/device transfers, full encoder, synchronization, and output-to-CPU. Component bootstrap resamples connected components of sentence reuse. No production API or novelty claim.',
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('Report:', out)
    print(json.dumps(report['screen'], indent=2))


if __name__ == '__main__':
    main()
