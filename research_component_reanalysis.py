"""Reanalyse saved full-model scores with exact-sentence cluster resampling.

No GPU/model execution. Input must be a complete full-encoder report with scores.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from research_bnb_baseline import component_correlation_deltas, sentence_components


def report_indices(report, dataset):
    """Resolve exact source rows and fail closed on fingerprint or size mismatch."""
    if report.get('dataset_fingerprint') != dataset._fingerprint:
        raise ValueError('dataset fingerprint differs from benchmark')
    count = report.get('pair_count')
    indices = report.get('sample_indices')
    if indices is None:
        if count != len(dataset):
            raise ValueError('sampled report lacks row indices')
        indices = list(range(len(dataset)))
    if (not isinstance(indices, list) or len(indices) != count
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= len(dataset) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('invalid report row indices')
    return indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=143)
    p.add_argument('--draws', type=int, default=1000)
    a = p.parse_args()
    if a.draws < 1:
        p.error('draws must be positive')
    out = Path(a.output)
    if out.exists():
        p.error('output exists; choose a new file')
    path = Path(a.report)
    report = json.loads(path.read_text(encoding='utf-8'))
    dataset = load_dataset(report['dataset'], revision=report['dataset_revision'], split=report['split'])
    ids = report_indices(report, dataset)
    rows = [dataset[i] for i in ids]
    labels = np.asarray([r['score'] for r in rows], dtype=np.float64)
    baseline = report['results']['openquant_full_packed_group32']['quality_vs_fp32']['cosine_scores']
    candidate = report['results']['bitsandbytes_full_linear_nf4_fp16']['quality_vs_fp32']['cosine_scores']
    components = sentence_components(rows)
    result = component_correlation_deltas(labels, baseline, candidate, components, seed=a.seed, draws=a.draws)
    result['status'] = 'descriptive_post_hoc_component_bootstrap'
    result['source_report_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    result['dataset_fingerprint'] = dataset._fingerprint
    result['largest_component_pairs'] = max(map(len, components))
    result['caveat'] = ('Exact-sentence connected components address one source of reuse, not paraphrases, '
                        'dataset selection, model pretraining exposure, model generalization, or latency. '
                        'This is a post-hoc analysis of a previously explored split.')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, indent=2))
    print('report', out)


if __name__ == '__main__':
    main()
