"""Freeze a biomedical evaluation sample without inspecting its task scores.

Exact text filtering guards against observed dataset overlap; it cannot establish
independence from semantically related examples or the model's training data.
"""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from research_bnb_baseline import SICKR_REVISION, STSB_REVISION, _normal_sentence

BIOSSES_NAME = 'mteb/biosses-sts'
BIOSSES_REVISION = 'f4f1265a7a4b0c99e6da09859b887bdb1f36d8ed'
EXCLUSION_SPLITS = (
    ('sentence-transformers/stsb', STSB_REVISION, 'train'),
    ('sentence-transformers/stsb', STSB_REVISION, 'validation'),
    ('sentence-transformers/stsb', STSB_REVISION, 'test'),
    ('mteb/sickr-sts', SICKR_REVISION, 'test'),
)


def select_unseen_indices(evaluation, exclusion_datasets):
    """Retain only pairs with neither normalized sentence in prior datasets."""
    seen = set()
    for dataset in exclusion_datasets:
        for row in dataset:
            for key in ('sentence1', 'sentence2'):
                value = row[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError('invalid exclusion sentence')
                seen.add(_normal_sentence(value))
    result = []
    for index, row in enumerate(evaluation):
        texts = [row[key] for key in ('sentence1', 'sentence2')]
        if any(not isinstance(value, str) or not value.strip() for value in texts):
            raise ValueError('invalid evaluation sentence')
        if all(_normal_sentence(value) not in seen for value in texts):
            result.append(index)
    return result


def load_heldout():
    """Load pinned datasets and freeze row indices before score examination."""
    evaluation = load_dataset(BIOSSES_NAME, revision=BIOSSES_REVISION, split='test')
    if len(evaluation) != 100:
        raise ValueError('pinned BIOSSES test split must have exactly 100 rows')
    exclusion = []
    provenance = []
    for name, revision, split in EXCLUSION_SPLITS:
        data = load_dataset(name, revision=revision, split=split)
        exclusion.append(data)
        provenance.append({'dataset': name, 'revision': revision, 'split': split,
                           'fingerprint': data._fingerprint, 'rows': len(data)})
    indices = select_unseen_indices(evaluation, exclusion)
    if len(indices) < 50:
        raise ValueError('fewer than 50 pairs remain after overlap filtering')
    encoded = json.dumps(indices, separators=(',', ':')).encode('ascii')
    return evaluation, indices, {
        'dataset': BIOSSES_NAME, 'revision': BIOSSES_REVISION, 'split': 'test',
        'fingerprint': evaluation._fingerprint, 'total_pairs': len(evaluation),
        'eligible_pairs': len(indices), 'excluded_pairs': len(evaluation) - len(indices),
        'sample_indices': indices, 'sample_indices_sha256': hashlib.sha256(encoded).hexdigest(),
        'exclusion_datasets': provenance,
        'limitations': 'Exact normalized string overlap only; paraphrases and pretraining exposure remain possible.',
    }


def validate_frozen_audit(path, actual):
    """Require the protocol's previously written sample audit to match."""
    raw = Path(path).read_bytes()
    expected = json.loads(raw.decode('utf-8'))
    if expected != actual:
        raise ValueError('held-out sample differs from the frozen audit')
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='new audit JSON path')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error('output exists; choose a new path')
    _, _, audit = load_heldout()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
