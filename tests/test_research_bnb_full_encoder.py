import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)

import torch
from types import SimpleNamespace
import research_bnb_full_encoder as benchmark
from research_bnb_full_encoder import validate_openquant_manifest


def make_manifest():
    entries = [{'name': f'encoder.layer.{i}.dense.weight', 'mode': 'int4_groupwise', 'group_size': 32}
               for i in range(36)]
    entries += [{'name': 'pooler.dense.weight', 'mode': 'int4_groupwise', 'group_size': 32},
                {'name': 'embeddings.position_embeddings.weight', 'mode': 'int4_groupwise', 'group_size': 32},
                {'name': 'embeddings.word_embeddings.weight', 'mode': 'int4_groupwise', 'group_size': 32}]
    return {'format': 'openquant-int4-checkpoint-v1', 'source_sha256': 'abc', 'quantized_count': 39, 'entries': entries}


def test_actual_mini_lm_names_and_counts():
    result = validate_openquant_manifest(make_manifest(), 'abc')
    assert result['packed_linear_count'] == 37
    assert result['packed_embedding_count'] == 2


def test_rejects_wrong_checkpoint_source():
    with pytest.raises(ValueError, match='different source'):
        validate_openquant_manifest(make_manifest(), 'other')


def test_rejects_wrong_group_size():
    manifest = make_manifest()
    manifest['entries'][0]['group_size'] = 64
    with pytest.raises(ValueError, match='group-32'):
        validate_openquant_manifest(manifest, 'abc')


def test_model_report_labels_reference_precision_and_serializes(monkeypatch):
    embeddings = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.],
                               [1., 0.], [0.7071, 0.7071]])
    monkeypatch.setattr(benchmark, 'encode_batches', lambda model, batches: embeddings)
    monkeypatch.setattr(benchmark, 'time_eager_full_dataset', lambda *args, **kwargs: {'median_ms': 1.})
    rows = [{'score': 1.}, {'score': 0.}, {'score': .5}]
    _, result = benchmark.evaluate_model('x', torch.nn.Linear(2, 2), [{}], rows, embeddings,
                                         seed=42, draws=20, timing_repeats=3)
    assert result['quality_vs_fp32']['pearson_delta_vs_fp32'] == pytest.approx(0.)
    assert 'pearson_delta_vs_fp16' not in result['quality_vs_fp32']
    assert result['state_dict_serialization']['serialized_bytes_including_header'] > 0


def test_biosses_requires_frozen_settings():
    values = dict(pairs=0, max_length=128, batch=16, seed=149,
                  bootstrap_draws=2000, timing_repeats=5, biosses_audit='audit.json')
    benchmark.validate_biosses_protocol(SimpleNamespace(**values))
    for key in values:
        altered = dict(values)
        altered[key] = None
        with pytest.raises(ValueError):
            benchmark.validate_biosses_protocol(SimpleNamespace(**altered))
