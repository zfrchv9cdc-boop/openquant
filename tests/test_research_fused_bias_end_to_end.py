from copy import deepcopy
from contextlib import nullcontext

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("numpy")
pytest.importorskip("safetensors")

import torch
from torch import nn

from openquant.inference_v07 import PackedInt4Embedding, PackedInt4Linear
from openquant.groupwise import quantize_int4_groupwise
from research_fused_bias_end_to_end import (
    ResearchFusedInt4Linear,
    fuse_packed_linears,
    linear_paths,
    labeled_similarity_metrics,
    pair_similarities,
    packed_int4_paths,
    paired_delta_stats,
    parse_shape,
    replace_linears,
    verify_archive_source,
    evaluate_gates,
    capture_graph,
)


def test_shape_parser_bounds_and_format():
    assert parse_shape("4x32") == (4, 32)
    with pytest.raises(ValueError):
        parse_shape("4,32")
    with pytest.raises(ValueError):
        parse_shape("0x32")
    with pytest.raises(ValueError):
        parse_shape("4x2")


def test_existing_and_fused_models_replace_the_same_linear_paths():
    class ToyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(32, 32)
            self.projection = nn.Linear(32, 64)
            self.output = nn.Linear(64, 8, bias=False)

    reference = ToyEncoder()
    embedding_q = quantize_int4_groupwise(reference.embedding.weight.detach().numpy(), 16)
    reference.embedding = PackedInt4Embedding(
        reference.embedding, embedding_q.data, embedding_q.scales,
        embedding_q.shape, embedding_q.group_size,
    )
    original_paths = linear_paths(reference)
    assert original_paths == ("projection", "output")

    existing_model = deepcopy(reference)
    existing = replace_linears(existing_model, group_size=32)
    fused_model = deepcopy(existing_model)
    fused = fuse_packed_linears(fused_model)

    assert existing == fused
    assert existing["linear_count"] == len(original_paths)
    assert original_paths == ("projection", "output")
    assert isinstance(existing_model.projection, PackedInt4Linear)
    assert isinstance(fused_model.projection, ResearchFusedInt4Linear)
    assert packed_int4_paths(existing_model) == original_paths
    assert packed_int4_paths(fused_model) == ()
    assert isinstance(existing_model.embedding, PackedInt4Embedding)
    assert isinstance(fused_model.embedding, PackedInt4Embedding)
    torch.testing.assert_close(existing_model.embedding.packed, fused_model.embedding.packed)
    torch.testing.assert_close(existing_model.embedding.scales, fused_model.embedding.scales)


def test_labeled_pair_metrics_and_pair_score_validation():
    embeddings = torch.tensor([
        [1.0, 0.0], [1.0, 0.0],
        [0.0, 1.0], [0.0, 1.0],
        [1.0, 0.0], [0.0, 1.0],
    ])
    scores = pair_similarities(embeddings)
    torch.testing.assert_close(scores, torch.tensor([1.0, 1.0, 0.0]))
    metrics = labeled_similarity_metrics([0.0, 1.0, 2.0], [0.1, 0.9, 1.8])
    assert metrics["pearson"] > .99
    assert metrics["spearman"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pair_similarities(torch.ones((5, 3)))


def test_paired_timing_delta_uses_same_iteration_samples():
    result = paired_delta_stats([1.0, 3.0, 5.0], [1.5, 3.5, 5.5], seed=3)
    assert result["paired_delta_samples_ms"] == pytest.approx([.5, .5, .5])
    assert result["candidate_minus_reference_median_ms"] == pytest.approx(.5)
    with pytest.raises(ValueError):
        paired_delta_stats([1.0], [2.0], seed=3)


def test_source_hash_guard(tmp_path):
    import hashlib
    import json
    source = tmp_path / 'source.safetensors'
    archive = tmp_path / 'archive.safetensors'
    source.write_bytes(b'expected')
    archive.write_bytes(b'packed')
    archive.with_suffix('.json').write_text(json.dumps({'source_sha256': hashlib.sha256(b'expected').hexdigest()}))
    assert verify_archive_source(source, archive)['archive_sha256'] == hashlib.sha256(b'packed').hexdigest()
    source.write_bytes(b'different')
    with pytest.raises(ValueError, match='source_sha256'):
        verify_archive_source(source, archive)


def test_gates_report_missing_or_invalid_timings():
    shapes = [{'shape': {'batch': 1, 'sequence': 16}, 'labeled_stsb_quality': None,
               'cuda_graph': {'fused_bias_int4': {'status': 'captured', 'median_ms': 1.},
                              'fp16_reference': {'status': 'captured', 'median_ms': 0.}}}]
    result = evaluate_gates(shapes, {'fp16_reference': 100, 'fused_bias_int4': 60}, 0)[0]
    assert result['storage_gate']['status'] == 'pass'
    assert result['quality_spearman_gate']['status'] == 'inconclusive'
    assert result['graph_latency_gate']['status'] == 'inconclusive'


def test_graph_capture_can_validate_an_explicit_fallback_reference(monkeypatch):
    class FakeGraph:
        def replay(self):
            return None

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 30, 1 << 30))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: nullcontext())
    monkeypatch.setattr(
        "research_fused_bias_end_to_end.encode_sentences",
        lambda model, tokens: torch.tensor([[1.0, 2.0]]),
    )
    reference = torch.tensor([[1.0, 2.0]])

    result = capture_graph(
        object(), {"input_ids": torch.tensor([[1]])}, 0,
        reference_output=reference,
    )

    assert result["status"] == "captured"
    assert result["replay_validation"]["reference_kind"] == "caller_supplied"
    assert result["replay_validation"]["max_abs_error"] == 0.0
