import numpy as np
import pytest

# The research module depends on the full model-evaluation stack; skip cleanly
# on minimal package installs before importing it.
pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("safetensors")

import torch

from research_task_eval import (
    build_variants,
    exclude_exact_calibration_overlap,
    paired_pearson_delta_interval,
    task_metrics,
)


def test_sick_metrics_recover_perfect_ordered_scores():
    scores = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    embedding_pairs = []
    for score in scores:
        embedding_pairs.extend(([1.0, 0.0], [score.item(), (1.0 - score.item() ** 2) ** 0.5]))
    rows = [{"score": float(value)} for value in scores]
    result = task_metrics(rows, torch.tensor(embedding_pairs))
    assert result["pearson"] == pytest.approx(1.0)
    assert result["spearman"] == pytest.approx(1.0)
    assert np.allclose(result["cosine_scores"], scores.numpy())


def test_sick_metrics_reject_constant_scores():
    rows = [{"score": float(i)} for i in range(3)]
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0]] * 3)
    with pytest.raises(ValueError, match="constant"):
        task_metrics(rows, embeddings)


def test_exact_overlap_filter_normalizes_case_and_whitespace():
    calibration = [{"sentence1": "The quick fox", "sentence2": "jumps"}]
    evaluation = [
        {"sentence1": " THE   QUICK FOX ", "sentence2": "another", "score": 1.0},
        {"sentence1": "fresh one", "sentence2": "fresh two", "score": 2.0},
    ]
    kept, removed = exclude_exact_calibration_overlap(calibration, evaluation)
    assert removed == 1
    assert kept == [evaluation[1]]


def test_variants_have_equal_packed_bytes():
    model = torch.nn.Sequential(torch.nn.Linear(4, 2, bias=False))
    names = ["0"]
    variants, bytes_by_method = build_variants(
        model, names, {"0": np.ones(4, dtype=np.float32)}, group_size=4
    )
    assert set(variants) == {"baseline", "activation_weighted_clipping"}
    assert bytes_by_method["baseline"] == bytes_by_method["activation_weighted_clipping"]


def test_chunked_pearson_bootstrap_is_reproducible_and_matches_identical_models():
    labels = np.linspace(0.1, 4.9, 101)
    scores = np.sin(labels)
    interval = paired_pearson_delta_interval(
        labels, scores, scores, seed=19, draws=37, chunk_draws=7
    )
    assert interval == pytest.approx([0.0, 0.0], abs=1e-14)
    assert interval == paired_pearson_delta_interval(
        labels, scores, scores, seed=19, draws=37, chunk_draws=7
    )


def test_chunked_pearson_bootstrap_rejects_constant_values():
    values = np.ones(8)
    with pytest.raises(ValueError, match="constant"):
        paired_pearson_delta_interval(np.arange(8), values, np.arange(8))
