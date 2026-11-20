import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
from research_clipping_minilm import split_without_exact_sentence_overlap, paired_spearman_delta_interval


def test_removes_case_and_whitespace_sentence_overlap():
    cal = [{'sentence1': 'Hello world', 'sentence2': 'Cat'}]
    val = [{'sentence1': ' HELLO  WORLD ', 'sentence2': 'other'},
           {'sentence1': 'a', 'sentence2': 'b'}, {'sentence1': 'c', 'sentence2': 'd'}]
    ids, rows = split_without_exact_sentence_overlap(cal, val, 2, 1)
    assert ids == [1, 2]
    assert len(rows) == 2


def test_paired_spearman_same_predictions_have_zero_interval():
    assert paired_spearman_delta_interval(list(range(20)), list(range(20)), list(range(20)), 42) == pytest.approx([0, 0])


def test_small_sample_constant_resamples_are_skipped():
    assert paired_spearman_delta_interval([0, 1, 2], [0, 1, 2], [0, 1, 2], 42) == pytest.approx([0, 0])


def test_all_constant_correlations_are_rejected():
    with pytest.raises(ValueError, match='undefined'):
        paired_spearman_delta_interval([1, 1, 1], [1, 2, 3], [1, 2, 3], 42)
