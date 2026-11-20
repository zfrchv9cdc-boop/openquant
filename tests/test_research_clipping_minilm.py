import pytest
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
