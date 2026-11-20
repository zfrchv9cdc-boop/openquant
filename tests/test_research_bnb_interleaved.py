import pytest
for dependency in ('torch', 'triton', 'transformers', 'datasets', 'scipy', 'safetensors'):
    pytest.importorskip(dependency)
from research_bnb_interleaved import sample_texts, parse_gpu_utilization, parse_running_game_names


def test_sample_reproducible():
    dataset = [{'sentence1': str(i)} for i in range(20)]
    assert sample_texts(dataset, 5, 42) == sample_texts(dataset, 5, 42)
    ids, texts = sample_texts(dataset, 5, 42)
    assert texts == [str(i) for i in ids]


@pytest.mark.parametrize('count', [0, -1, True, 100])
def test_invalid_sample_count(count):
    with pytest.raises(ValueError):
        sample_texts([{'sentence1': 'a'}], count, 1)


def test_gpu_utilization_parser_fails_closed():
    assert parse_gpu_utilization(' 12 %\n') == 12
    for bad in ('N/A', '', '101', '1\n2'):
        with pytest.raises(ValueError):
            parse_gpu_utilization(bad)


def test_detects_known_games_case_insensitively():
    text = '"System Idle Process","0","Services","0","8 K"\n"FC27.EXE","123","Console","1","42 K"\n'
    assert parse_running_game_names(text) == ['FC27.EXE']
    assert parse_running_game_names('INFO: no tasks match') == []
    assert parse_running_game_names('"ROB RUN.exe","1","Console","1","10 K"') == ['ROB RUN.exe']
