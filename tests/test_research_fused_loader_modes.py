import pytest
import torch

import research_fused_loader_modes as benchmark
from research_fused_loader_modes import validate_cpu_tokens


def test_cpu_token_validation_accepts_valid_ids_and_reports_shape():
    tokens = {
        "input_ids": torch.tensor([[0, 2, 7]], dtype=torch.long),
        "token_type_ids": torch.tensor([[0, 1, 0]], dtype=torch.long),
    }
    assert validate_cpu_tokens(tokens, 8, 2, 16) == {
        "input_id_min": 0,
        "input_id_max": 7,
        "token_type_ids_checked": True,
        "sequence_length": 3,
    }


@pytest.mark.parametrize("bad_ids", [
    torch.tensor([[-1, 0]], dtype=torch.long),
    torch.tensor([[0, 8]], dtype=torch.long),
    torch.tensor([[0, 1]], dtype=torch.float32),
    torch.empty((1, 0), dtype=torch.long),
])
def test_cpu_token_validation_rejects_bad_word_ids(bad_ids):
    with pytest.raises(ValueError):
        validate_cpu_tokens({"input_ids": bad_ids}, 8, 2, 16)


def test_cpu_token_validation_rejects_bad_type_ids_and_position_length():
    words = torch.tensor([[0, 1, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="type vocabulary"):
        validate_cpu_tokens({
            "input_ids": words,
            "token_type_ids": torch.tensor([[0, 2, 0]], dtype=torch.long),
        }, 8, 2, 16)
    with pytest.raises(ValueError, match="position table"):
        validate_cpu_tokens({"input_ids": words}, 8, 2, 2)


def test_quality_encoder_validates_and_reuses_cpu_batches(monkeypatch):
    rows = [
        {"sentence1": "first", "sentence2": "second"},
        {"sentence1": "third", "sentence2": "fourth"},
    ]

    def tokenizer(texts, **kwargs):
        ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)[:len(texts)]
        return {"input_ids": ids, "token_type_ids": torch.zeros_like(ids)}

    calls = []

    def encode(model, tokens):
        calls.append((model, tokens["input_ids"].clone()))
        return tokens["input_ids"].float() * model

    monkeypatch.setattr(benchmark, "encode_sentences", encode)
    result, validation = benchmark._encode_model_set(
        {"baseline": 1, "candidate": 2}, tokenizer, rows,
        sequence=2, batch_size=2, vocab_size=8,
        type_vocab_size=2, max_positions=4, device="cpu")

    assert validation == {
        "status": "passed",
        "validated_cpu_batches": 2,
        "minimum_input_id": 1,
        "maximum_input_id": 4,
        "validation_before_device_transfer": True,
        "same_token_batches_reused_for_all_modes": True,
    }
    assert len(calls) == 4
    assert torch.equal(calls[0][1], calls[1][1])
    assert torch.equal(calls[2][1], calls[3][1])
    assert result["candidate"].shape == (4, 2)
