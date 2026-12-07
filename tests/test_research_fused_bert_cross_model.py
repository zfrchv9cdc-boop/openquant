import pytest
import torch
from transformers import BertConfig, BertModel

from openquant.inference_v07 import PackedInt4Embedding, PackedInt4Linear
from research_fused_bert_cross_model import (
    quantize_bert_model,
    validate_sentence_transformer_metadata,
)


def tiny_bert():
    return BertModel(BertConfig(
        vocab_size=37,
        hidden_size=35,
        num_hidden_layers=1,
        num_attention_heads=5,
        intermediate_size=53,
        max_position_embeddings=65,
        type_vocab_size=2,
    )).eval()


def test_converts_linear_and_word_position_tables_and_preserves_other_state():
    original = tiny_bert()
    reference_type = original.embeddings.token_type_embeddings.weight.detach().clone()
    reference_layer_norm = original.embeddings.LayerNorm.weight.detach().clone()
    reference_bias = original.encoder.layer[0].intermediate.dense.bias.detach().clone()
    counts = quantize_bert_model(original, group_size=32)

    assert counts == {"linear": 7, "embedding": 2}
    assert isinstance(original.encoder.layer[0].intermediate.dense, PackedInt4Linear)
    assert isinstance(original.embeddings.word_embeddings, PackedInt4Embedding)
    assert isinstance(original.embeddings.position_embeddings, PackedInt4Embedding)
    assert isinstance(original.embeddings.token_type_embeddings, torch.nn.Embedding)
    assert isinstance(original.embeddings.LayerNorm, torch.nn.LayerNorm)
    assert original.embeddings.word_embeddings.padded_dim == 64
    assert torch.equal(original.embeddings.token_type_embeddings.weight, reference_type)
    assert torch.equal(original.embeddings.LayerNorm.weight, reference_layer_norm)
    assert torch.equal(original.encoder.layer[0].intermediate.dense.bias, reference_bias)


@pytest.mark.parametrize("group_size", [0, 1, 3, -2, True, 32.0])
def test_rejects_invalid_group_size_without_partial_conversion(group_size):
    model = tiny_bert()
    word_table = model.embeddings.word_embeddings
    with pytest.raises(ValueError):
        quantize_bert_model(model, group_size=group_size)
    assert model.embeddings.word_embeddings is word_table


def test_rejects_non_bert_and_relative_position_models():
    model = tiny_bert()
    model.config.model_type = "roberta"
    with pytest.raises(TypeError, match="absolute-position Hugging Face BERT"):
        quantize_bert_model(model)

    model = tiny_bert()
    model.config.position_embedding_type = "relative_key"
    with pytest.raises(TypeError, match="absolute-position Hugging Face BERT"):
        quantize_bert_model(model)


def test_nonfinite_weight_does_not_leave_a_partially_converted_model():
    model = tiny_bert()
    word_table = model.embeddings.word_embeddings
    model.pooler.dense.weight.data[0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        quantize_bert_model(model)

    assert model.embeddings.word_embeddings is word_table
    assert isinstance(model.encoder.layer[0].attention.self.query, torch.nn.Linear)


def _write_sentence_transformer_metadata(root, *, pooling_mode="mean_tokens", max_seq_length=64):
    (root / "1_Pooling").mkdir(parents=True, exist_ok=True)
    (root / "modules.json").write_text(
        '[{"type":"sentence_transformers.models.Transformer"},'
        '{"type":"sentence_transformers.models.Pooling"}]', encoding="utf-8")
    (root / "1_Pooling" / "config.json").write_text(
        '{"word_embedding_dimension":32,"pooling_mode_mean_tokens":'
        + str(pooling_mode == "mean_tokens").lower()
        + ',"pooling_mode_cls_token":'
        + str(pooling_mode == "cls_token").lower() + '}', encoding="utf-8")
    (root / "sentence_bert_config.json").write_text(
        '{"max_seq_length":' + str(max_seq_length) + '}', encoding="utf-8")


def test_validates_sentence_transformer_pooling_contract(tmp_path):
    _write_sentence_transformer_metadata(tmp_path)
    result = validate_sentence_transformer_metadata(tmp_path, hidden_size=32, max_positions=128)
    assert result == {
        "module_types": ["Transformer", "Pooling"],
        "active_pooling_modes": ["pooling_mode_mean_tokens"],
        "max_seq_length": 64,
    }


def test_rejects_pooling_or_sequence_contract_mismatch(tmp_path):
    _write_sentence_transformer_metadata(tmp_path, pooling_mode="cls_token")
    with pytest.raises(ValueError, match="masked mean-token pooling"):
        validate_sentence_transformer_metadata(tmp_path, hidden_size=32, max_positions=128)

    _write_sentence_transformer_metadata(tmp_path, max_seq_length=129)
    with pytest.raises(ValueError, match="max_seq_length"):
        validate_sentence_transformer_metadata(tmp_path, hidden_size=32, max_positions=128)
