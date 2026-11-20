import json

import numpy as np
import pytest

# Skip cleanly on minimal installs before importing the research modules.
pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("safetensors")

import torch

from research_second_encoder import (
    MODEL_REVISION,
    LAYERS,
    mean_pool_normalize,
    resolve_layers,
    snapshot_manifest_hash,
    validate_pooling_config,
)


def fake_encoder(layer_count=3):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"num_hidden_layers": layer_count})()
            self.encoder = torch.nn.Module()
            self.encoder.layer = torch.nn.ModuleList()
            for _ in range(layer_count):
                block = torch.nn.Module()
                block.intermediate = torch.nn.Module()
                block.intermediate.dense = torch.nn.Linear(4, 8)
                self.encoder.layer.append(block)

    return Model()


def test_resolves_three_intermediate_layers():
    model = fake_encoder()
    assert resolve_layers(model) == LAYERS


def test_rejects_wrong_layer_count():
    with pytest.raises(ValueError, match="three-layer"):
        resolve_layers(fake_encoder(layer_count=2))


def test_masked_mean_pooling_ignores_padding_and_normalizes():
    hidden = torch.tensor([[[3.0, 0.0], [0.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    expected = torch.tensor([[0.6, 0.8]])
    torch.testing.assert_close(mean_pool_normalize(hidden, mask), expected)


def test_mean_pooling_rejects_incompatible_shapes():
    with pytest.raises(ValueError, match="shapes"):
        mean_pool_normalize(torch.ones(1, 2, 3), torch.ones(1, 3))


def test_pinned_model_revision_is_full_commit():
    assert len(MODEL_REVISION) == 40
    assert all(char in "0123456789abcdef" for char in MODEL_REVISION)


def test_pooling_config_requires_mean_tokens(tmp_path):
    pooling = tmp_path / "1_Pooling"
    pooling.mkdir()
    config = {
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    }
    (pooling / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert validate_pooling_config(tmp_path) == config
    config["pooling_mode_mean_tokens"] = False
    (pooling / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="pooling config"):
        validate_pooling_config(tmp_path)


def test_snapshot_manifest_hash_is_stable_and_tracks_file_content(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"model bytes")
    cache = tmp_path / ".cache"
    cache.mkdir()
    (cache / "metadata.lock").write_bytes(b"ignored hub metadata")
    first, manifest = snapshot_manifest_hash(tmp_path)
    second, _ = snapshot_manifest_hash(tmp_path)
    assert first == second
    assert manifest[0]["path"] == "model.safetensors"
    assert len(manifest) == 1
    (tmp_path / "model.safetensors").write_bytes(b"updated model")
    third, _ = snapshot_manifest_hash(tmp_path)
    assert third != first
