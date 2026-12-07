"""Regression coverage for mixed-precision layer benchmark activation dtypes."""
import pytest
import torch
from torch import nn

pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("transformers")

from research_mixed_int4_int8 import layer_input_for_module


def test_reference_linear_receives_its_weight_dtype():
    activation = torch.randn(2, 5, dtype=torch.float16)
    reference = nn.Linear(5, 3, dtype=torch.float32)
    converted = layer_input_for_module(reference, activation)

    assert converted.dtype == reference.weight.dtype
    assert converted.device == activation.device
    assert activation.dtype == torch.float16


def test_half_linear_and_packed_style_module_keep_half_activation():
    activation = torch.randn(2, 5, dtype=torch.float16)
    half_linear = nn.Linear(5, 3, dtype=torch.float16)
    identity = nn.Identity()

    assert layer_input_for_module(half_linear, activation) is activation
    assert layer_input_for_module(identity, activation) is activation
