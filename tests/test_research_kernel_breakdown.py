import pytest
pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("scipy")
pytest.importorskip("numpy")
pytest.importorskip("safetensors")

import torch

from research_kernel_breakdown import make_stages, median_interval, relative_l2


def test_stages_compose_like_the_full_wrapper():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    weight = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10
    bias = torch.arange(5, dtype=torch.float32)

    def kernel(x16):
        return torch.nn.functional.linear(x16.float(), weight)

    stages = make_stages(x, kernel, bias, x.dtype)
    converted = stages["activation_cast_contiguous"]()
    raw = stages["kernel_preconverted_input"](converted)
    composed = stages["output_cast_precomputed_output"](
        stages["bias_add_precomputed_output"](raw)
    )
    torch.testing.assert_close(composed, stages["full_wrapper"]())
    torch.testing.assert_close(composed, torch.nn.functional.linear(x, weight, bias))


def test_stages_keep_missing_bias_and_output_dtype_contract():
    x = torch.ones((2, 3), dtype=torch.float32)
    stages = make_stages(x, lambda value: value.float().sum(dim=-1, keepdim=True), None, torch.float16)
    result = stages["full_wrapper"]()
    assert result.dtype == torch.float16
    torch.testing.assert_close(result, torch.full((2, 1), 3, dtype=torch.float16))


def test_stage_input_and_statistics_validation():
    with pytest.raises(ValueError):
        make_stages(torch.ones(4), lambda value: value, None, torch.float32)
    assert relative_l2(torch.tensor([2.0]), torch.tensor([1.0])) == pytest.approx(1.0)
    assert median_interval([1.0, 2.0, 3.0], seed=4) == median_interval([1.0, 2.0, 3.0], seed=4)
    with pytest.raises(ValueError):
        median_interval([1.0], seed=4)
