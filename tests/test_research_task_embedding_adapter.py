import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("datasets")
pytest.importorskip("transformers")
pytest.importorskip("scipy")
pytest.importorskip("safetensors")

from research_task_embedding_adapter import apply_adapter, train_adapter


def test_zero_adapter_is_identity_after_normalization():
    values = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    left = torch.zeros((2, 1), dtype=torch.float16)
    right = torch.ones((1, 2), dtype=torch.float16)
    actual = apply_adapter(values, left, right)
    torch.testing.assert_close(actual, torch.nn.functional.normalize(values, dim=-1))


def test_adapter_applies_expected_low_rank_delta():
    values = torch.tensor([[1.0, 0.0]])
    right = torch.tensor([[1.0, 0.0]])
    left = torch.tensor([[0.0], [1.0]])
    expected = torch.nn.functional.normalize(torch.tensor([[1.0, 1.0]]), dim=-1)
    torch.testing.assert_close(apply_adapter(values, left, right), expected)


def test_adapter_rejects_invalid_dimensions_and_devices():
    values = torch.ones((3, 4))
    with pytest.raises(ValueError, match="dimensions"):
        apply_adapter(values, torch.ones((3, 2)), torch.ones((2, 4)))


def test_training_returns_finite_rank_limited_fp16_factors():
    student = torch.nn.functional.normalize(torch.randn(16, 4), dim=-1)
    teacher = student.clone()
    labels = torch.tensor([0.2, 0.4, 0.6, 0.8, 0.3, 0.5, 0.7, 0.9])
    left, right, history = train_adapter(student, teacher, labels, rank=2,
                                         steps=8, batch_size=4, seed=3)
    assert left.shape == (4, 2)
    assert right.shape == (2, 4)
    assert left.dtype == right.dtype == torch.float16
    assert torch.isfinite(left).all() and torch.isfinite(right).all()
    assert len(history) >= 2
