"""PyTorch backend tests for the selectors."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from probly.selective_prediction.selectors import selector  # noqa: E402


def test_torch_selector_returns_tensor_mask() -> None:
    scores = torch.linspace(0, 1, 11)
    rule = selector(coverage=0.5).calibrate(scores)
    accepted = rule.select(scores)
    assert isinstance(accepted, torch.Tensor)
    assert accepted.dtype == torch.bool
    assert int(accepted.sum()) == 6


def test_torch_selector_calibrates_on_tensors_with_gradients() -> None:
    scores = torch.linspace(0, 1, 100, requires_grad=True)
    losses = torch.zeros(100)
    rule = selector(risk=0.05, delta=0.1).calibrate(scores, losses)
    assert rule.threshold == pytest.approx(1.0)


def test_torch_selector_takes_tensor_likes_from_the_registered_backend() -> None:
    from probly.selective_prediction.selectors._common import _as_array, _to_numpy_scores  # noqa: PLC0415

    scores = torch.tensor([0.25, 0.5], dtype=torch.float32, requires_grad=True)
    assert _as_array(scores) is scores
    copied = _to_numpy_scores(scores)
    assert copied.dtype == "float64"
    assert copied.tolist() == [0.25, 0.5]
