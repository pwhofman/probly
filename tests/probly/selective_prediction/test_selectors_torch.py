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
