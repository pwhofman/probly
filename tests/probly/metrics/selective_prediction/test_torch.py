"""PyTorch backend tests for the selective prediction metrics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from ._suite import ALL_CHECKS  # noqa: E402


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda check: check.__name__)
def test_torch_selective_prediction_metrics(check: Callable[[Any], None]) -> None:
    check(torch.as_tensor)


def test_torch_metrics_keep_float32() -> None:
    from probly.metrics.selective_prediction import aurc  # noqa: PLC0415

    result = aurc(torch.tensor([0.1, 0.2]), torch.tensor([0.0, 1.0]))
    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.float32
