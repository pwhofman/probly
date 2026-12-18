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
    from probly.metrics import aurc  # noqa: PLC0415

    result = aurc(torch.tensor([0.1, 0.2]), torch.tensor([0.0, 1.0]))
    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.float32


def test_torch_metrics_match_numpy_with_nan_and_ties() -> None:
    import numpy as np  # noqa: PLC0415

    from probly.metrics import augrc, aurc, risk_coverage_curve  # noqa: PLC0415

    rng = np.random.default_rng(0)
    criterion = np.round(rng.random(200), 1)
    criterion[rng.random(200) < 0.2] = np.nan
    criterion[:3] = [np.inf, -np.inf, np.inf]
    losses = rng.random(200)
    for metric in (aurc, augrc):
        expected = float(metric(criterion, losses))
        assert np.isfinite(expected)
        assert float(metric(torch.from_numpy(criterion), torch.from_numpy(losses))) == pytest.approx(expected)
    for actual, expected in zip(
        risk_coverage_curve(torch.from_numpy(criterion), torch.from_numpy(losses)),
        risk_coverage_curve(criterion, losses),
        strict=True,
    ):
        np.testing.assert_allclose(actual.numpy(), expected, equal_nan=True)
