"""Backend-agnostic tests for the selective prediction metrics."""

from __future__ import annotations

import pytest

from probly.metrics.selective_prediction import aurc, risk_coverage_statistics


def test_unregistered_type_raises() -> None:
    with pytest.raises(NotImplementedError, match="selective prediction metrics"):
        risk_coverage_statistics(object(), object())


def test_list_input_raises_before_dispatch() -> None:
    with pytest.raises(AttributeError):
        aurc([0.1, 0.2], [0.0, 1.0])
