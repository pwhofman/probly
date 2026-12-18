"""Backend-agnostic tests for the selective prediction metrics."""

from __future__ import annotations

import pytest

from probly.metrics import aurc, risk_coverage_statistics


def test_unregistered_type_raises() -> None:
    with pytest.raises(NotImplementedError, match="selective prediction metrics"):
        risk_coverage_statistics(object(), object())


def test_list_input_raises_before_dispatch() -> None:
    with pytest.raises(AttributeError):
        aurc([0.1, 0.2], [0.0, 1.0])


def test_risk_coverage_metrics_are_exported_from_the_flat_package() -> None:
    import probly.metrics  # noqa: PLC0415

    exported = {"risk_coverage_curve", "aurc", "augrc", "risk_at_coverage", "coverage_at_risk"}
    assert exported <= set(probly.metrics.__all__)
    # The statistics behind them are importable helpers, like the other dispatched helpers of the package.
    assert "risk_coverage_statistics" not in probly.metrics.__all__
    assert callable(probly.metrics.risk_coverage_statistics)
    assert probly.metrics.RiskCoverageStatistics._fields[0] == "thresholds"
