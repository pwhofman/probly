"""Tests for ``probly.plot.selective_prediction``: the risk-coverage curve."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from probly.metrics.selective_prediction import aurc, risk_coverage_curve
from probly.plot import PlotConfig, plot_risk_coverage_curve

CRITERION = np.array([0.3, 0.1, 0.4, 0.2, 0.4])
LOSSES = np.array([1.0, 0.0, 1.0, 0.0, 0.0])


def _legend(ax: plt.Axes) -> list[str]:
    legend = ax.get_legend()
    assert legend is not None
    return [text.get_text() for text in legend.get_texts()]


@pytest.mark.usefixtures("_close_figures")
class TestRiskCoverageCurve:
    """Visualisation helper for selective prediction."""

    def test_draws_the_exact_curve_with_its_aurc(self) -> None:
        fig = plot_risk_coverage_curve(CRITERION, LOSSES)
        ax = fig.axes[0]
        assert ax.get_title() == "Risk-Coverage Curve"
        assert ax.get_xlabel() == "Coverage"
        assert ax.get_ylabel() == "Selective Risk"
        coverage, risk, _ = risk_coverage_curve(CRITERION, LOSSES)
        # The outline is drawn first, the curve second.
        np.testing.assert_allclose(ax.lines[1].get_xdata(), coverage)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), risk)
        assert f"AURC = {float(aurc(CRITERION, LOSSES)):.3f}" in _legend(ax)
        assert any(text.startswith("Full coverage (risk = 0.400)") for text in _legend(ax))
        assert not ax.collections

    def test_marks_the_operating_point_of_a_threshold(self) -> None:
        fig = plot_risk_coverage_curve(CRITERION, LOSSES, threshold=0.3)
        ax = fig.axes[0]
        (point,) = ax.collections
        np.testing.assert_allclose(point.get_offsets(), [[0.6, 1 / 3]])
        assert "threshold = 0.3\n(coverage = 0.600, risk = 0.333)" in _legend(ax)

    def test_threshold_that_accepts_nothing_draws_no_point(self) -> None:
        fig = plot_risk_coverage_curve(CRITERION, LOSSES, threshold=-1.0)
        assert not fig.axes[0].collections

    def test_compares_several_named_criteria(self) -> None:
        criteria = {"total": CRITERION, "epistemic": CRITERION[::-1].copy()}
        fig = plot_risk_coverage_curve(criteria, LOSSES, threshold={"epistemic": 0.2})
        ax = fig.axes[0]
        legend = _legend(ax)
        assert f"total (AURC = {float(aurc(criteria['total'], LOSSES)):.3f})" in legend
        assert f"epistemic (AURC = {float(aurc(criteria['epistemic'], LOSSES)):.3f})" in legend
        assert any(text.startswith("epistemic: threshold = 0.2") for text in legend)
        assert len(ax.collections) == 1
        config = PlotConfig()
        assert ax.lines[1].get_color() == config.color(0)
        assert ax.lines[3].get_color() == config.color(1)

    def test_checks_thresholds_of_several_criteria(self) -> None:
        criteria = {"total": CRITERION}
        with pytest.raises(TypeError, match="map the names"):
            plot_risk_coverage_curve(criteria, LOSSES, threshold=0.3)
        with pytest.raises(KeyError, match="aleatoric"):
            plot_risk_coverage_curve(criteria, LOSSES, threshold={"aleatoric": 0.3})

    def test_with_explicit_axes(self) -> None:
        fig, ax = plt.subplots()
        result = plot_risk_coverage_curve(CRITERION, LOSSES, ax=ax, config=PlotConfig())
        assert result is fig

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match="same, nonzero length"):
            plot_risk_coverage_curve(CRITERION, LOSSES[:-1])
        with pytest.raises(ValueError, match="NaN"):
            plot_risk_coverage_curve(np.array([0.3, np.nan, 0.4, 0.2, 0.4]), LOSSES)
        assert not plt.get_fignums()
