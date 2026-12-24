"""Plotting utilities for selective prediction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from probly.metrics.selective_prediction import aurc, risk_coverage_curve

from .config import PlotConfig
from .ood import _resolve_axes
from .utils import _plot_line_with_outline

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure

    from probly.lazy_types import NativeArray


def _numpy(values: object) -> np.ndarray:
    """Copy backend values to NumPy for drawing."""
    detach = getattr(values, "detach", None)
    return np.asarray(detach().cpu() if callable(detach) else values)


def plot_risk_coverage_curve(
    criterion: NativeArray | Mapping[str, NativeArray],
    losses: NativeArray,
    threshold: float | Mapping[str, float] | None = None,
    ax: Axes | None = None,
    config: PlotConfig | None = None,
) -> Figure | SubFigure:
    """Plot the risk-coverage curve of one or several uncertainty criteria.

    The curve is the exact one of :func:`~probly.metrics.selective_prediction.risk_coverage_curve`: predictions are
    accepted from the most certain to the least certain one, and each point shows the fraction of accepted predictions
    and their mean loss. The legend gives the AURC of each curve, see
    :func:`~probly.metrics.selective_prediction.aurc`. A horizontal reference line shows the risk at full coverage,
    which is what a criterion without any ranking ability gives at every coverage in expectation.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``, where higher values mean more uncertain. To compare
            several criteria of the same predictions on the same axes, pass a mapping from their names to
            their values.
        losses: Loss of each prediction, of shape ``(n,)``, for example from
            :func:`~probly.metrics.zero_one_loss_per_instance`.
        threshold: An operating point to mark: predictions with a criterion of at most ``threshold`` are
            accepted, and the point is shown at their coverage and risk. For several criteria, pass a mapping
            from the names of the criteria to mark to their thresholds. No point is drawn for a threshold that
            accepts no prediction.
        ax: Optional pre-existing axes for subplot composition.  When
            ``None`` a new figure is created.
        config: Plot configuration.  Defaults to ``PlotConfig()`` when
            ``None``.

    Returns:
        The figure that contains the risk-coverage curve.

    Raises:
        RuntimeError: If *ax* is provided but has no associated figure.
        ValueError: If the inputs are not one-dimensional, differ in shape, are empty, or contain NaN.
        KeyError: If ``threshold`` names a criterion that is not given.
        TypeError: If several criteria are given with a single threshold.
    """
    config = config or PlotConfig()
    named = isinstance(criterion, Mapping)
    criteria: Mapping[str, Any] = criterion if isinstance(criterion, Mapping) else {"": criterion}
    if threshold is None:
        thresholds: Mapping[str, float] = {}
    elif isinstance(threshold, Mapping):
        thresholds = threshold
    elif named:
        msg = "With several criteria, threshold must map the names of the criteria to their thresholds."
        raise TypeError(msg)
    else:
        thresholds = {"": threshold}
    unknown = [name for name in thresholds if name not in criteria]
    if unknown:
        msg = f"threshold names criteria that are not given: {unknown}."
        raise KeyError(msg)

    # Computed first, so that invalid inputs do not leave an empty figure behind.
    curves = [
        (*risk_coverage_curve(values, losses)[:2], float(cast("Any", aurc(values, losses))))
        for values in criteria.values()
    ]
    fig, ax = _resolve_axes(ax, config)

    for index, ((name, values), (coverage, risk, area)) in enumerate(zip(criteria.items(), curves, strict=True)):
        _plot_line_with_outline(
            ax,
            _numpy(coverage),
            _numpy(risk),
            linewidth=config.line_width,
            color=config.color(index),
            label=f"{name} (AURC = {area:.3f})" if named else f"AURC = {area:.3f}",
        )
        if name not in thresholds:
            continue
        accepted = _numpy(values) <= thresholds[name]
        if not accepted.any():
            continue
        point_coverage = float(accepted.mean())
        point_risk = float(_numpy(losses)[accepted].mean())
        ax.scatter(
            [point_coverage],
            [point_risk],
            s=config.marker_size * 2,
            color=config.color(index),
            edgecolors="white",
            zorder=3,
            label=(
                f"{name + ': ' if named else ''}threshold = {thresholds[name]:.3g}\n"
                f"(coverage = {point_coverage:.3f}, risk = {point_risk:.3f})"
            ),
        )

    full_risk = float(_numpy(losses).mean())
    ax.axhline(full_risk, linestyle="--", color=config.color_neutral, label=f"Full coverage (risk = {full_risk:.3f})")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk")
    ax.set_title("Risk-Coverage Curve")
    ax.legend(loc="best")
    ax.grid(True, linestyle=config.grid_linestyle, alpha=config.grid_alpha)

    return fig
