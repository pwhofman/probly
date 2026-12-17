"""Backend-free definitions of the selective prediction metrics."""

from __future__ import annotations

import math
from typing import Any, NamedTuple, cast

from flextype import flexdispatch


class RiskCoverageStatistics[A](NamedTuple):
    """Sorted statistics from which every selective prediction metric is computed.

    All fields are one-dimensional arrays with one entry per instance, ordered from the most certain instance
    (smallest criterion) to the least certain one.

    Attributes:
        thresholds: The criterion values in ascending order.
        accepted: The number of instances whose criterion is at most the threshold.
        accepted_loss: The summed loss of the instances whose criterion is at most the threshold.
        rank: The positions ``1, ..., n`` as floats.
        expected_loss: The summed loss of the ``rank`` most certain instances, averaged over all orders of
            instances with tied criterion values.
    """

    thresholds: A
    accepted: A
    accepted_loss: A
    rank: A
    expected_loss: A


@flexdispatch
def risk_coverage_statistics(criterion: object, losses: object) -> RiskCoverageStatistics[Any]:
    """Sort the losses by criterion and accumulate them, treating tied criterion values as one step.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain.
        losses: Loss of each prediction, of shape ``(n,)``.

    Returns:
        The sorted statistics, see :class:`RiskCoverageStatistics`.

    Raises:
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    msg = f"No selective prediction metrics are registered for type {type(criterion).__name__}."
    raise NotImplementedError(msg)


def _checked_statistics(criterion: object, losses: object) -> RiskCoverageStatistics[Any]:
    """Validate the shapes of the inputs and return their sorted statistics."""
    criterion_shape = tuple(cast("Any", criterion).shape)
    losses_shape = tuple(cast("Any", losses).shape)
    if len(criterion_shape) != 1:
        msg = f"criterion must be one-dimensional with one value per instance, got shape {criterion_shape}."
        raise ValueError(msg)
    if criterion_shape != losses_shape:
        msg = f"criterion and losses must have the same shape, got {criterion_shape} and {losses_shape}."
        raise ValueError(msg)
    if criterion_shape[0] == 0:
        msg = "criterion and losses must contain at least one instance."
        raise ValueError(msg)
    return risk_coverage_statistics(criterion, losses)


def risk_coverage_curve(criterion: object, losses: object) -> tuple[Any, Any, Any]:
    """Compute the exact risk-coverage curve of an uncertainty criterion.

    The predictions are accepted in the order of their criterion, the most certain first. Point ``i`` of the curve
    accepts every prediction whose criterion is at most ``thresholds[i]``. Predictions with tied criterion values
    are accepted together, so the curve does not depend on the order of the instances; a run of ties shows up as
    repeated points.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain. Must not contain
            NaN.
        losses: Loss of each prediction, of shape ``(n,)``, for example from
            :func:`~probly.metrics.zero_one_loss_per_instance`.

    Returns:
        A tuple ``(coverage, risk, thresholds)`` of arrays of shape ``(n,)``:

        - coverage: The fraction of accepted predictions, non-decreasing and ending at 1.
        - risk: The mean loss of the accepted predictions, also called selective risk.
        - thresholds: The criterion values in ascending order.

    Raises:
        ValueError: If the inputs are not one-dimensional, differ in shape, or are empty.
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    stats = _checked_statistics(criterion, losses)
    num_instances = cast("Any", criterion).shape[0]
    return stats.accepted / num_instances, stats.accepted_loss / stats.accepted, stats.thresholds


def aurc(criterion: object, losses: object) -> Any:  # noqa: ANN401
    """Compute the area under the risk-coverage curve (AURC).

    The AURC is the mean selective risk over the coverages ``1/n, 2/n, ..., 1``
    (Geifman et al., 2019). Lower is better. Where criterion values are tied, the selective risk is averaged over
    all orders of the tied instances, so the result does not depend on the order of the inputs.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain. Must not contain
            NaN.
        losses: Loss of each prediction, of shape ``(n,)``.

    Returns:
        The AURC as a backend scalar.

    Raises:
        ValueError: If the inputs are not one-dimensional, differ in shape, or are empty.
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    stats = _checked_statistics(criterion, losses)
    return (stats.expected_loss / stats.rank).mean()


def augrc(criterion: object, losses: object) -> Any:  # noqa: ANN401
    """Compute the area under the generalized risk-coverage curve (AUGRC).

    The generalized risk at a coverage is the summed loss of the accepted predictions divided by the number of
    all predictions, that is the rate of accepted failures (Traub et al., 2024). The AUGRC is the area under it
    over the coverage, starting from zero risk at zero coverage. Unlike the AURC it does not overweight failures
    at low coverage. Lower is better. Tied criterion values are interpolated linearly, which equals the average
    over all orders of the tied instances.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain. Must not contain
            NaN.
        losses: Loss of each prediction, of shape ``(n,)``.

    Returns:
        The AUGRC as a backend scalar.

    Raises:
        ValueError: If the inputs are not one-dimensional, differ in shape, or are empty.
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    stats = _checked_statistics(criterion, losses)
    num_instances = cast("Any", criterion).shape[0]
    # Trapezoid rule over the points (k / n, expected_loss_k / n) for k = 0, ..., n with zero loss at k = 0.
    return (stats.expected_loss.sum() - stats.expected_loss[-1] / 2.0) / num_instances**2


def risk_at_coverage(criterion: object, losses: object, coverage: float) -> tuple[float, float]:
    """Compute the selective risk at a target coverage.

    The working point is the smallest threshold that accepts at least the target fraction of predictions. With
    tied criterion values the realized coverage can exceed the target.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain. Must not contain
            NaN.
        losses: Loss of each prediction, of shape ``(n,)``.
        coverage: Target coverage in ``(0, 1]``.

    Returns:
        A tuple ``(risk, realized_coverage)`` of Python floats.

    Raises:
        ValueError: If ``coverage`` is outside ``(0, 1]`` or the inputs are invalid.
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    if not 0.0 < coverage <= 1.0:
        msg = f"coverage must be in (0, 1], got {coverage}."
        raise ValueError(msg)
    coverages, risks, _ = risk_coverage_curve(criterion, losses)
    num_instances = coverages.shape[0]
    # The tolerance keeps float error in coverage * n from skipping a reachable working point.
    needed = math.ceil(coverage * num_instances - 1e-9)
    index = int((coverages * num_instances < needed - 0.5).sum())
    return float(risks[index]), float(coverages[index])


def coverage_at_risk(criterion: object, losses: object, risk: float) -> tuple[float, float]:
    """Compute the largest coverage whose selective risk is at most a target risk.

    Every threshold is checked, since the selective risk is not monotone in the coverage.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain. Must not contain
            NaN.
        losses: Loss of each prediction, of shape ``(n,)``.
        risk: Target selective risk.

    Returns:
        A tuple ``(coverage, realized_risk)`` of Python floats. If no threshold reaches the target risk, the
        coverage is 0 and the realized risk is NaN.

    Raises:
        ValueError: If the inputs are invalid.
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    coverages, risks, _ = risk_coverage_curve(criterion, losses)
    feasible = risks <= risk
    if not bool(feasible.any()):
        return 0.0, math.nan
    index = int((coverages * feasible).argmax())
    return float(coverages[index]), float(risks[index])
