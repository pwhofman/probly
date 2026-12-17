"""Dispatched definition of the selective prediction evaluation task."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flextype import flexdispatch

from probly.metrics.selective_prediction import augrc, aurc, coverage_at_risk, risk_at_coverage

if TYPE_CHECKING:
    from collections.abc import Iterable

DEFAULT_SELECTIVE_PREDICTION_METRICS: tuple[str, ...] = ("aurc", "augrc", "risk@1")


@flexdispatch
def selective_prediction(criterion: object, losses: object, n_bins: int = 50) -> tuple[object, object]:
    """Selective prediction downstream task for evaluation.

    This is the binned evaluation. For the exact risk-coverage curve and its summaries, which do not depend on
    ``n_bins`` or on the order of tied instances, see :func:`evaluate_selective_prediction` and
    :mod:`probly.metrics.selective_prediction`.

    Perform selective prediction based on criterion and losses. The criterion is used to sort the losses.
    In line with uncertainty literature the sorting is done in descending order, i.e. the losses with the
    largest criterion are rejected first. Ties are broken by input position: among equal criterion values,
    earlier instances are rejected first, so results are deterministic across backends.

    Args:
        criterion: Criterion values of shape (n_instances,).
        losses: Loss values of shape (n_instances,).
        n_bins: Number of bins.

    Returns:
        A tuple containing:
            - aurc: Area under the risk / loss curve.
            - bin_losses: Loss per bin of shape (n_bins,).

    Raises:
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    msg = f"No selective_prediction implementation registered for type {type(criterion)}"
    raise NotImplementedError(msg)


def _working_point(name: str) -> tuple[str, float]:
    """Split a working-point metric such as ``"risk@0.8"`` or ``"risk@80%"`` into its kind and its target."""
    kind, _, target = name.partition("@")
    try:
        value = float(target.removesuffix("%")) / 100.0 if target.endswith("%") else float(target)
    except ValueError:
        value = float("nan")
    if kind not in {"risk", "coverage"} or value != value:  # noqa: PLR0124
        msg = (
            f"Unknown selective prediction metric {name!r}. Use 'aurc', 'augrc', 'risk@<coverage>' or "
            "'coverage@<risk>', for example 'risk@0.8'."
        )
        raise ValueError(msg)
    return kind, value


def evaluate_selective_prediction(
    criterion: object,
    losses: object,
    metrics: str | Iterable[str] | None = None,
) -> dict[str, float]:
    """Evaluate how well an uncertainty criterion ranks predictions for selective prediction.

    Args:
        criterion: Uncertainty criterion of shape ``(n,)``. Higher values mean more uncertain, so they are
            rejected first. Must not contain NaN.
        losses: Loss of each prediction, of shape ``(n,)``.
        metrics: The metrics to compute, one name or several:

            - ``"aurc"``: area under the risk-coverage curve, see :func:`~probly.metrics.selective_prediction.aurc`.
            - ``"augrc"``: area under the generalized risk-coverage curve, see
              :func:`~probly.metrics.selective_prediction.augrc`.
            - ``"risk@<coverage>"``: selective risk at a target coverage, such as ``"risk@0.8"`` or
              ``"risk@80%"``. Also reports the realized coverage as ``"risk@<coverage>:coverage"``.
            - ``"coverage@<risk>"``: largest coverage with at most the target risk, such as ``"coverage@0.05"``.
              Also reports the realized risk as ``"coverage@<risk>:risk"``.

            Defaults to ``("aurc", "augrc", "risk@1")``; the risk at full coverage is the plain mean loss, which
            separates a better predictor from a better ranking.

    Returns:
        A dictionary from metric name to its value as a Python float.

    Raises:
        ValueError: If a metric name is unknown, or the inputs are not one-dimensional, differ in shape, or are
            empty.
        NotImplementedError: If no implementation is registered for the type of ``criterion``.
    """
    if metrics is None:
        names: tuple[str, ...] = DEFAULT_SELECTIVE_PREDICTION_METRICS
    elif isinstance(metrics, str):
        names = (metrics,)
    else:
        names = tuple(metrics)

    result: dict[str, float] = {}
    for name in names:
        if name == "aurc":
            result[name] = float(aurc(criterion, losses))
        elif name == "augrc":
            result[name] = float(augrc(criterion, losses))
        else:
            kind, target = _working_point(name)
            if kind == "risk":
                result[name], result[f"{name}:coverage"] = risk_at_coverage(criterion, losses, target)
            else:
                result[name], result[f"{name}:risk"] = coverage_at_risk(criterion, losses, target)
    return result
