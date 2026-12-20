"""Dispatched definition of the selective prediction evaluation task."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from flextype import flexdispatch

from probly.evaluation._metric_spec import parse_metric_spec
from probly.metrics import augrc, aurc, coverage_at_risk, risk_at_coverage

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

DEFAULT_SELECTIVE_PREDICTION_METRICS: tuple[str, ...] = ("aurc", "augrc", "risk@1")


@flexdispatch
def selective_prediction(criterion: object, losses: object, n_bins: int = 50) -> tuple[object, object]:
    """Selective prediction downstream task for evaluation.

    This is the binned evaluation. For the exact risk-coverage curve and its summaries, which do not depend on
    ``n_bins`` or on the order of tied instances, see :func:`evaluate_selective_prediction` and
    :func:`~probly.metrics.risk_coverage_curve`.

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


STATIC_METRICS: dict[str, Callable[[Any, Any], Any]] = {
    "aurc": aurc,
    "augrc": augrc,
}
"""Summaries of the whole risk-coverage curve."""

DYNAMIC_METRICS: dict[str, tuple[Callable[[Any, Any, float], tuple[float, float]], str]] = {
    "risk": (risk_at_coverage, "coverage"),
    "coverage": (coverage_at_risk, "risk"),
}
"""Working points of the risk-coverage curve, each with the name of the realized quantity it reports as well."""


def _working_point(name: str) -> tuple[str, float]:
    """Split a working-point metric such as ``"risk@0.8"`` or ``"risk@80%"`` into its kind and its target."""
    try:
        kind, target = parse_metric_spec(name)
        if kind not in DYNAMIC_METRICS:
            raise KeyError(kind)  # noqa: TRY301
    except Exception as e:
        msg = (
            f"Unknown selective prediction metric {name!r}. Use 'aurc', 'augrc', 'risk@<coverage>' or "
            "'coverage@<risk>', for example 'risk@0.8'."
        )
        raise ValueError(msg) from e
    return kind, target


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

            - ``"aurc"``: area under the risk-coverage curve, see :func:`~probly.metrics.aurc`.
            - ``"augrc"``: area under the generalized risk-coverage curve, see
              :func:`~probly.metrics.augrc`.
            - ``"risk@<coverage>"``: selective risk at a target coverage, such as ``"risk@0.8"`` or
              ``"risk@80%"``. Also reports the realized coverage as ``"risk@<coverage>:coverage"``.
            - ``"coverage@<risk>"``: largest coverage with at most the target risk, such as ``"coverage@0.05"``.
              Also reports the realized risk as ``"coverage@<risk>:risk"``.

            ``"all"`` stands for every summary of the whole curve and the risk at full coverage. This is also the
            default, ``("aurc", "augrc", "risk@1")``; the risk at full coverage is the plain mean loss, which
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
    elif metrics == "all":
        names = (*STATIC_METRICS, "risk@1")
    elif isinstance(metrics, str):
        names = (metrics,)
    else:
        names = tuple(metrics)

    result: dict[str, float] = {}
    for name in names:
        static_metric = STATIC_METRICS.get(name.lower().strip()) if isinstance(name, str) else None
        if static_metric is not None:
            result[name] = float(static_metric(criterion, losses))
        else:
            kind, target = _working_point(name)
            dynamic_metric, realized = DYNAMIC_METRICS[kind]
            result[name], result[f"{name}:{realized}"] = dynamic_metric(criterion, losses, target)
    return result
