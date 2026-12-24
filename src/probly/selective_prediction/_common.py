"""Selective predictors and the selectors they apply, see :mod:`probly.selective_prediction`."""

from __future__ import annotations

from abc import ABC
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Concatenate, Protocol, Self, cast, runtime_checkable

from flextype import flexdispatch
import numpy as np

from probly.calibrator import Calibrator
from probly.decider import Decider, categorical_from_mean, point_from_mean
from probly.evaluation.selective_prediction import evaluate_selective_prediction
from probly.metrics import (
    ScoringRule,
    brier_loss_per_instance,
    log_loss_per_instance,
    spherical_loss_per_instance,
    squared_error_per_instance,
    zero_one_loss_per_instance,
)
from probly.predictor import Predictor, predict
from probly.quantification import Notion, TotalUncertainty, scoring_rule_decomposition
from probly.representation.distribution import (
    CategoricalDistribution,
    DistributionSample,
    GaussianDistribution,
    GaussianDistributionSample,
)
from probly.representation.sample import Sample
from probly.representer import Representer

from .selectors._common import Selector, _check_per_instance, _to_float64_numpy

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from ndlike.array_like import WeakArrayLike

# The losses treated as scoring rules, which take one class index per instance.
_SCORING_RULES: tuple[ScoringRule, ...] = (
    log_loss_per_instance,
    brier_loss_per_instance,
    zero_one_loss_per_instance,
    spherical_loss_per_instance,
)


_CLASSIFIER_HINT = (
    "For a classifier, build the representer from a model with a predictor_type, e.g. "
    "representer(cast(model, predictor_type='logit_classifier'))."
)


def _is_scoring_rule(loss: object) -> bool:
    return any(loss is rule for rule in _SCORING_RULES)


def _is_regression(representation: object) -> bool:
    """Whether a representation holds point predictions or Gaussians, the type being all there is to tell it by."""
    if isinstance(representation, GaussianDistribution | GaussianDistributionSample):
        return True
    return isinstance(representation, Sample) and not isinstance(representation, DistributionSample)


@dataclass(frozen=True, slots=True)
class SelectivePrediction[D]:
    """Output of a selective predictor.

    Every field has one entry per instance, also where the predictor abstains; the mask picks the accepted ones, e.g.
    ``out.prediction[out.accepted]``.

    Attributes:
        prediction: The prediction to read off the decision: the most probable class of a categorical distribution, as
            its index or, for a model with ``classes_`` like those of scikit-learn, as its label. Labels are a NumPy
            array on every backend, so a mask on another device has to be moved to the CPU first. For any other
            decision, the decision itself.
        decision: The output of the decider, e.g. the mean class distribution or the mean prediction. This is
            what the loss receives.
        uncertainty: The uncertainty criterion per instance; higher means more uncertain.
        accepted: Boolean mask per instance, ``False`` where the predictor abstains.
    """

    prediction: Any
    decision: D
    uncertainty: WeakArrayLike
    accepted: WeakArrayLike

    @property
    def coverage(self) -> float:
        """Fraction of accepted predictions, or NaN for an empty batch.

        As a Python float, it cannot be used under ``jax.jit``; take the mean of :attr:`accepted` there.
        """
        accepted: Any = self.accepted
        num_instances = math.prod(accepted.shape)
        if num_instances == 0:
            return math.nan
        return float(accepted.sum()) / num_instances


@flexdispatch
def _prediction_from_decision(decision: object) -> Any:  # noqa: ANN401
    """What the user reads off a decision: the decision itself, or the class index of a categorical distribution."""
    return decision


@_prediction_from_decision.register(CategoricalDistribution)
def _(decision: CategoricalDistribution) -> Any:  # noqa: ANN401
    return cast("Any", decision.probabilities).argmax(-1)


@flexdispatch
def _concatenate(first: object, *rest: object) -> Any:  # noqa: ANN401
    """Join the results of consecutive batches along the instance axis, in the type of their backend."""
    return np.concatenate(cast("Any", (first, *rest)))


@flexdispatch
def _inference_context(value: object) -> AbstractContextManager[Any]:  # noqa: ARG001
    """Context in which to run a model, given the model or one of its inputs."""
    return nullcontext()


def _batches(
    args: tuple[Any, ...], kwargs: Mapping[str, Any], batch_size: int | None
) -> Iterator[tuple[tuple[Any, ...], Mapping[str, Any]]]:
    """Cut the inputs into consecutive batches; inputs that are not arrays over the instances stay whole."""
    if batch_size is None:
        yield args, kwargs
        return
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        msg = f"batch_size must be a positive integer or None, got {batch_size!r}."
        raise ValueError(msg)
    first = next(iter((*args, *kwargs.values())), None)
    shape = tuple(getattr(first, "shape", ()))
    if not shape:
        msg = f"batch_size needs the first input to be an array over the instances, got {type(first).__name__}."
        raise TypeError(msg)
    num_instances = shape[0]

    def cut(value: Any, rows: slice) -> Any:  # noqa: ANN401
        return value[rows] if tuple(getattr(value, "shape", ()))[:1] == (num_instances,) else value

    # An empty input still makes one batch, so that the result has the right type.
    for start in range(0, max(num_instances, 1), batch_size):
        rows = slice(start, start + batch_size)
        yield tuple(cut(value, rows) for value in args), {name: cut(value, rows) for name, value in kwargs.items()}


def _forward(
    predictor: SelectivePredictor[Any, Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    batch_size: int | None,
) -> tuple[Any, WeakArrayLike]:
    """Decision and criterion per instance, both from the same representation and computed batch by batch.

    Only the decisions and criteria are kept, not the representations, which are larger by the number of samples.
    """
    representer = predictor.representer
    model = getattr(representer, "predictor", None)
    members = model if isinstance(model, list | tuple) else ()
    decisions, criteria = [], []
    with ExitStack() as contexts:
        for value in (model, *members, *args, *kwargs.values()):
            contexts.enter_context(_inference_context(value))
        for batch_args, batch_kwargs in _batches(args, kwargs, batch_size):
            representation = representer.represent(*batch_args, **batch_kwargs)
            criteria.append(_criterion(predictor, representation))
            decisions.append(_decide(predictor, representation))
        if len(decisions) == 1:
            return decisions[0], criteria[0]
        return _concatenate(*decisions), _concatenate(*criteria)


def _classes(predictor: SelectivePredictor[Any, Any], decision: object) -> np.ndarray | None:
    """The labels behind the class indices of a categorical decision, or ``None`` if the model does not carry them.

    They are read from ``classes_``, as set by scikit-learn. A list of models has labels if all its members agree.
    """
    if not isinstance(decision, CategoricalDistribution):
        return None
    model = getattr(predictor.representer, "predictor", None)
    members = model if isinstance(model, list | tuple) else (model,)
    labels = [getattr(member, "classes_", None) for member in members]
    if not labels or any(label is None for label in labels):
        return None
    classes = np.asarray(labels[0])
    if any(not np.array_equal(classes, np.asarray(label)) for label in labels[1:]):
        msg = "The members of the ensemble were trained on different classes_, so their predictions do not align."
        raise ValueError(msg)
    # A custom decider may use classes of its own, which the labels of the model do not describe.
    return classes if classes.shape == (cast("Any", decision.probabilities).shape[-1],) else None


def _class_indices(classes: np.ndarray, y: Any) -> np.ndarray:  # noqa: ANN401
    """Map the labels a model was trained on to its class indices."""
    # Numeric labels may be tensors on any device.
    labels = _to_float64_numpy(y) if classes.dtype.kind in "biuf" else np.asarray(y)
    order = np.argsort(classes)
    indices = order[np.searchsorted(classes, labels, sorter=order).clip(0, len(classes) - 1)]
    unknown = classes[indices] != labels
    if unknown.any():
        msg = f"The labels contain values that are not in the classes_ of the model: {np.unique(labels[unknown])}."
        raise ValueError(msg)
    return indices


def _prediction(predictor: SelectivePredictor[Any, Any], decision: Any) -> Any:  # noqa: ANN401
    """What the user reads off the decision, see :attr:`SelectivePrediction.prediction`."""
    prediction = _prediction_from_decision(decision)
    classes = _classes(predictor, decision)
    return prediction if classes is None else classes[_to_float64_numpy(prediction).astype(np.intp)]


def _check_selector_calibrated(predictor: SelectivePredictor[Any, Any]) -> None:
    """Raise before the forward pass if a fitted selector has not been calibrated."""
    selector = predictor.selector
    if not getattr(selector, "is_calibrated", True):
        msg = f"{selector!r} is not calibrated. Call calibrate() first."
        raise ValueError(msg)


def _call_user(function: Callable[..., Any], label: str, *arguments: Any) -> Any:  # noqa: ANN401
    """Call a user function and note on an exception what the function received."""
    try:
        return function(*arguments)
    except Exception as error:
        types = ", ".join(type(a).__name__ for a in arguments)
        if label == "loss":
            note = f"loss receives the decision of the decider and the labels ({types})"
        else:
            note = f"{label} receives the representation ({types}), not the model output"
        error.add_note(f"selective_predictor: {note}.")
        raise


def _decide(predictor: SelectivePredictor[Any, Any], representation: Any) -> Any:  # noqa: ANN401
    decider = predictor.decider
    if decider is None:
        decider = point_from_mean if _is_regression(representation) else categorical_from_mean
    return _call_user(decider, "decider", representation)


def _task_loss(predictor: SelectivePredictor[Any, Any], decision: object) -> Callable[..., Any]:
    """The loss of the predictor, or the one that fits the decision if none is given."""
    if predictor.loss is not None:
        return predictor.loss
    if isinstance(decision, CategoricalDistribution):
        return zero_one_loss_per_instance
    if predictor.decider is None:
        return squared_error_per_instance
    # The decision of a custom decider may be anything, e.g. class indices, for which the squared error is wrong.
    msg = (
        f"No loss can be chosen for the {type(decision).__name__} that the custom decider returns. Pass loss, e.g. "
        "squared_error_per_instance for regression or a function of (decision, y)."
    )
    raise TypeError(msg)


def _losses(predictor: SelectivePredictor[Any, Any], decision: Any, y: Any) -> np.ndarray:  # noqa: ANN401
    """Task loss of the decision for the true label, per instance."""
    loss = _task_loss(predictor, decision)
    if not _is_scoring_rule(loss):
        try:
            values = _to_float64_numpy(_call_user(loss, "loss", decision, y))
        except ValueError as error:
            if loss is squared_error_per_instance and predictor.loss is None:
                error.add_note(
                    "The model was taken for a regression model because its representation holds no class "
                    f"distributions. {_CLASSIFIER_HINT}"
                )
            raise
    else:
        if not isinstance(decision, CategoricalDistribution):
            msg = (
                f"A scoring rule needs a categorical decision, got {type(decision).__name__}. "
                "Leave loss out for regression, or pass a function of (decision, y)."
            )
            raise TypeError(msg)
        classes = _classes(predictor, decision)
        if classes is not None:
            y = _class_indices(classes, y)
        _check_labels(decision, y)
        values = _to_float64_numpy(_call_user(loss, "loss", decision, y))
    if values.ndim != 1:
        msg = f"loss must return one value per instance, got shape {values.shape}."
        raise ValueError(msg)
    return values


def _check_labels(decision: CategoricalDistribution, y: WeakArrayLike) -> None:
    """Check that the labels are one class index per instance, before a scoring rule picks the losses."""
    probabilities = _to_float64_numpy(decision.probabilities)
    num_instances, num_classes = probabilities.shape[0], probabilities.shape[-1]
    labels = _to_float64_numpy(y)
    if labels.ndim != 1 or labels.shape[0] != num_instances:
        msg = (
            "The labels must be a one-dimensional array with one class index per instance, got shape "
            f"{labels.shape} for {num_instances} instances."
        )
        raise ValueError(msg)
    if not (np.isfinite(labels).all() and (labels == np.round(labels)).all()):
        msg = "The labels must be integer class indices."
        raise ValueError(msg)
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        msg = f"The labels must be in [0, {num_classes}), got values in [{labels.min()}, {labels.max()}]."
        raise ValueError(msg)


def _criterion(predictor: SelectivePredictor[Any, Any], representation: Any) -> WeakArrayLike:  # noqa: ANN401
    notion = predictor.notion
    if not isinstance(notion, type):
        criterion = _call_user(notion, "notion", representation)
    else:
        criterion = _named_criterion(predictor, cast("type[Notion]", notion), representation)
    try:
        return _check_per_instance(criterion, "The criterion")
    except ValueError as error:
        error.add_note(
            f"{_CLASSIFIER_HINT} A notion given as a function has to reduce several regression outputs to one value, "
            "e.g. lambda s: s.sample_var().sum(-1); a notion given by name does."
        )
        raise


def _named_criterion(
    predictor: SelectivePredictor[Any, Any],
    notion: type[Notion],
    representation: Any,  # noqa: ANN401
) -> WeakArrayLike:
    loss = _decomposition_loss(predictor, representation)
    decomposition = scoring_rule_decomposition(representation, loss)
    try:
        criterion = cast("Any", decomposition[notion])
    except KeyError:
        available = ", ".join(component.__name__ for component in decomposition.components)
        msg = (
            f"{type(representation).__name__} has no {notion.__name__} in its decomposition, only: {available}. "
            "Pass a different notion."
        )
        raise KeyError(msg) from None
    if loss is squared_error_per_instance and criterion.ndim > 1:
        # The variances of several outputs add up, as their squared errors do.
        return criterion.sum(axis=tuple(range(1, criterion.ndim)))
    return criterion


def _decomposition_loss(predictor: SelectivePredictor[Any, Any], representation: object) -> ScoringRule:
    """The loss that induces the decomposition: the given one if it is built in, else the one for the representation.

    The decision does not matter, as a custom decider may turn a class distribution into anything.
    """
    loss = predictor.loss
    if loss is not None and (_is_scoring_rule(loss) or loss is squared_error_per_instance):
        return loss
    return squared_error_per_instance if _is_regression(representation) else zero_one_loss_per_instance


@runtime_checkable  # ty:ignore[conflicting-metaclass]
class SelectivePredictor[**In, D](
    Predictor[In, SelectivePrediction[D]],
    Calibrator[Concatenate[Any, In], Any],
    Protocol,
):
    """Predictor that predicts or abstains per instance, built by :func:`selective_predictor`.

    Anything registered with ``SelectivePredictor.register`` that has these attributes predicts through the
    selective prediction pipeline of :func:`~probly.predictor.predict`.

    Attributes:
        selector: The selection rule, or ``None``. Its ``threshold`` and ``bound`` show its state.
        representer: The :class:`~probly.representer.Representer` that maps the inputs to the representation.
        notion: The notion class or the function that gives the criterion, from the selector if there is one.
        loss: The task loss: a scoring rule, a function, or ``None`` to choose it by the decision.
        decider: The :class:`~probly.decider.Decider` mapping a representation to the decision, or ``None`` to choose
            it by the representation.
    """

    selector: Selector | None
    representer: Representer[Any, In, Any, Any]
    loss: ScoringRule | None
    decider: Decider[Any, Any] | None

    @property
    def notion(self) -> type[Notion] | Callable[[Any], Any]:
        """The notion class or the function that gives the criterion."""
        ...

    def calibrate(self, y_calib: Any, *calib_args: In.args, **calib_kwargs: In.kwargs) -> Self:  # noqa: ANN401
        """Fit the selector on calibration data."""
        ...


@SelectivePredictor.register
class _SelectivePredictorBase[**In](ABC):
    """Selective predictor wrapping a representer, see :func:`selective_predictor`."""

    selector: Selector | None
    representer: Representer[Any, In, Any, Any]
    loss: ScoringRule | None
    decider: Decider[Any, Any] | None

    def __init__(
        self,
        base: Representer[Any, In, Any, Any],
        *,
        selector: Selector | None = None,
        loss: ScoringRule | None = None,
        decider: Decider[Any, Any] | None = None,
    ) -> None:
        super().__init__()
        if selector is not None and not isinstance(selector, Selector):
            msg = f"selector must be a Selector or None, got {type(selector).__name__}. Build one with selector(...)."
            raise TypeError(msg)
        if not isinstance(base, Representer):
            msg = (
                f"base must be a Representer, got {type(base).__name__}. Build one with "
                "probly.representer.representer(model, ...); cast a plain classifier first with "
                "probly.method.cast(model, predictor_type=...)."
            )
            raise TypeError(msg)
        if loss is not None and not callable(loss):
            msg = f"loss must be a scoring rule, a function, or None, got {type(loss).__name__}."
            raise TypeError(msg)
        self.selector = selector
        self.representer = base
        self.loss = loss
        self.decider = decider

    @property
    def notion(self) -> type[Notion] | Callable[[Any], Any]:
        """The notion of the selector, or the total uncertainty if there is no selector."""
        return TotalUncertainty if self.selector is None else self.selector.notion

    def predict(self, *args: Any, batch_size: int | None = None, **kwargs: Any) -> SelectivePrediction[Any]:  # noqa: ANN401
        """Predict and decide per instance whether to abstain, as :func:`~probly.predictor.predict` does.

        Args:
            *args: Inputs of the representer.
            batch_size: The number of instances to run at a time, to bound the memory, or ``None`` for all at once.
                Every array with as many rows as the first input is cut into batches, other inputs are passed whole.
                Reserved, so not passed on to the representer.
            **kwargs: Keyword arguments of the representer.

        Returns:
            The prediction, decision, criterion and acceptance mask per instance.

        Raises:
            TypeError: If there is no selector, or ``batch_size`` is given and the first input is not an array.
            KeyError: If the decomposition lacks the component named by ``notion``.
            NotImplementedError: If ``notion`` is a name and the scoring rule does not apply to the representation.
            ValueError: If the selector is not calibrated, the criterion is not one-dimensional, or ``batch_size`` is
                not a positive integer.
        """
        return predict(cast("Any", self), *args, batch_size=batch_size, **kwargs)

    def calibrate(
        self,
        y_calib: Any,  # noqa: ANN401
        *calib_args: Any,  # noqa: ANN401
        batch_size: int | None = None,
        **calib_kwargs: Any,  # noqa: ANN401
    ) -> Self:
        """Fit the selector on calibration data, with the criterion computed as in :meth:`predict`.

        The labels come first, as for the other calibrators of probly.

        Args:
            y_calib: ``None`` for a selector that takes no losses, e.g. ``selector(coverage=...)``. For one that does,
                e.g. ``selector(risk=..., delta=...)``, the labels to compute the losses of the decisions: one class
                index per instance for a scoring rule, or one label out of ``classes_`` if the model has them, the
                targets for the squared error, and anything the function accepts for a function loss, which gets the
                labels unchanged.
            *calib_args: Inputs of the representer, as in :meth:`predict`.
            batch_size: The number of instances to run at a time, as in :meth:`predict`.
            **calib_kwargs: Keyword arguments of the representer, as in :meth:`predict`.

        Returns:
            The selective predictor itself.

        Raises:
            TypeError: If there is no selector to fit (none or a fixed threshold) or no input of the representer, if
                the labels do not fit the selector, if a scoring rule meets a decision that is not categorical, or if
                no loss can be chosen for the decision of a custom decider.
            ValueError: If the criterion or the labels are invalid, or the losses are not binary for the risk rule.
            NotImplementedError: If a scoring rule does not apply to the representation.
        """
        selector = self.selector
        if selector is None:
            msg = "There is no selector to calibrate. Pass selector=selector(...) with coverage, or risk and delta."
            raise TypeError(msg)
        calibrate = getattr(selector, "calibrate", None)
        if not callable(calibrate):
            msg = f"{selector!r} is not fitted on data, so there is nothing to calibrate."
            raise TypeError(msg)
        if not calib_args and not calib_kwargs:
            msg = (
                "No input of the representer was given. Pass the labels first and then the inputs, e.g. "
                "calibrate(y_calib, x_calib), with y_calib=None for the coverage rule."
            )
            raise TypeError(msg)
        if selector.takes_losses and y_calib is None:
            msg = (
                f"{selector!r} needs the labels of the calibration instances. "
                "Pass them first: calibrate(y_calib, x_calib)."
            )
            raise TypeError(msg)
        if not selector.takes_losses and y_calib is not None:
            msg = f"{selector!r} takes no labels. Pass None instead: calibrate(None, x_calib)."
            raise TypeError(msg)
        decision, uncertainty = _forward(cast("Any", self), calib_args, calib_kwargs, batch_size)
        if y_calib is None:
            calibrate(uncertainty)
        else:
            calibrate(uncertainty, _losses(cast("Any", self), decision, y_calib))
        return self

    def evaluate(
        self,
        y: Any,  # noqa: ANN401
        *args: Any,  # noqa: ANN401
        metrics: str | list[str] | None = None,
        batch_size: int | None = None,
        prediction: SelectivePrediction[Any] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, float]:
        """Evaluate the criterion, and the selector if there is one, on labeled data in one forward pass.

        The metrics of :func:`~probly.evaluation.selective_prediction.evaluate_selective_prediction` are computed from
        the losses of the decisions and the criterion, with NaN mapped to ``+inf`` as the selectors reject it. A
        selector adds ``"selected:coverage"``, the fraction of accepted instances, and ``"selected:risk"``, their mean
        loss (NaN if none is accepted).

        Pass either the inputs or a ``prediction`` that :meth:`predict` returned for the instances of ``y``. The latter
        evaluates exactly that result without running the model, which matters for models that sample, such as MC
        dropout.

        Args:
            y: The labels, as in :meth:`calibrate`.
            *args: Inputs of the representer, as in :meth:`predict`.
            metrics: The metrics of ``evaluate_selective_prediction``; reserved, so not passed on to the representer.
            batch_size: The number of instances to run at a time, as in :meth:`predict`.
            prediction: A result of :meth:`predict` to evaluate instead of inputs; reserved like ``metrics``.
            **kwargs: Keyword arguments of the representer, as in :meth:`predict`.

        Returns:
            A dictionary of floats.

        Raises:
            TypeError: If not exactly one of inputs and ``prediction`` is given, or no loss can be chosen for the
                decision of a custom decider.
            ValueError: If a fitted selector is not calibrated and has to select, or the criterion or losses are
                invalid. Unlike :meth:`predict`, the metrics need a criterion without ``-inf`` and finite losses,
                which e.g. :func:`~probly.metrics.log_loss_per_instance` breaks if the probability of the label
                underflows in float32.
        """
        if prediction is not None:
            if args or kwargs:
                msg = "Pass either inputs, evaluate(y, x), or a prediction, evaluate(y, prediction=out), not both."
                raise TypeError(msg)
            if not isinstance(prediction, SelectivePrediction):
                msg = f"prediction must be a SelectivePrediction from predict, got {type(prediction).__name__}."
                raise TypeError(msg)
            decision, native_criterion, accepted = prediction.decision, prediction.uncertainty, prediction.accepted
        else:
            if not args and not kwargs:
                msg = (
                    "No input of the representer was given. Pass the labels first and then the inputs, e.g. "
                    "evaluate(y, x), or a result of predict, evaluate(y, prediction=out)."
                )
                raise TypeError(msg)
            _check_selector_calibrated(cast("Any", self))
            decision, native_criterion = _forward(cast("Any", self), args, kwargs, batch_size)
            # Select on the native criterion, as predict does, so that float32 is compared in float32 on both paths.
            accepted = None if self.selector is None else self.selector.select(native_criterion)
        criterion = _to_float64_numpy(native_criterion)
        losses = _losses(cast("Any", self), decision, y)
        if criterion.shape != losses.shape:
            msg = f"criterion and losses must have the same shape, got {criterion.shape} and {losses.shape}."
            raise ValueError(msg)
        result = evaluate_selective_prediction(np.where(np.isnan(criterion), np.inf, criterion), losses, metrics)
        if accepted is not None:
            mask = _to_float64_numpy(accepted) > 0
            result["selected:coverage"] = float(mask.mean()) if mask.size else math.nan
            result["selected:risk"] = float(losses[mask].mean()) if mask.any() else math.nan
        return result


@predict.register(SelectivePredictor)
def predict_selective_prediction[**In](
    predictor: SelectivePredictor[In, Any],
    *args: Any,  # noqa: ANN401
    batch_size: int | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> SelectivePrediction[Any]:
    """Predict and decide per instance whether to abstain; the arguments except ``batch_size`` go to the representer."""
    selector = predictor.selector
    if selector is None:
        msg = "No selector to select with. Pass selector=selector(...), or use evaluate."
        raise TypeError(msg)
    _check_selector_calibrated(predictor)
    decision, uncertainty = _forward(predictor, args, kwargs, batch_size)
    return SelectivePrediction(
        prediction=_prediction(predictor, decision),
        decision=decision,
        uncertainty=uncertainty,
        accepted=selector.select(uncertainty),
    )


@SelectivePredictor.register_factory
def selective_predictor[**In](
    base: Representer[Any, In, Any, Any],
    *,
    selector: Selector | None = None,
    loss: ScoringRule | None = None,
    decider: Decider[Any, Any] | None = None,
) -> SelectivePredictor[In, Any]:
    r"""Selective predictor that predicts or abstains based on an uncertainty criterion.

    The selection rule is a :class:`~probly.selective_prediction.selectors.Selector` built with
    :func:`~probly.selective_prediction.selector`; rules fitted on data are fitted with ``calibrate``. Without a
    selector, predicting raises and ``evaluate`` reports only the ranking metrics of the total uncertainty.

    The representer is built with :func:`~probly.representer.representer` from a model probly can represent, e.g. an
    ensemble, an MC-dropout model, an evidential model, an object with ``predict_proba``, or a plain classifier declared
    with :func:`~probly.method.cast`; options such as ``num_samples`` are set on it, e.g.
    ``representer(model, num_samples=100)``. The criterion and the decision come from the same representation. For
    other models, apply a :func:`~probly.selective_prediction.selector` to a criterion computed by hand.

    The criterion is the component of the uncertainty decomposition selected by the notion of the selector, e.g.
    ``selector(coverage=0.9, notion="epistemic")``: the total uncertainty by
    default, recommended for selective prediction :cite:`hofmanAdjustingMeasures2025`, or its aleatoric or epistemic
    part; the epistemic part suits the rejection of out-of-distribution instances. For samples of categorical
    distributions, the task loss, by default the zero-one loss, induces the decomposition, see
    :func:`~probly.quantification.decomposition.scoring_rule.scoring_rule_decomposition`. With ``theta_bar``
    the mean prediction, the default zero-one loss gives the total ``1 - max_k theta_bar_k``, the model's own
    probability that the default decision is wrong, the aleatoric part ``E[1 - max_k theta_k]``, and the epistemic
    part, their difference; the log loss gives the entropy and the Brier loss the Gini decomposition. Other
    representations:

    - a single categorical distribution: the expected loss of the best prediction, a total uncertainty only;
    - Dirichlet distributions: the zero-one decomposition; other scoring rules raise a ``NotImplementedError``;
    - any other representation, e.g. a credal set, DUQ or DDU: a named notion raises a
      ``NotImplementedError``; pass the notion as a function instead, e.g.
      ``selector(..., notion=lambda r: quantify(r).epistemic)`` with :func:`~probly.quantification.quantify`.

    A decomposition that a method registers with ``quantify`` for its own representation (DARE, SNGP,
    heteroscedastic networks, the vacuity of evidential models) is used the same way.

    Regression models need no extra arguments: for a representation that holds point predictions or Gaussians, the
    decision is the mean prediction, the loss the squared error, and the criterion the variance, summed over several
    outputs:

    - a sample of point predictions, e.g. of an ensemble or MC dropout: the variance across the members, which is both
      the epistemic and the total uncertainty;
    - a sample of Gaussians: the total variance with its aleatoric and epistemic part;
    - a single Gaussian, e.g. of a Gaussian process: its variance, a total uncertainty only.

    The risk rule needs losses of 0 or 1, so regression has to pass such a ``loss``, e.g.
    ``lambda d, y: abs(d - y) > tolerance``. A classifier without a ``predictor_type`` looks like a regression model
    with one output per class, as only the type of the representation tells them apart. The coverage rule would then
    use the variance of its raw outputs without an error, so declare classifiers with :func:`~probly.method.cast` or
    the ``predictor_type`` of the method. The same holds for a Gaussian over the logits of a classifier, which needs
    ``decider=categorical_from_mean`` and a function notion.

    ``predict``, ``calibrate`` and ``evaluate`` take a ``batch_size`` for data that does not fit into memory at once.
    PyTorch models run under ``torch.no_grad()``; their training or evaluation mode stays as it is, so call ``eval()``
    first unless the method samples in training mode. Models with ``classes_``, like those of scikit-learn, predict and
    are evaluated on their original labels. To select on representations computed beforehand, pass the representer of
    the identity, ``representer(cast(lambda r: r, predictor_type=RepresentationPredictor))``.

    Args:
        base: The :class:`~probly.representer.Representer` that maps the inputs to the representation, built with
            :func:`~probly.representer.representer`.
        selector: The selection rule, built with :func:`~probly.selective_prediction.selector`, or ``None``.
            ``calibrate`` fits it in place, so predictors sharing a selector share its state.
        loss: The task loss: a scoring rule of :mod:`probly.metrics` for class labels, e.g.
            :func:`~probly.metrics.log_loss_per_instance`, :func:`~probly.metrics.squared_error_per_instance`, or any
            other function ``loss(decision, y)`` returning one loss per instance. By default, the zero-one loss for a
            categorical decision and otherwise the squared error, which is not assumed for a custom ``decider``: its
            decision needs an explicit loss if it is not categorical. The scoring rules and the squared error also
            induce the decomposition; for any other function, the default loss of the representation does.
        decider: A :class:`~probly.decider.Decider` mapping the representation to the decision. By default,
            :func:`~probly.decider.point_from_mean` for a representation of point predictions or Gaussians, and
            otherwise :func:`~probly.decider.categorical_from_mean`.

    Returns:
        The selective predictor, with ``predict``, ``calibrate`` and ``evaluate``.

    Raises:
        TypeError: If ``selector`` is not a :class:`~probly.selective_prediction.selectors.Selector` or ``None``,
            ``base`` is not a :class:`~probly.representer.Representer`, or ``loss`` is not callable.
    """
    return _SelectivePredictorBase(
        base,
        selector=selector,
        loss=loss,
        decider=decider,
    )


__all__ = ["SelectivePrediction", "SelectivePredictor", "selective_predictor"]
