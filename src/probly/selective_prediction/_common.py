"""The selective predictor: predict where the model is certain, abstain where it is not."""

from __future__ import annotations

from abc import ABC
import copy
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Concatenate, Literal, Protocol, Self, cast, runtime_checkable
import warnings

from flextype import flexdispatch
import numpy as np

from probly.calibrator._common import Calibrator
from probly.decider import categorical_from_mean, point_from_mean
from probly.evaluation.selective_prediction import evaluate_selective_prediction
from probly.metrics import squared_error_per_instance, zero_one_loss_per_instance
from probly.predictor import Predictor, predict
from probly.quantification import notion_registry, scoring_rule_decomposition
from probly.quantification.decomposition.scoring_rule import CATEGORICAL_SCORING_RULES
from probly.representation.distribution import (
    CategoricalDistribution,
    DistributionSample,
    GaussianDistribution,
    GaussianDistributionSample,
)
from probly.representation.sample import Sample
from probly.representer import Representer, representer
from probly.transformation.transformation import predictor_transformation

from .selectors import Selector, ThresholdSelector, selector as build_selector

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from probly.decider import Decider
    from probly.metrics import ScoringRule

type CriterionName = Literal["total", "aleatoric", "epistemic"]
type RiskMethod = Literal["learn_then_test", "sgr"]

_CRITERION_NAMES: tuple[CriterionName, ...] = ("total", "aleatoric", "epistemic")
_NAMED_LOSSES: tuple[Any, ...] = (*CATEGORICAL_SCORING_RULES, squared_error_per_instance)
_DEFAULT_METRICS = ("aurc", "augrc")
_OWN_KEYWORDS = "criterion, coverage, risk, delta, threshold, selector, method, loss and decider"


@dataclass(frozen=True, slots=True)
class SelectivePrediction[D]:
    """Output of a selective predictor.

    Every field has one entry per instance, also where the predictor abstains. Apply the mask to keep the
    accepted ones::

        out = sp.predict(x)
        out.prediction[out.accepted]  # the predictions the model stands behind
        x[~out.accepted]  # the inputs to hand to a person or a fallback model

    Attributes:
        prediction: The prediction to read: the class label for a classifier (the index of the most probable
            class, or the original label for a scikit-learn classifier), the predicted value for a regressor.
            With a custom ``decider`` whose result is not a categorical distribution it is that result.
        decision: The output of the decider that ``prediction`` was read from, for example the mean class
            distribution.
        uncertainty: The uncertainty criterion, of shape ``(n,)``. Higher means more uncertain.
        accepted: Boolean mask of shape ``(n,)``, ``False`` where the predictor abstains.
    """

    prediction: Any
    decision: D
    uncertainty: Any
    accepted: Any

    @property
    def coverage(self) -> float:
        """The fraction of accepted predictions, or NaN for an empty batch."""
        num_instances = math.prod(self.accepted.shape)
        if num_instances == 0:
            return math.nan
        return float(self.accepted.sum()) / num_instances


@runtime_checkable  # ty:ignore[conflicting-metaclass]
class SelectivePredictor[**In, D](
    Predictor[In, SelectivePrediction[D]],
    Calibrator[Concatenate[object, In], SelectivePrediction[D]],
    Protocol,
):
    """A predictor that abstains where its uncertainty is too high, built by :func:`selective_predictor`."""

    predictor: Any

    def predict(self, *args: In.args, **kwargs: In.kwargs) -> SelectivePrediction[D]:
        """Predict and decide for every instance whether to abstain."""
        ...

    def calibrate(self, y_calib: object, *calib_args: In.args, **calib_kwargs: In.kwargs) -> Self:
        """Fit the threshold of the rule on held-out calibration data."""
        ...

    def evaluate(self, y: object, *args: In.args, **kwargs: In.kwargs) -> dict[str, float]:
        """Evaluate the criterion and the fitted rule on labeled data."""
        ...


# -- defaults and backend helpers, dispatched on the type they work on


@flexdispatch
def _default_decider(representation: object) -> Decider[Any, Any]:  # noqa: ARG001
    """The decider used if none is given: the mean class distribution, or the mean value for regression."""
    return categorical_from_mean


@_default_decider.register(DistributionSample)
def _(_: DistributionSample) -> Decider[Any, Any]:
    return categorical_from_mean


@_default_decider.register(Sample)
def _(_: Sample) -> Decider[Any, Any]:
    return point_from_mean


@_default_decider.register(GaussianDistribution)
def _(_: GaussianDistribution) -> Decider[Any, Any]:
    return point_from_mean


@_default_decider.register(GaussianDistributionSample)
def _(_: GaussianDistributionSample) -> Decider[Any, Any]:
    return point_from_mean


@flexdispatch
def _default_loss(decision: object) -> ScoringRule:  # noqa: ARG001
    """The task loss used if none is given: zero-one for a class distribution, else the squared error."""
    return squared_error_per_instance


@_default_loss.register(CategoricalDistribution)
def _(_: CategoricalDistribution) -> ScoringRule:
    return zero_one_loss_per_instance


@flexdispatch
def _prediction_from_decision(decision: object) -> Any:  # noqa: ANN401
    """What the user reads off a decision: the decision itself, or the class index of a class distribution."""
    return decision


@_prediction_from_decision.register(CategoricalDistribution)
def _(decision: CategoricalDistribution) -> Any:  # noqa: ANN401
    return cast("Any", decision.probabilities).argmax(-1)


@flexdispatch
def _to_numpy(values: object) -> np.ndarray:
    """Copy per-instance values of any backend into a float64 NumPy array."""
    return np.asarray(values, dtype=np.float64)


@flexdispatch
def _concatenate(first: object, *rest: object) -> Any:  # noqa: ANN401
    """Join the results of consecutive batches along the instance axis, in the type of the backend."""
    return np.concatenate(cast("Any", (first, *rest)))


def _batches(
    args: tuple[Any, ...], kwargs: Mapping[str, Any], batch_size: int | None
) -> Iterator[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Cut the inputs into consecutive batches; inputs that are not arrays over the instances stay whole."""
    if batch_size is None:
        yield args, dict(kwargs)
        return
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        msg = f"batch_size must be a positive integer or None, got {batch_size!r}."
        raise ValueError(msg)
    first = next(iter((*args, *kwargs.values())))
    shape = tuple(getattr(first, "shape", ()))
    if not shape:
        msg = f"batch_size needs the first model input to be an array over the instances, got {type(first).__name__}."
        raise TypeError(msg)
    num_instances = shape[0]

    def cut(value: Any, rows: slice) -> Any:  # noqa: ANN401
        return value[rows] if tuple(getattr(value, "shape", ()))[:1] == (num_instances,) else value

    for start in range(0, max(num_instances, 1), batch_size):
        rows = slice(start, start + batch_size)
        yield tuple(cut(value, rows) for value in args), {name: cut(value, rows) for name, value in kwargs.items()}


# -- checking the arguments


def _name(function: object) -> str:
    """The name of a criterion, decider or loss for messages."""
    return function if isinstance(function, str) else getattr(function, "__name__", type(function).__name__)


def _check_criterion(criterion: object) -> None:
    """Check that the criterion is one of the three names or a function."""
    if isinstance(criterion, str):
        if criterion not in _CRITERION_NAMES:
            msg = (
                f"criterion must be 'total', 'aleatoric' or 'epistemic', or a function of the representation such "
                f"as probly.quantification.mutual_information; got {criterion!r}."
            )
            raise ValueError(msg)
    elif isinstance(criterion, type) or not callable(criterion):
        msg = (
            "criterion must be 'total', 'aleatoric' or 'epistemic', or a function mapping the representation to "
            f"one uncertainty value per instance; got {criterion!r}."
        )
        raise TypeError(msg)


def _resolve_selector(
    rule: Selector | None, shorthand: Mapping[str, object], other_keywords: Iterable[str]
) -> Selector:
    """Build the selector from the rule keywords, or copy the one that was passed."""
    if rule is None:
        try:
            return build_selector(**cast("Any", shorthand))
        except TypeError as error:
            others = ", ".join(sorted(other_keywords))
            if others:
                error.add_note(f"The other keywords ({others}) are passed on to probly.representer.representer.")
            raise
    if not isinstance(rule, Selector):
        msg = f"selector must be a Selector, got {type(rule).__name__}. Build one with selector(...)."
        raise TypeError(msg)
    if any(value is not None for value in shorthand.values()):
        msg = "Pass either selector=... or one of coverage=..., risk=... with delta=..., threshold=..., not both."
        raise TypeError(msg)
    # A copy, so that calibrating this predictor does not change the selector of another one.
    return copy.deepcopy(rule)


def _resolve_representer(predictor: object, representer_kwargs: Mapping[str, Any]) -> Representer[Any, Any, Any, Any]:
    """Wrap the predictor in its representer, unless it already is one."""
    if isinstance(predictor, Representer):
        if representer_kwargs:
            msg = (
                f"Unexpected keywords: {', '.join(sorted(representer_kwargs))}. A ready Representer takes no "
                f"representer options; set them where it is built. The keywords of the selective predictor are "
                f"{_OWN_KEYWORDS}."
            )
            raise TypeError(msg)
        return predictor
    try:
        return representer(cast("Any", predictor), **representer_kwargs)
    except TypeError as error:
        error.add_note(
            f"The selective predictor passes every keyword other than {_OWN_KEYWORDS} on to "
            "probly.representer.representer. Sampling methods such as MC dropout need num_samples; models "
            "that do not sample, such as ensembles, forests and plain classifiers, take none."
        )
        raise
    except NotImplementedError as error:
        error.add_note(
            "probly cannot represent this model, because it does not know what the model returns. Declare it "
            "with probly.method.cast: for a classifier that returns logits, cast(model, "
            "predictor_type='logit_classifier'); for a regressor that returns a mean and a variance, "
            "cast(model, predictor_type='gaussian_distribution_predictor'). A regressor that returns only a "
            "point prediction has no uncertainty of its own: pass an ensemble, for example a list of fitted "
            "regressors. A scikit-learn classifier needs predict_proba, for example SVC(probability=True)."
        )
        raise


# -- the selective predictor


@SelectivePredictor.register
class _SelectivePredictorBase[**In, D](ABC):
    """Backend-free logic of the selective predictor; see :func:`selective_predictor` for the arguments.

    The constructor arguments are kept unchanged as attributes of the same name, the options of the representer
    as one dictionary ``representer_kwargs``.

    Attributes:
        predictor: The wrapped model.
        representer_: The :class:`~probly.representer.Representer` that maps inputs to the uncertainty
            representation.
        selector_: The :class:`~probly.selective_prediction.selectors.Selector` that accepts or rejects.
    """

    predictor: Any
    representer_: Representer[Any, In, Any, Any]
    selector_: Selector

    def __init__(
        self,
        predictor: object,
        *,
        criterion: CriterionName | Callable[[Any], Any],
        coverage: float | None = None,
        risk: float | None = None,
        delta: float | None = None,
        threshold: float | None = None,
        selector: Selector | None = None,
        method: RiskMethod | None = None,
        loss: ScoringRule | None = None,
        decider: Decider[Any, D] | None = None,
        representer_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the selective predictor, see :func:`selective_predictor`."""
        super().__init__()
        self.predictor = predictor
        self.criterion = criterion
        self.coverage = coverage
        self.risk = risk
        self.delta = delta
        self.threshold = threshold
        self.selector = selector
        self.method = method
        self.loss = loss
        self.decider = decider
        self.representer_kwargs = representer_kwargs
        self._build()

    def _build(self) -> None:
        """Check the arguments and build the selector and the representer from them."""
        _check_criterion(self.criterion)
        for name in ("loss", "decider"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                msg = f"{name} must be a function or None, got {type(value).__name__}."
                raise TypeError(msg)
        representer_kwargs = dict(self.representer_kwargs or {})
        shorthand = {name: getattr(self, name) for name in ("coverage", "risk", "delta", "threshold", "method")}
        self.selector_ = _resolve_selector(self.selector, shorthand, representer_kwargs)
        self.representer_ = _resolve_representer(self.predictor, representer_kwargs)

    @property
    def threshold_(self) -> float | None:
        """The fixed or fitted threshold on the uncertainty, or ``None`` before calibration."""
        return self.selector_.threshold

    @property
    def is_calibrated(self) -> bool:
        """Whether the rule has a threshold, so that :meth:`predict` can run."""
        return self.selector_.is_calibrated

    # -- one pass through the model

    def _uncertainty(self, representation: object, loss: ScoringRule) -> Any:  # noqa: ANN401
        """Compute the uncertainty criterion, one value per instance."""
        criterion = self.criterion
        kind = type(representation).__name__
        if isinstance(criterion, str):
            decomposition = None
            # A name is only defined for the built-in losses: another loss gets no silent stand-in.
            if any(loss is rule for rule in _NAMED_LOSSES):
                try:
                    decomposition = scoring_rule_decomposition(representation, loss)
                except NotImplementedError:
                    decomposition = None
            if decomposition is None:
                msg = (
                    f"There is no named uncertainty for a {kind} under the loss {_name(loss)}, so "
                    f"criterion={criterion!r} has no meaning here. Pass criterion as a function of the "
                    "representation, for example criterion=probly.quantification.mutual_information or "
                    "criterion=lambda representation: ... with one value per instance."
                )
                raise NotImplementedError(msg)
            notions = {name: notion_registry[name] for name in _CRITERION_NAMES}
            try:
                uncertainty = cast("Any", decomposition[notions[cast("CriterionName", criterion)]])
            except KeyError:
                available = [repr(name) for name, notion in notions.items() if notion in decomposition.components]
                msg = (
                    f"A {kind} has no {criterion} uncertainty, only {', '.join(available)}. Pass one of these "
                    "as criterion, or use a method whose representation separates aleatoric from epistemic "
                    "uncertainty, such as an ensemble."
                )
                raise KeyError(msg) from None
            if getattr(uncertainty, "ndim", 1) > 1 and loss is squared_error_per_instance:
                # Several regression outputs: their variances add up, as their squared errors do.
                uncertainty = uncertainty.reshape(uncertainty.shape[0], -1).sum(-1)
        else:
            try:
                uncertainty = criterion(representation)
            except Exception as error:
                error.add_note(f"selective predictor: the criterion function received a {kind}.")
                raise
        ndim = getattr(uncertainty, "ndim", None)
        if ndim is None:
            msg = f"The criterion must give an array with one value per instance, got {type(uncertainty).__name__}."
            raise TypeError(msg)
        if ndim != 1:
            msg = (
                f"The criterion must give one value per instance, got shape {tuple(uncertainty.shape)} for a "
                f"{kind}. Pass criterion as a function that reduces it."
            )
            raise ValueError(msg)
        return uncertainty

    def _forward_batch(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[D, Any]:
        """Run the model once and derive the decision and the uncertainty from the same representation."""
        representation = self.representer_.represent(*args, **kwargs)
        decider = self.decider or _default_decider(representation)
        try:
            decision = decider(representation)
        except Exception as error:
            error.add_note(
                f"selective predictor: the decider {_name(decider)!r} failed on a "
                f"{type(representation).__name__}. Pass a decider=... that fits this representation."
            )
            raise
        return decision, self._uncertainty(representation, self.loss or _default_loss(decision))

    def _forward(self, args: tuple[Any, ...], kwargs: Mapping[str, Any], batch_size: int | None) -> tuple[D, Any]:
        """The decision and the uncertainty of every instance, computed batch by batch."""
        if not args and not kwargs:
            msg = "No model input was given. Labels come first and inputs after, for example calibrate(y, x)."
            raise TypeError(msg)
        results = [self._forward_batch(*batch) for batch in _batches(args, kwargs, batch_size)]
        if len(results) == 1:
            return results[0]
        decisions, uncertainties = zip(*results, strict=True)
        return _concatenate(*decisions), _concatenate(*uncertainties)

    def _prediction(self, decision: D) -> Any:  # noqa: ANN401
        """What the user reads off the decision, see :attr:`SelectivePrediction.prediction`."""
        prediction = _prediction_from_decision(decision)
        classes = self._classes(decision)
        return prediction if classes is None else classes[_to_numpy(prediction).astype(np.intp)]

    def _classes(self, decision: object) -> np.ndarray | None:
        """The labels behind the class indices, for models that carry them as ``classes_`` like scikit-learn's.

        A list of models has labels if all its members agree on them.
        """
        if not isinstance(decision, CategoricalDistribution):
            return None
        members = self.predictor if isinstance(self.predictor, list | tuple) else [self.predictor]
        labels = [getattr(member, "classes_", None) for member in members]
        if not labels or any(label is None for label in labels):
            return None
        classes = np.asarray(labels[0])
        if any(not np.array_equal(classes, np.asarray(label)) for label in labels[1:]):
            msg = "The members of the ensemble were trained on different classes_, so their predictions do not align."
            raise ValueError(msg)
        return classes

    def _losses(self, decision: D, y: object) -> np.ndarray:
        """The task loss of every decision, as a float64 NumPy array."""
        loss = self.loss or _default_loss(decision)
        classes = self._classes(decision)
        if classes is not None and any(loss is rule for rule in CATEGORICAL_SCORING_RULES):
            # The built-in losses take class indices, the user gives the labels the model was trained on.
            labels = np.asarray(y)
            indices = np.searchsorted(classes, labels).clip(0, len(classes) - 1)
            unknown = classes[indices] != labels
            if unknown.any():
                msg = f"The labels contain values the classifier was not trained on: {np.unique(labels[unknown])}."
                raise ValueError(msg)
            y = indices
        try:
            losses = _to_numpy(loss(decision, y))
        except Exception as error:
            error.add_note(
                f"selective predictor: the loss {_name(loss)!r} received the decision "
                f"({type(decision).__name__}) and the labels ({type(y).__name__})."
            )
            raise
        if losses.ndim != 1:
            msg = f"The loss must return one value per instance, got shape {losses.shape}."
            raise ValueError(msg)
        return losses

    def _not_calibrated_error(self) -> Exception:
        """The error of :meth:`predict` before calibration."""
        return ValueError(f"{self.selector_!r} is not calibrated. Call calibrate(y_calib, x_calib) first.")

    # -- the public methods

    def predict(
        self,
        *args: Any,  # noqa: ANN401
        batch_size: int | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> SelectivePrediction[D]:
        """Predict and decide for every instance whether to abstain.

        Args:
            *args: Inputs of the model.
            batch_size: Run the model on this many instances at a time, to bound the memory. Every input array
                with as many rows as the first input is cut into batches; other inputs are passed whole.
                ``None`` runs all instances at once.
            **kwargs: Keyword inputs of the model.

        Returns:
            The prediction, the decision, the uncertainty and the accept mask of every instance.

        Raises:
            ValueError: If the rule is not calibrated, or the criterion is not one value per instance.
            KeyError: If the representation lacks the uncertainty named by ``criterion``.
            NotImplementedError: If ``criterion`` is a name and the representation has no uncertainty of that
                kind under the task loss.
        """
        if not self.is_calibrated:
            raise self._not_calibrated_error()
        decision, uncertainty = self._forward(args, kwargs, batch_size)
        return SelectivePrediction(
            prediction=self._prediction(decision),
            decision=decision,
            uncertainty=uncertainty,
            accepted=self.selector_.select(uncertainty),
        )

    def calibrate(
        self,
        y_calib: object,
        *calib_args: Any,  # noqa: ANN401
        batch_size: int | None = None,
        **calib_kwargs: Any,  # noqa: ANN401
    ) -> Self:
        """Fit the threshold of the rule on held-out calibration data.

        The labels come first, as for the other calibrators of probly. A fixed ``threshold`` needs no
        calibration, so for it this does nothing.

        Args:
            y_calib: The labels of the calibration instances. Only the risk rule uses them; for the coverage
                rule they may be ``None``.
            *calib_args: Inputs of the model, as in :meth:`predict`.
            batch_size: As in :meth:`predict`.
            **calib_kwargs: Keyword inputs of the model, as in :meth:`predict`.

        Returns:
            The selective predictor itself.

        Raises:
            TypeError: If no model input is given, or the risk rule gets no labels.
            ValueError: If the criterion or the losses are invalid for the rule.

        Warns:
            UserWarning: If the criterion has the same value for all calibration instances.
        """
        rule = self.selector_
        if isinstance(rule, ThresholdSelector):
            return self
        if rule.takes_losses and y_calib is None:
            msg = f"{rule!r} needs the labels of the calibration instances: calibrate(y_calib, x_calib)."
            raise TypeError(msg)
        decision, uncertainty = self._forward(calib_args, calib_kwargs, batch_size)
        scores = _to_numpy(uncertainty)
        if scores.size > 1 and (scores == scores[0]).all():
            warnings.warn(
                f"The criterion {_name(self.criterion)!r} is {scores[0]:g} for all {scores.size} calibration "
                "instances, so it does not distinguish them and the rule will accept all predictions or none. "
                "The model probably has no uncertainty of this kind: fully grown trees, for example, have no "
                "aleatoric part, and members that all agree have no epistemic part.",
                UserWarning,
                stacklevel=2,
            )
        rule.calibrate(uncertainty, self._losses(decision, y_calib) if rule.takes_losses else None)
        return self

    def evaluate(
        self,
        y: object,
        *args: Any,  # noqa: ANN401
        metrics: str | Iterable[str] | None = None,
        batch_size: int | None = None,
        prediction: SelectivePrediction[D] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, float]:
        """Evaluate the criterion and the fitted rule on labeled data.

        Pass either the model inputs, which are run through the model once, or a ``prediction`` that
        :meth:`predict` returned for the instances of ``y``. The latter evaluates exactly that prediction, which
        matters for models that sample, such as MC dropout.

        Args:
            y: The labels.
            *args: Inputs of the model, as in :meth:`predict`.
            metrics: The ranking metrics of the criterion to compute, see
                :func:`~probly.evaluation.selective_prediction.evaluate_selective_prediction`. Defaults to
                ``["aurc", "augrc"]``.
            batch_size: As in :meth:`predict`.
            prediction: A result of :meth:`predict`, instead of model inputs.
            **kwargs: Keyword inputs of the model, as in :meth:`predict`.

        Returns:
            A dictionary with the ranking metrics and

            - ``"risk"``: the mean loss over all instances, without abstaining,
            - ``"coverage"``: the fraction of accepted predictions,
            - ``"selective_risk"``: the mean loss among the accepted predictions, NaN if none is accepted.

            The last two are left out if the rule is not calibrated. A NaN uncertainty counts as the most
            uncertain.

        Raises:
            TypeError: If both or neither of model inputs and ``prediction`` are given.
            ValueError: If the criterion or the losses are not one value per instance.
        """
        if (prediction is None) == (not args and not kwargs):
            msg = (
                "Pass either the model inputs, evaluate(y, x), or a prediction returned by predict, "
                "evaluate(y, prediction=out); got "
                f"{'neither' if prediction is None else 'both'}."
            )
            raise TypeError(msg)
        if prediction is None:
            decision, uncertainty = self._forward(args, kwargs, batch_size)
            # Select on the native criterion, as predict does, so that both compare in the same precision.
            accepted = self.selector_.select(uncertainty) if self.is_calibrated else None
        elif isinstance(prediction, SelectivePrediction):
            decision, uncertainty, accepted = prediction.decision, prediction.uncertainty, prediction.accepted
        else:
            msg = f"prediction must be a SelectivePrediction returned by predict, got {type(prediction).__name__}."
            raise TypeError(msg)
        losses = self._losses(decision, y)
        scores = _to_numpy(uncertainty)
        if scores.shape != losses.shape:
            msg = f"The criterion and the losses must have the same shape, got {scores.shape} and {losses.shape}."
            raise ValueError(msg)
        result = evaluate_selective_prediction(
            np.where(np.isnan(scores), np.inf, scores), losses, _DEFAULT_METRICS if metrics is None else metrics
        )
        result["risk"] = float(losses.mean())
        if accepted is not None:
            mask = _to_numpy(accepted) > 0
            result["coverage"] = float(mask.mean())
            result["selective_risk"] = float(losses[mask].mean()) if mask.any() else math.nan
        return result


class GenericSelectivePredictor[**In, D](_SelectivePredictorBase[In, D]):
    """Selective predictor around anything that is neither a scikit-learn estimator nor a PyTorch module.

    This covers lists of models, ready representers and Flax models. See :func:`selective_predictor`.
    """

    def __repr__(self) -> str:
        """Return a short description of the selective predictor."""
        return (
            f"selective_predictor({type(self.predictor).__name__}, criterion={_name(self.criterion)!r}, "
            f"{self.selector_!r})"
        )


@flexdispatch
def selective_predictor_generator[**In](
    base: object,
    **options: Any,  # noqa: ANN401
) -> SelectivePredictor[In, Any]:
    """Build the selective predictor that fits the backend of ``base``.

    The registered flavors are :class:`~probly.selective_prediction.sklearn.SklearnSelectivePredictor` for
    scikit-learn estimators and :class:`~probly.selective_prediction.torch.TorchSelectivePredictor` for PyTorch
    modules; everything else gets the generic one.

    Args:
        base: The model to wrap.
        **options: The keyword arguments of :func:`selective_predictor`, with the options of the representer as
            one dictionary ``representer_kwargs``.

    Returns:
        The selective predictor.
    """
    return cast("Any", GenericSelectivePredictor(base, **options))


@predict.register(SelectivePredictor)
def predict_selective_prediction[**In, D](
    predictor: SelectivePredictor[In, D], *args: In.args, **kwargs: In.kwargs
) -> SelectivePrediction[D]:
    """Predict with a selective predictor."""
    return predictor.predict(*args, **kwargs)


@predictor_transformation(permitted_predictor_types=None, preserve_predictor_type=False)
@SelectivePredictor.register_factory
def selective_predictor[**In](
    base: Predictor[In, Any],
    *,
    criterion: CriterionName | Callable[[Any], Any],
    coverage: float | None = None,
    risk: float | None = None,
    delta: float | None = None,
    threshold: float | None = None,
    selector: Selector | None = None,
    method: RiskMethod | None = None,
    loss: ScoringRule | None = None,
    decider: Decider[Any, Any] | None = None,
    **representer_kwargs: Any,  # noqa: ANN401
) -> SelectivePredictor[In, Any]:
    r"""Turn an uncertainty-aware model into a predictor that abstains where it is too uncertain.

    You choose three things: the *model*, the *criterion* that scores how uncertain each prediction is, and the
    *rule* that turns the scores into accept or abstain. The criterion and the rule have no default::

        sp = selective_predictor(model, criterion="total", coverage=0.9, num_samples=50)
        sp.calibrate(y_calib, x_calib)
        out = sp.predict(x_new)
        out.prediction[out.accepted]  # the predictions of the accepted instances
        sp.evaluate(y_test, x_test)  # aurc, augrc, risk, coverage, selective_risk

    **Model.** Anything :func:`~probly.representer.representer` can represent: a model from
    :mod:`probly.method` (an ensemble, MC dropout, an evidential network, ...), a scikit-learn estimator, a list
    of fitted models, or a ready :class:`~probly.representer.Representer`. The model must already be trained.
    Classification and regression are both supported.

    **Criterion.** ``"total"``, ``"aleatoric"`` or ``"epistemic"`` uncertainty. Total uncertainty suits
    avoiding mistakes; epistemic uncertainty suits catching inputs unlike the training data. The measure behind
    the name is the one that belongs to the task loss, see
    :func:`~probly.quantification.scoring_rule_decomposition`: for a classifier under the zero-one loss, total
    uncertainty is ``1 - max_k p_k``, the model's own estimate of the probability that its prediction is wrong;
    for a regressor under the squared error it is the predictive variance, summed over the outputs. A model
    whose representation lacks the requested part, such as a single network asked for its epistemic
    uncertainty, raises an error that lists the parts it has.

    Alternatively, pass a function that maps the representation to one value per instance, where higher means
    more uncertain. Every measure of :mod:`probly.quantification` is one, for example
    :func:`~probly.quantification.mutual_information`.

    **Rule.** Exactly one of:

    - ``coverage=0.9`` accepts about 90% of predictions. Needs calibration data, without labels.
    - ``risk=0.05, delta=0.1`` keeps the error rate among accepted predictions at most 5%, with probability
      90%. Needs labeled calibration data and a zero-one loss. ``method`` chooses between the two ways to fit
      it, ``"learn_then_test"`` (default) and ``"sgr"``.
    - ``threshold=0.1`` accepts where the uncertainty is at most 0.1. Needs no calibration and gives no
      guarantee.
    - ``selector=...`` takes a ready :class:`~probly.selective_prediction.selectors.Selector`.

    See :func:`~probly.selective_prediction.selectors.selector` for the guarantees.

    **Advanced.** The prediction is the mean class distribution or, for regression, the mean value; ``decider``
    replaces it. The task loss is the zero-one loss for class distributions and the squared error otherwise;
    ``loss`` replaces it. The loss scores the predictions in ``evaluate`` and for the risk rule, and it selects
    the measure behind a criterion name. A loss for which probly knows no uncertainty measure needs a criterion
    function.

    Args:
        base: The trained model, see above.
        criterion: The uncertainty to select on: ``"total"``, ``"aleatoric"`` or ``"epistemic"``, or a function
            of the representation.
        coverage: Rule: target fraction of accepted predictions, in ``(0, 1]``.
        risk: Rule: target error rate among accepted predictions, in ``(0, 1)``. Needs ``delta``.
        delta: Probability with which the risk guarantee may fail, in ``(0, 1)``.
        threshold: Rule: largest uncertainty at which a prediction is accepted.
        selector: Rule: a ready selector. The predictor works on a copy, which is available as ``selector_``.
        method: How the risk rule is fitted: ``"learn_then_test"`` (default) or ``"sgr"``.
        loss: The task loss ``loss(decision, y)`` with one value per instance.
        decider: Maps the representation to the decision.
        **representer_kwargs: Options of :func:`~probly.representer.representer`, such as ``num_samples`` for
            sampling methods. Not allowed if ``base`` is a ready representer.

    Returns:
        The selective predictor, with ``predict``, ``calibrate`` and ``evaluate``. For a scikit-learn estimator
        it is a :class:`~probly.selective_prediction.sklearn.SklearnSelectivePredictor`, which is an estimator
        itself; for a PyTorch module a :class:`~probly.selective_prediction.torch.TorchSelectivePredictor`,
        which is a module itself.

    Raises:
        TypeError: If not exactly one rule is given, or an argument has the wrong type.
        ValueError: If ``criterion`` is an unknown name, or a rule value is outside its range.
        NotImplementedError: If probly cannot represent ``base``.
    """
    return selective_predictor_generator(
        base,
        criterion=criterion,
        coverage=coverage,
        risk=risk,
        delta=delta,
        threshold=threshold,
        selector=selector,
        method=method,
        loss=loss,
        decider=decider,
        representer_kwargs=representer_kwargs or None,
    )
