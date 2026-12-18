"""The selective predictor: predict where the model is certain, abstain where it is not."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
import copy
from dataclasses import dataclass
import math
import pickle
from typing import TYPE_CHECKING, Any, Self, cast
import warnings

from flextype import RegistrationError, flexdispatch, get_explicit_registry_classes
import numpy as np

from probly.decider import categorical_from_mean, point_from_mean
from probly.evaluation.selective_prediction import evaluate_selective_prediction
from probly.metrics import squared_error_per_instance, zero_one_loss_per_instance
from probly.quantification import Notion, notion_registry, quantify, scoring_rule_decomposition
from probly.representation.distribution import (
    CategoricalDistribution,
    DistributionSample,
    GaussianDistribution,
    GaussianDistributionSample,
)
from probly.representation.sample import Sample
from probly.representer import Representer, representer

from .selectors import Selector, ThresholdSelector, selector as build_selector, to_numpy_scores

if TYPE_CHECKING:
    from collections.abc import Iterable

    from probly.quantification.notion import NotionName

type Criterion = str | type[Notion] | Callable[[Any], Any]
"""A notion name or class, or a function mapping a representation to one uncertainty value per instance."""

_OWN_KEYWORDS = "criterion, decider, loss, selector, threshold, coverage, risk, delta and keep_representation"


@dataclass(frozen=True, slots=True)
class SelectivePrediction[D]:
    """Output of a selective predictor.

    Attributes:
        decision: The prediction for every instance, also where the predictor abstains.
        uncertainty: The uncertainty criterion of every instance, of shape ``(n,)``. Higher means more uncertain.
        accepted: Boolean mask of shape ``(n,)``, ``False`` where the predictor abstains.
        representation: The uncertainty representation the decision and the criterion were computed from, or
            ``None`` if the predictor was built with ``keep_representation=False``.
    """

    decision: D
    uncertainty: Any
    accepted: Any
    representation: Any = None

    @property
    def coverage(self) -> float:
        """The fraction of accepted predictions, or NaN for an empty batch."""
        num_instances = math.prod(self.accepted.shape)
        if num_instances == 0:
            return math.nan
        return float(self.accepted.sum()) / num_instances


@flexdispatch
def inference_context(inputs: object) -> contextlib.AbstractContextManager[Any]:  # noqa: ARG001
    """Return the context in which a selective predictor runs the model for inputs of this type.

    The default is no special context. For PyTorch tensors it is ``torch.no_grad()``.
    """
    return contextlib.nullcontext()


def _first_array(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> object:
    """The first array among the inputs, looking one level into dictionaries, lists and tuples."""
    inputs = [*args, *kwargs.values()]
    for value in inputs:
        nested = value.values() if isinstance(value, Mapping) else value if isinstance(value, list | tuple) else ()
        for candidate in (value, *nested):
            if hasattr(candidate, "shape") and hasattr(candidate, "dtype"):
                return candidate
    return inputs[0]


def _is_regression(representation: object) -> bool:
    """Whether a representation holds point or Gaussian predictions rather than class probabilities."""
    if isinstance(representation, GaussianDistribution | GaussianDistributionSample):
        return True
    return isinstance(representation, Sample) and not isinstance(representation, DistributionSample)


def _notion_name(notion: type) -> str:
    """The short name of a notion class, such as ``"total"``."""
    return notion.__name__.removesuffix("Uncertainty").lower()


def _resolve_criterion(criterion: object) -> type[Notion] | Callable[[Any], Any]:
    """Resolve a notion name to its class and check the criterion."""
    if isinstance(criterion, str):
        try:
            return notion_registry[cast("NotionName", criterion)]
        except KeyError:
            msg = (
                f"criterion must be 'total', 'aleatoric' or 'epistemic', a measure such as "
                f"probly.quantification.mutual_information, or a function of the representation; got {criterion!r}."
            )
            raise ValueError(msg) from None
    if isinstance(criterion, type):
        if not issubclass(criterion, Notion):
            msg = f"A criterion class must be a notion of uncertainty, got {criterion.__name__}."
            raise TypeError(msg)
        return criterion
    if not callable(criterion):
        msg = f"criterion must be a notion name, a notion class or a function, got {type(criterion).__name__}."
        raise TypeError(msg)
    return criterion


def _resolve_selector(
    rule: Selector | None,
    threshold: float | None,
    coverage: float | None,
    risk: float | None,
    delta: float | None,
    other_keywords: Iterable[str],
) -> Selector:
    """Build the selector from the shorthand keywords, or check the one that was passed."""
    shorthand = [value for value in (threshold, coverage, risk, delta) if value is not None]
    if rule is not None:
        if not isinstance(rule, Selector):
            msg = f"selector must be a Selector, got {type(rule).__name__}. Build one with selector(...)."
            raise TypeError(msg)
        if shorthand:
            msg = "Pass either selector=... or one of threshold=..., coverage=..., risk=... with delta=..., not both."
            raise TypeError(msg)
        # A copy, so that fitting this predictor does not change the selector of another one.
        return copy.deepcopy(rule)
    try:
        return build_selector(threshold=threshold, coverage=coverage, risk=risk, delta=delta)
    except TypeError as error:
        others = ", ".join(sorted(other_keywords))
        if others:
            error.add_note(f"The other keywords ({others}) are passed on to probly.representer.representer.")
        raise


def _resolve_representer(base: object, representer_kwargs: Mapping[str, Any]) -> Representer[Any, Any, Any, Any]:
    """Wrap the base predictor in its representer, unless it already is one."""
    if isinstance(base, Representer):
        if representer_kwargs:
            names = ", ".join(sorted(representer_kwargs))
            msg = (
                f"Unexpected keywords: {names}. A ready Representer takes no representer options; set them where "
                f"it is built. The keywords of the selective predictor are {_OWN_KEYWORDS}."
            )
            raise TypeError(msg)
        return base
    try:
        return representer(cast("Any", base), **representer_kwargs)
    except TypeError as error:
        error.add_note(
            f"The selective predictor passes every keyword other than {_OWN_KEYWORDS} on to "
            "probly.representer.representer. Sampling methods such as MC dropout need num_samples."
        )
        raise
    except NotImplementedError as error:
        error.add_note(
            "probly cannot represent this model. For a plain classifier, declare what it returns with "
            "probly.method.cast(model, predictor_type='logit_classifier')."
        )
        raise


class SelectivePredictor[**In, D]:
    """A predictor that abstains where its uncertainty is too high, built by :func:`selective_predictor`.

    See :func:`selective_predictor` for the arguments. The constructor arguments are kept unchanged as attributes
    of the same name.

    Attributes:
        representer_: The :class:`~probly.representer.Representer` that maps inputs to the uncertainty
            representation.
        selector_: The :class:`~probly.selective_prediction.selectors.Selector` that accepts or rejects.
    """

    representer_: Representer[Any, In, Any, Any]
    selector_: Selector

    def __init__(
        self,
        base: object,
        *,
        criterion: Criterion,
        decider: Callable[[Any], D] | None = None,
        loss: Callable[[Any, Any], Any] | None = None,
        selector: Selector | None = None,
        threshold: float | None = None,
        coverage: float | None = None,
        risk: float | None = None,
        delta: float | None = None,
        keep_representation: bool = True,
        **representer_kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the selective predictor, see :func:`selective_predictor`."""
        self.base = base
        self.criterion = criterion
        self.decider = decider
        self.loss = loss
        self.selector = selector
        self.threshold = threshold
        self.coverage = coverage
        self.risk = risk
        self.delta = delta
        self.keep_representation = keep_representation
        self.representer_kwargs: Mapping[str, Any] | None = representer_kwargs
        self._build()

    def _build(self) -> None:
        """Validate the arguments and build the representer and the selector from them."""
        representer_kwargs = self.representer_kwargs or {}
        self._criterion = _resolve_criterion(self.criterion)
        for name in ("decider", "loss"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                msg = f"{name} must be a function or None, got {type(value).__name__}."
                raise TypeError(msg)
        self.selector_ = _resolve_selector(
            self.selector, self.threshold, self.coverage, self.risk, self.delta, representer_kwargs
        )
        self.representer_ = self._make_representer(representer_kwargs)
        self._warned_about_scale = False

    def _make_representer(self, representer_kwargs: Mapping[str, Any]) -> Representer[Any, Any, Any, Any]:
        """Wrap the base predictor in its representer."""
        return _resolve_representer(self.base, representer_kwargs)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state for pickling.

        A representer that cannot be pickled, such as a sampler with a dispatched sample factory, is left out
        and rebuilt from the base predictor on loading.
        """
        state = dict(self.__dict__)
        try:
            pickle.dumps(state.get("representer_"))
        except Exception:  # noqa: BLE001
            state.pop("representer_", None)
        # Predictor types declared on the base instance, for example by cast or dropout, do not survive pickling.
        with contextlib.suppress(Exception):
            state["_base_predictor_types"] = tuple(get_explicit_registry_classes(self.base))
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the state and rebuild the representer from the base predictor."""
        predictor_types = state.pop("_base_predictor_types", ())
        self.__dict__.update(state)
        for predictor_type in predictor_types:
            with contextlib.suppress(RegistrationError):
                predictor_type.register_instance(self.base)
        if "representer_" not in state:
            self.representer_ = self._make_representer(self.representer_kwargs or {})

    def __repr__(self) -> str:
        """Return a short description of the selective predictor."""
        criterion = self.criterion if isinstance(self.criterion, str) else getattr(self.criterion, "__name__", "...")
        return f"selective_predictor({type(self.base).__name__}, criterion={criterion!r}, {self.selector_!r})"

    @property
    def threshold_(self) -> float | None:
        """The fixed or fitted threshold on the uncertainty, or ``None`` before calibration."""
        return self.selector_.threshold

    @property
    def is_calibrated(self) -> bool:
        """Whether the selector has a threshold, so that :meth:`predict` can run."""
        return self.selector_.is_calibrated

    # -- the pipeline -------------------------------------------------------------------------------------------

    def _decide(self, representation: object) -> D:
        """Reduce the representation to the decision."""
        decider = self.decider
        if decider is None:
            decider = point_from_mean if _is_regression(representation) else categorical_from_mean
        try:
            return cast("D", decider(representation))
        except Exception as error:
            error.add_note(
                f"selective predictor: the decider {getattr(decider, '__name__', decider)!r} failed on a "
                f"{type(representation).__name__}. Pass a decider=... that fits this representation."
            )
            raise

    def _task_loss(self, decision: object) -> Callable[[Any, Any], Any]:
        """The task loss, by default chosen by the kind of decision."""
        if self.loss is not None:
            return self.loss
        return (
            zero_one_loss_per_instance if isinstance(decision, CategoricalDistribution) else squared_error_per_instance
        )

    def _decomposition(self, representation: object, loss: Callable[[Any, Any], Any]) -> Mapping[Any, Any]:
        """The decomposition a notion name is read from: matched to the task loss, else the default one."""
        try:
            return scoring_rule_decomposition(representation, loss)
        except NotImplementedError:
            pass
        if _is_regression(representation) and loss is not squared_error_per_instance:
            # A custom loss on a regression representation: the named criteria stay variances.
            with contextlib.suppress(NotImplementedError):
                return scoring_rule_decomposition(representation, squared_error_per_instance)
        try:
            decomposition = quantify(cast("Any", representation))
        except NotImplementedError:
            msg = (
                f"probly has no uncertainty decomposition for a {type(representation).__name__} under "
                f"{getattr(loss, '__name__', 'this loss')}. Pass criterion as a function of the representation."
            )
            raise NotImplementedError(msg) from None
        if not isinstance(decomposition, Mapping):
            msg = (
                f"quantify returned a {type(decomposition).__name__} for a {type(representation).__name__}, which "
                "has no named notions. Pass criterion as a function of the representation."
            )
            raise NotImplementedError(msg)
        if isinstance(self.selector_, ThresholdSelector) and not self._warned_about_scale:
            self._warned_about_scale = True
            warnings.warn(
                f"The criterion of a {type(representation).__name__} comes from its default decomposition, so "
                "the fixed threshold is on the scale of that measure (for example nats, a variance or a set "
                "size) and not an error probability. Use coverage=... to fit the threshold on data instead.",
                UserWarning,
                stacklevel=5,
            )
        return decomposition

    def _uncertainty(self, representation: object, loss: Callable[[Any, Any], Any]) -> Any:  # noqa: ANN401
        """Compute the uncertainty criterion, one value per instance."""
        criterion = self._criterion
        if isinstance(criterion, type):
            decomposition = self._decomposition(representation, loss)
            try:
                uncertainty = decomposition[criterion]
            except KeyError:
                available = ", ".join(repr(_notion_name(notion)) for notion in decomposition)
                msg = (
                    f"A {type(representation).__name__} has no {_notion_name(criterion)} uncertainty, only "
                    f"{available}. Pass one of these as criterion, or use a method whose representation "
                    "separates aleatoric from epistemic uncertainty, such as an ensemble."
                )
                raise KeyError(msg) from None
        else:
            try:
                uncertainty = criterion(representation)
            except Exception as error:
                error.add_note(
                    f"selective predictor: the criterion function received a {type(representation).__name__}."
                )
                raise
        ndim = getattr(uncertainty, "ndim", None)
        if ndim is None:
            msg = f"The criterion must give an array with one value per instance, got {type(uncertainty).__name__}."
            raise TypeError(msg)
        if ndim > 1 and _is_regression(representation):
            # Several regression outputs: their variances add up to one uncertainty per instance.
            uncertainty = uncertainty.reshape(uncertainty.shape[0], -1).sum(-1)
        elif ndim != 1:
            msg = (
                f"The criterion must give one value per instance, got shape {tuple(uncertainty.shape)} for a "
                f"{type(representation).__name__}. Pass criterion as a function that reduces it."
            )
            raise ValueError(msg)
        return uncertainty

    def _losses(self, loss: Callable[[Any, Any], Any], decision: object, y: object) -> np.ndarray:
        """The task loss of every decision, as a float64 NumPy array."""
        try:
            losses = loss(decision, y)
        except Exception as error:
            error.add_note(
                f"selective predictor: the loss {getattr(loss, '__name__', loss)!r} received the decision "
                f"({type(decision).__name__}) and the labels ({type(y).__name__})."
            )
            raise
        values = to_numpy_scores(losses)
        if values.ndim != 1:
            msg = f"The loss must return one value per instance, got shape {values.shape}."
            raise ValueError(msg)
        return values

    def _forward(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, D, Any, Callable[[Any, Any], Any]]:
        """Run the model once and derive the decision and the uncertainty from the same representation."""
        if not args and not kwargs:
            msg = "No model input was given. Labels come first and inputs after, for example calibrate(y, x)."
            raise TypeError(msg)
        with inference_context(_first_array(args, kwargs)):
            representation = self.representer_.represent(*args, **kwargs)
            decision = self._decide(representation)
            loss = self._task_loss(decision)
            uncertainty = self._uncertainty(representation, loss)
        return representation, decision, uncertainty, loss

    def predict(self, *args: In.args, **kwargs: In.kwargs) -> SelectivePrediction[D]:
        """Predict and decide for every instance whether to abstain.

        Args:
            *args: Inputs of the model.
            **kwargs: Keyword inputs of the model.

        Returns:
            The decision, the uncertainty and the accept mask of every instance.

        Raises:
            ValueError: If the selector is not calibrated, or the criterion is not one value per instance.
            KeyError: If the representation lacks the notion named by ``criterion``.
            NotImplementedError: If ``criterion`` is a notion name and the representation has no decomposition.
        """
        if not self.selector_.is_calibrated:
            msg = f"{self.selector_!r} is not calibrated. Call calibrate(y_calib, x_calib) first."
            raise ValueError(msg)
        representation, decision, uncertainty, _ = self._forward(args, kwargs)
        return SelectivePrediction(
            decision=decision,
            uncertainty=uncertainty,
            accepted=self.selector_.select(uncertainty),
            representation=representation if self.keep_representation else None,
        )

    def calibrate(self, y_calib: object, *calib_args: In.args, **calib_kwargs: In.kwargs) -> Self:
        """Fit the threshold of the selector on held-out calibration data.

        The labels come first, as for the other calibrators of probly. A fixed ``threshold`` needs no calibration,
        so for it this does nothing.

        Args:
            y_calib: The labels of the calibration instances. Only the risk rule uses them; for the other rules
                they may be ``None``.
            *calib_args: Inputs of the model, as in :meth:`predict`.
            **calib_kwargs: Keyword inputs of the model, as in :meth:`predict`.

        Returns:
            The selective predictor itself.

        Raises:
            TypeError: If no model input is given, or the risk rule gets no labels.
            ValueError: If the criterion or the losses are invalid for the selector.
        """
        rule = self.selector_
        if isinstance(rule, ThresholdSelector):
            return self
        if rule.takes_losses and y_calib is None:
            msg = f"{rule!r} needs the labels of the calibration instances: calibrate(y_calib, x_calib)."
            raise TypeError(msg)
        _, decision, uncertainty, loss = self._forward(calib_args, calib_kwargs)
        if rule.takes_losses:
            rule.calibrate(uncertainty, self._losses(loss, decision, y_calib))
        else:
            rule.calibrate(uncertainty)
        return self

    def evaluate(
        self,
        y: object,
        *args: Any,  # noqa: ANN401
        metrics: str | Iterable[str] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, float]:
        """Evaluate the criterion and the fitted rule on labeled data in one forward pass.

        Args:
            y: The labels.
            *args: Inputs of the model, as in :meth:`predict`.
            metrics: The ranking metrics to compute, see
                :func:`~probly.evaluation.selective_prediction.evaluate_selective_prediction`.
            **kwargs: Keyword inputs of the model, as in :meth:`predict`.

        Returns:
            The ranking metrics of the criterion. If the selector is calibrated, also ``"selected:coverage"``,
            the fraction of accepted predictions, and ``"selected:risk"``, their mean loss (NaN if none is
            accepted). A NaN uncertainty counts as the most uncertain.

        Raises:
            TypeError: If no model input is given.
            ValueError: If the criterion or the losses are not one value per instance.
        """
        _, decision, uncertainty, loss = self._forward(args, kwargs)
        losses = self._losses(loss, decision, y)
        scores = to_numpy_scores(uncertainty)
        if scores.shape != losses.shape:
            msg = f"The criterion and the losses must have the same shape, got {scores.shape} and {losses.shape}."
            raise ValueError(msg)
        result = evaluate_selective_prediction(np.where(np.isnan(scores), np.inf, scores), losses, metrics)
        if self.selector_.is_calibrated:
            # Select on the native criterion, as predict does, so that both paths compare in the same precision.
            accepted = to_numpy_scores(self.selector_.select(uncertainty)) > 0
            result["selected:coverage"] = float(accepted.mean())
            result["selected:risk"] = float(losses[accepted].mean()) if accepted.any() else math.nan
        return result


@flexdispatch
def selective_predictor[**In](
    base: object,
    *,
    criterion: Criterion,
    decider: Callable[[Any], Any] | None = None,
    loss: Callable[[Any, Any], Any] | None = None,
    selector: Selector | None = None,
    threshold: float | None = None,
    coverage: float | None = None,
    risk: float | None = None,
    delta: float | None = None,
    keep_representation: bool = True,
    **representer_kwargs: Any,  # noqa: ANN401
) -> SelectivePredictor[In, Any]:
    r"""Turn an uncertainty-aware model into a predictor that abstains where it is too uncertain.

    A selective predictor combines four choices: the uncertainty *method* behind ``base``, the *criterion* that
    scores how uncertain a prediction is, the *decider* that gives the prediction itself, and the *rule* that
    turns scores into accept or abstain. The criterion and the rule have no default::

        sp = selective_predictor(model, criterion="total", coverage=0.9, num_samples=50)
        sp.calibrate(y_calib, x_calib)
        out = sp.predict(x_new)  # out.decision, out.uncertainty, out.accepted

    **Criterion.** ``"total"``, ``"aleatoric"`` and ``"epistemic"`` name a notion of uncertainty. The measure
    behind the name is matched to the task loss, see
    :func:`~probly.quantification.scoring_rule_decomposition`: under the zero-one loss the total uncertainty of
    a classifier is ``1 - max_k p_k``, its own estimate of the probability that the prediction is wrong; under
    the log loss it is the entropy; under the squared error of a regressor it is the predictive variance. If no
    decomposition is matched to the loss for a representation, the name is read from the default decomposition
    of :func:`~probly.quantification.quantify`. Total uncertainty suits avoiding mistakes; epistemic uncertainty
    suits catching inputs unlike the training data. A representation without the requested notion, such as a
    single softmax output asked for its epistemic part, raises an error that lists the notions it has.

    Any measure of :mod:`probly.quantification`, such as
    :func:`~probly.quantification.mutual_information`, and any function mapping the representation to one value
    per instance is a criterion too. Higher values must mean more uncertain.

    **Rule.** Exactly one of ``threshold``, ``coverage``, ``risk`` with ``delta``, or a ready ``selector``:

    - ``coverage=0.9`` accepts about 90% of predictions. Needs calibration data without labels.
    - ``risk=0.05, delta=0.1`` keeps the error rate among accepted predictions at most 5% with probability 90%.
      Needs labeled calibration data and a zero-one loss. For the SGR method pass
      ``selector=selector(risk=0.05, delta=0.1, method="sgr")``.
    - ``threshold=0.1`` accepts where the uncertainty is at most 0.1. Needs no calibration and gives no
      guarantee.

    See :func:`~probly.selective_prediction.selectors.selector` for the guarantees.

    **Regression.** For Gaussian predictions and samples of point predictions the decider defaults to
    :func:`~probly.decider.point_from_mean` and the loss to
    :func:`~probly.metrics.squared_error_per_instance`, so the named criteria are variances. The variances of
    several outputs are summed.

    With PyTorch tensors as inputs, also inside a dictionary, list or tuple, the model runs under
    ``torch.no_grad()``. Its training or evaluation mode is left as it
    is. All instances are processed in one batch.

    Args:
        base: The model: anything :func:`~probly.representer.representer` can represent, such as a model from
            :mod:`probly.method`, a scikit-learn estimator or a plain classifier, or a ready
            :class:`~probly.representer.Representer`.
        criterion: The uncertainty to select on: ``"total"``, ``"aleatoric"`` or ``"epistemic"``, a notion
            class, a measure, or a function of the representation.
        decider: Maps the representation to the prediction. Defaults to
            :func:`~probly.decider.categorical_from_mean`, or :func:`~probly.decider.point_from_mean` for
            regression representations.
        loss: The task loss ``loss(decision, y)`` with one value per instance. It scores predictions in
            ``evaluate`` and for the risk rule, and it selects the measure behind a criterion name. Defaults to
            :func:`~probly.metrics.zero_one_loss_per_instance` for categorical decisions and
            :func:`~probly.metrics.squared_error_per_instance` otherwise.
        selector: A ready :class:`~probly.selective_prediction.selectors.Selector`, instead of the three
            shorthand rules. The predictor works on a copy, which is available as ``selector_``.
        threshold: Rule: largest uncertainty at which a prediction is accepted.
        coverage: Rule: target fraction of accepted predictions, in ``(0, 1]``.
        risk: Rule: target error rate among accepted predictions, in ``(0, 1)``. Needs ``delta``.
        delta: Probability with which the risk guarantee may fail, in ``(0, 1)``.
        keep_representation: Whether predictions carry the representation they were computed from. Set to
            ``False`` to save memory on large batches.
        **representer_kwargs: Options of :func:`~probly.representer.representer`, such as ``num_samples`` for
            sampling methods. Not allowed if ``base`` is a ready representer.

    Returns:
        The selective predictor, with ``predict``, ``calibrate`` and ``evaluate``. For a scikit-learn estimator
        it is a :class:`~probly.selective_prediction.sklearn.SklearnSelectivePredictor`, which is an estimator
        itself and represents forests and bagging ensembles by the sample of their members.

    Raises:
        TypeError: If not exactly one rule is given, or an argument has the wrong type.
        ValueError: If ``criterion`` is an unknown name, or a rule value is outside its range.
        NotImplementedError: If probly cannot represent ``base``.
    """
    return SelectivePredictor(
        base,
        criterion=criterion,
        decider=decider,
        loss=loss,
        selector=selector,
        threshold=threshold,
        coverage=coverage,
        risk=risk,
        delta=delta,
        keep_representation=keep_representation,
        **representer_kwargs,
    )
