"""The scikit-learn flavor of the selective predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, override

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.ensemble._forest import BaseForest
from sklearn.utils.validation import check_is_fitted

# Importing the scikit-learn predictors registers what estimators such as Gaussian processes return.
from probly.predictor import sklearn as _sklearn_predictors  # noqa: F401
from probly.quantification.decomposition.scoring_rule import CATEGORICAL_SCORING_RULES
from probly.representation.distribution import CategoricalDistribution
from probly.representer.sampler.sklearn import SklearnEnsembleSampler

from ._common import Criterion, SelectivePredictor, _resolve_representer, selective_predictor

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from probly.representer import Representer

    from .selectors import Selector

_MEMBER_ENSEMBLES = (BaseForest, BaggingClassifier, BaggingRegressor)


class SklearnSelectivePredictor(SelectivePredictor, BaseEstimator):
    """Selective predictor around a fitted scikit-learn estimator, built by ``selective_predictor``.

    It is a scikit-learn estimator itself: it has ``get_params`` and ``set_params``, and ``fit(X, y)`` calibrates
    the threshold. The wrapped estimator must already be fitted; ``fit`` does not refit it. Tools that clone
    and refit the wrapped estimator, such as ``GridSearchCV`` and ``cross_val_score``, are therefore not
    supported. The options of the representer are passed as one dictionary, ``representer_kwargs``.

    Random forests, extra trees and bagging ensembles are represented by the sample of their members'
    predictions, see :class:`~probly.representer.sampler.sklearn.SklearnEnsembleSampler`, so that they have an
    epistemic part. Every other estimator goes through :func:`~probly.representer.representer`.

    The labels given to ``fit``, ``calibrate`` and ``evaluate`` are the labels the classifier was trained on;
    with the default loss and the other classification losses of :mod:`probly.metrics` they are mapped to class
    indices through ``base.classes_``. A custom loss receives the labels unchanged.

    See :func:`~probly.selective_prediction.selective_predictor` for the other arguments.
    """

    def __init__(
        self,
        base: BaseEstimator,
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
        representer_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the selective predictor, keeping every argument unchanged as scikit-learn requires."""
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
        self.representer_kwargs = representer_kwargs
        self._build()

    __repr__ = BaseEstimator.__repr__

    @override
    def _make_representer(self, representer_kwargs: Mapping[str, Any]) -> Representer[Any, Any, Any, Any]:
        if isinstance(self.base, _MEMBER_ENSEMBLES):
            return SklearnEnsembleSampler(self.base, **representer_kwargs)
        return _resolve_representer(self.base, representer_kwargs)

    @override
    def _losses(self, loss: Callable[[Any, Any], Any], decision: object, y: object) -> np.ndarray:
        classes = getattr(self.base, "classes_", None)
        builtin_loss = self.loss is None or any(self.loss is rule for rule in CATEGORICAL_SCORING_RULES)
        if builtin_loss and classes is not None and isinstance(decision, CategoricalDistribution):
            labels = np.asarray(y)
            classes = np.asarray(classes)
            indices = np.searchsorted(classes, labels).clip(0, len(classes) - 1)
            unknown = classes[indices] != labels
            if unknown.any():
                msg = f"The labels contain values the classifier was not trained on: {np.unique(labels[unknown])}."
                raise ValueError(msg)
            y = indices
        return super()._losses(loss, decision, y)

    def set_params(self, **params: Any) -> Self:  # noqa: ANN401
        """Set parameters and rebuild the representer and the selector, which discards a fitted threshold."""
        previous = dict(self.__dict__)
        try:
            super().set_params(**params)
            self._build()
        except Exception:
            # Keep the estimator as it was if the new parameters are invalid.
            self.__dict__.clear()
            self.__dict__.update(previous)
            raise
        return self

    def fit(self, X: object, y: object = None) -> Self:  # noqa: N803
        """Calibrate the threshold on held-out data; the wrapped estimator is not refitted.

        Args:
            X: Calibration inputs.
            y: Calibration labels. Only the risk rule needs them.

        Returns:
            The selective predictor itself.

        Raises:
            sklearn.exceptions.NotFittedError: If the wrapped estimator is not fitted.
        """
        check_is_fitted(self.base)
        return self.calibrate(y, X)

    def __sklearn_is_fitted__(self) -> bool:
        """Whether the threshold is fixed or fitted."""
        return self.is_calibrated


@selective_predictor.register(BaseEstimator)
def sklearn_selective_predictor(
    base: BaseEstimator,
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
) -> SklearnSelectivePredictor:
    """Build the selective predictor of a scikit-learn estimator."""
    return SklearnSelectivePredictor(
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
        representer_kwargs=representer_kwargs or None,
    )
