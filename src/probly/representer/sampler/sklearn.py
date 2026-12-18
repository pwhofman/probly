"""Sampling preparation for sklearn."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import numpy as np
from sklearn.base import BaseEstimator, is_classifier
from sklearn.ensemble import BaseEnsemble
from sklearn.utils.validation import check_is_fitted

from probly.predictor import predict
from probly.representation.sample import Sample

from ._common import IterableSampler, sampling_preparation_traverser

if TYPE_CHECKING:
    from flextype.isinstance import LazyType

    from pytraverse import State


def _enforce_fitted_already(obj: BaseEstimator, state: State) -> tuple[BaseEstimator, State]:
    """Should check that the sklearn estimator is fitted already.

    Now we check for the presence of the `n_features_in_` attribute,
    which is set by all sklearn estimators when they are fitted.

    There is no standard way to check if a sklearn estimator is fitted.
    See: https://scikit-learn.org/stable/glossary.html#term-fitted
    """
    if not hasattr(obj, "n_features_in_"):
        msg = "The sklearn estimator must be fitted already before sampling."
        raise ValueError(msg)
    return obj, state


def register_forced_fitted_already_mode(cls: LazyType) -> None:
    """Register a class to be forced into fitted already mode during sampling."""
    sampling_preparation_traverser.register(
        cls,
        _enforce_fitted_already,
    )


register_forced_fitted_already_mode(
    BaseEstimator,
)


class SklearnEnsembleSampler[**In, Out, S: Sample](IterableSampler[In, Out, S]):
    """Represent a fitted scikit-learn ensemble by the sample of its members' predictions.

    A random forest averages its trees, so through ``predict_proba`` it looks like one distribution with total
    uncertainty only. Reading the members in ``estimators_`` one by one keeps their disagreement, which is the
    epistemic part. This works for ensembles whose members predict on the same inputs and outputs as the ensemble
    itself: random forests, extra trees and bagging, for classification and regression.
    Boosting ensembles are not a sample of exchangeable members and are not supported.

    ``probly.representer.representer(forest)`` still gives the single averaged distribution. Build this
    representer explicitly, or use :func:`~probly.selective_prediction.selective_predictor`, which does so for
    forests.

    For classifiers the classes are in the order of ``ensemble.classes_``. Note that fully grown trees have pure
    leaves, so every tree predicts a one-hot distribution and the aleatoric part is zero; set
    ``min_samples_leaf`` above one to get tree-level class probabilities.
    """

    def __init__(self, predictor: BaseEnsemble, **kwargs: Any) -> None:  # noqa: ANN401
        """Initialize the sampler.

        Args:
            predictor: The scikit-learn ensemble. It may be fitted later, before the first prediction.
            **kwargs: Options of :class:`~probly.representer.sampler.IterableSampler`.

        Raises:
            TypeError: If the predictor is not a scikit-learn ensemble with ``estimators_``.
        """
        if not isinstance(predictor, BaseEnsemble):
            msg = f"Expected a scikit-learn ensemble such as a random forest, got {type(predictor).__name__}."
            raise TypeError(msg)
        super().__init__(predictor, **kwargs)

    @override
    def _predict(self, *args: In.args, **kwargs: In.kwargs) -> list[Out]:
        ensemble: Any = self.predictor
        check_is_fitted(ensemble, "estimators_")
        if is_classifier(ensemble) and getattr(ensemble, "n_outputs_", 1) > 1:
            msg = "Multi-output classification ensembles are not supported."
            raise NotImplementedError(msg)
        members = list(ensemble.estimators_)
        if is_classifier(ensemble) and any(len(getattr(m, "classes_", ())) != len(ensemble.classes_) for m in members):
            msg = "Some ensemble members have not seen all classes, so their predictions cannot be stacked."
            raise NotImplementedError(msg)
        if args and hasattr(args[0], "columns") and hasattr(args[0], "to_numpy"):
            # The members were fitted on arrays; a data frame would make each of them warn about feature names.
            frame: Any = args[0]
            args = (frame.to_numpy(), *args[1:])  # ty:ignore[invalid-assignment]
        features = getattr(ensemble, "estimators_features_", None)
        if features is None:
            return [predict(member, *args, **kwargs) for member in members]
        # Bagging trains each member on its own selection of feature columns, possibly shuffled or repeated.
        inputs: Any = np.asarray(args[0])
        return [
            predict(member, inputs[:, columns], *args[1:], **kwargs)
            for member, columns in zip(members, features, strict=True)
        ]
