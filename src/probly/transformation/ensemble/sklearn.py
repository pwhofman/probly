"""Implementation for sklearn ensemble models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.utils.validation import check_is_fitted

from probly.predictor import predict, predict_raw

from ._common import EnsembleCategoricalDistributionPredictor, EnsemblePredictor, ensemble_generator

if TYPE_CHECKING:
    from probly.representation.distribution import CategoricalDistribution

type SklearnEnsembleClassifier = RandomForestClassifier | ExtraTreesClassifier | BaggingClassifier
type SklearnEnsembleRegressor = RandomForestRegressor | ExtraTreesRegressor | BaggingRegressor

_SKLEARN_ENSEMBLE_CLASSIFIERS = (RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier)
_SKLEARN_ENSEMBLE_REGRESSORS = (RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor)

EnsembleCategoricalDistributionPredictor.register(_SKLEARN_ENSEMBLE_CLASSIFIERS)
EnsemblePredictor.register(_SKLEARN_ENSEMBLE_REGRESSORS)


@ensemble_generator.register(BaseEstimator)
def generate_sklearn_ensemble(obj: BaseEstimator, num_members: int, reset_params: bool) -> list[object]:
    """Generates an ensemble model from a sklearn base estimator.

    The base estimator is left untouched: every member is a clone, and with ``reset_params`` the clones get an
    unset ``random_state``, including those of nested estimators such as the steps of a ``Pipeline``, so that
    each member is fitted with its own randomness.
    """
    members = [clone(obj) for _ in range(num_members)]
    if reset_params:
        for member in members:
            random_states = [param for param in member.get_params(deep=True) if param.split("__")[-1] == "random_state"]
            member.set_params(**dict.fromkeys(random_states))
    return members


def _sklearn_member_predictions(ensemble: Any, x: Any, *args: Any, **kwargs: Any) -> list[Any]:  # noqa: ANN401
    """Predict with every fitted member of a scikit-learn ensemble on the inputs it was fitted on."""
    members = list(ensemble.estimators_)
    if hasattr(x, "columns") and hasattr(x, "to_numpy"):
        # The members were fitted on arrays; a data frame would make each of them warn about feature names.
        x = x.to_numpy()
    features = getattr(ensemble, "estimators_features_", None)
    if features is None:
        return [predict(member, x, *args, **kwargs) for member in members]
    # Bagging trains each member on its own selection of feature columns, possibly shuffled or repeated.
    inputs = np.asarray(x)
    return [
        predict(member, inputs[:, columns], *args, **kwargs) for member, columns in zip(members, features, strict=True)
    ]


@predict_raw.register(_SKLEARN_ENSEMBLE_CLASSIFIERS)
def sklearn_predict_ensemble_classifier(
    ensemble: SklearnEnsembleClassifier,
    x: Any,  # noqa: ANN401
    /,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> list[CategoricalDistribution]:
    """Predict one categorical distribution per member of a random forest, extra trees or bagging classifier.

    The ensemble itself averages its members, which hides their disagreement. Reading the members in
    ``estimators_`` one by one keeps it, so that the prediction can be decomposed into an aleatoric and an
    epistemic part. Boosting ensembles are not a sample of exchangeable members and are not treated this way.

    The classes are in the order of ``ensemble.classes_``. Note that fully grown trees have pure leaves, so every
    tree predicts a one-hot distribution and the aleatoric part is zero; set ``min_samples_leaf`` above one to get
    tree-level class probabilities.

    Args:
        ensemble: The fitted ensemble.
        x: The inputs, as an array or a pandas data frame.
        *args: Further positional arguments of the members' prediction.
        **kwargs: Further keyword arguments of the members' prediction.

    Returns:
        The members' predictions, in the order of ``ensemble.estimators_``.

    Raises:
        sklearn.exceptions.NotFittedError: If the ensemble is not fitted.
        NotImplementedError: If the ensemble has several outputs, or if a member has not seen all classes.
    """
    check_is_fitted(ensemble, "estimators_")
    if getattr(ensemble, "n_outputs_", 1) > 1:
        msg = "Multi-output classification ensembles are not supported."
        raise NotImplementedError(msg)
    num_classes = len(ensemble.classes_)
    if any(len(getattr(member, "classes_", ())) != num_classes for member in ensemble.estimators_):
        msg = "Some ensemble members have not seen all classes, so their predictions cannot be stacked."
        raise NotImplementedError(msg)
    return _sklearn_member_predictions(ensemble, x, *args, **kwargs)


@predict_raw.register(_SKLEARN_ENSEMBLE_REGRESSORS)
def sklearn_predict_ensemble_regressor(
    ensemble: SklearnEnsembleRegressor,
    x: Any,  # noqa: ANN401
    /,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> list[np.ndarray]:
    """Predict one point prediction per member of a random forest, extra trees or bagging regressor.

    Args:
        ensemble: The fitted ensemble.
        x: The inputs, as an array or a pandas data frame.
        *args: Further positional arguments of the members' prediction.
        **kwargs: Further keyword arguments of the members' prediction.

    Returns:
        The members' predictions, in the order of ``ensemble.estimators_``.

    Raises:
        sklearn.exceptions.NotFittedError: If the ensemble is not fitted.
    """
    check_is_fitted(ensemble, "estimators_")
    return _sklearn_member_predictions(ensemble, x, *args, **kwargs)
