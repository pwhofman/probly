"""The scikit-learn flavor of the selective predictor."""

from __future__ import annotations

from typing import Any, Self, override

from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from ._common import _SelectivePredictorBase, selective_predictor_generator


@selective_predictor_generator.register(BaseEstimator)
class SklearnSelectivePredictor[**In, D](_SelectivePredictorBase[In, D], BaseEstimator):
    """Selective predictor around a fitted scikit-learn estimator, built by ``selective_predictor``.

    It is a scikit-learn estimator itself: it has ``get_params`` and ``set_params``, and ``fit(X, y)`` calibrates
    the threshold. The wrapped estimator must already be fitted; ``fit`` does not refit it. Tools that clone
    and refit the wrapped estimator, such as ``GridSearchCV`` and ``cross_val_score``, are therefore not
    supported. The options of the representer are passed as one dictionary, ``representer_kwargs``.

    For a classifier, labels are the labels it was trained on, in both directions: ``prediction`` holds the
    predicted labels as a NumPy array, mapped through ``predictor.classes_``, and the labels given to ``fit``,
    ``calibrate`` and ``evaluate`` are mapped to class indices for the default loss and the other classification
    losses of :mod:`probly.metrics`. A custom loss receives the labels unchanged.

    See :func:`~probly.selective_prediction.selective_predictor` for the arguments.
    """

    predictor: BaseEstimator

    @property
    def estimator(self) -> BaseEstimator:
        """Alias to scikit-learn's conventional attribute name for wrapped estimators."""
        return self.predictor

    @estimator.setter
    def estimator(self, value: BaseEstimator) -> None:
        self.predictor = value

    @override
    def _not_calibrated_error(self) -> Exception:
        return NotFittedError(
            f"This selective predictor is not calibrated: {self.selector_!r} has no threshold yet. Call "
            "fit(X_calib, y_calib) or calibrate(y_calib, X_calib) first."
        )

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

    def fit(self, X: object, y: object = None, *, batch_size: int | None = None) -> Self:  # noqa: N803
        """Calibrate the threshold on held-out data; the wrapped estimator is not refitted.

        Args:
            X: Calibration inputs.
            y: Calibration labels. Only the risk rule needs them.
            batch_size: As in ``predict``.

        Returns:
            The selective predictor itself.

        Raises:
            sklearn.exceptions.NotFittedError: If the wrapped estimator is not fitted.
        """
        check_is_fitted(self.predictor)
        return self.calibrate(y, X, batch_size=batch_size)

    def __sklearn_is_fitted__(self) -> bool:
        """Whether the threshold is fixed or fitted."""
        return self.is_calibrated
