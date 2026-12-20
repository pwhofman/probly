"""Module for predictors."""

from __future__ import annotations

from probly.lazy_types import (
    FLAX_MODULE,
    LAPLACE_BASE,
    SKLEARN_GAUSSIAN_PROCESS_CLASSIFIER,
    SKLEARN_GAUSSIAN_PROCESS_REGRESSOR,
    SKLEARN_MODULE,
    TORCH_MODULE,
)

from ._common import (
    BernoulliDistributionPredictor,
    BernoulliLogitDistributionPredictor,
    CategoricalDistributionPredictor,
    CredalPredictor,
    DirichletDistributionPredictor,
    DirichletMixtureDistributionPredictor,
    DistributionPredictor,
    GaussianDistributionPredictor,
    IterablePredictor,
    LogitDistributionPredictor,
    Predictor,
    PredictorName,
    RandomPredictor,
    RandomRepresentationPredictor,
    RepresentationPredictor,
    predict,
    predict_raw,
    predictor_registry,
)

# Aliases for common predictor types
BinaryProbabilisticClassifier = BernoulliDistributionPredictor
BinaryLogitClassifier = BernoulliLogitDistributionPredictor
ProbabilisticClassifier = CategoricalDistributionPredictor
LogitClassifier = LogitDistributionPredictor
EvidentialPredictor = DirichletDistributionPredictor

# Register common module types as predictors
Predictor.register(
    (
        TORCH_MODULE,
        FLAX_MODULE,
    )
)

# Gaussian processes are typed here, by name, and not in the sklearn module: that module is only loaded on the first
# prediction, and the types are already needed before it, for example by ``representer``.
GaussianDistributionPredictor.register(SKLEARN_GAUSSIAN_PROCESS_REGRESSOR)
LogitDistributionPredictor.register(SKLEARN_GAUSSIAN_PROCESS_CLASSIFIER)


@predict_raw.delayed_register(SKLEARN_MODULE)
def _(_: type[object]) -> None:
    from . import sklearn as sklearn  # noqa: PLC0415


@predict.delayed_register(LAPLACE_BASE)
def _(_: type[object]) -> None:
    from . import laplace as laplace  # noqa: PLC0415


__all__ = [
    "BernoulliDistributionPredictor",
    "BernoulliLogitDistributionPredictor",
    "BinaryLogitClassifier",
    "BinaryProbabilisticClassifier",
    "CategoricalDistributionPredictor",
    "CredalPredictor",
    "DirichletDistributionPredictor",
    "DirichletMixtureDistributionPredictor",
    "DistributionPredictor",
    "EvidentialPredictor",
    "GaussianDistributionPredictor",
    "IterablePredictor",
    "LogitClassifier",
    "LogitDistributionPredictor",
    "Predictor",
    "PredictorName",
    "ProbabilisticClassifier",
    "RandomPredictor",
    "RandomRepresentationPredictor",
    "RepresentationPredictor",
    "predict",
    "predict_raw",
    "predictor_registry",
]
