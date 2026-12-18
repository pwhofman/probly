"""Backend types for static checking and lazy dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jax
    import numpy as np
    import torch

    type NativeArray = np.ndarray | torch.Tensor | jax.Array
else:
    NativeArray = object

TORCH_MODULE = "torch.nn.modules.module.Module"
TORCH_MODULE_LIST = "torch.nn.modules.container.ModuleList"
TORCH_TENSOR = "torch.Tensor"
TORCH_TENSOR_LIKE = "ndlike.torch_like.TorchLikeImplementation"

TORCH_VALUE = (TORCH_TENSOR, TORCH_TENSOR_LIKE)
"""Lazy dispatch types for PyTorch tensors and tensor-like representations."""

FLAX_MODULE = "flax.nnx.module.Module"
FLAX_LIST = "flax.nnx.helpers.List"
FLAX_VARIABLE = "flax.nnx.variablelib.Variable"
JAX_ARRAY = "jax.Array"
JAX_TRACER = "jax._src.core.Tracer"
JAX_ARRAY_LIKE = "ndlike.jax_like.JaxLikeImplementation"

JAX_VALUE = (JAX_ARRAY, JAX_ARRAY_LIKE, JAX_TRACER)
"""Lazy dispatch types for JAX arrays, array-like representations, and traced values."""

SKLEARN_MODULE = "sklearn.base.BaseEstimator"
SKLEARN_CALIBRATED_CLASSIFIER_CV = "sklearn.calibration.CalibratedClassifierCV"
SKLEARN_GAUSSIAN_PROCESS_CLASSIFIER = "sklearn.gaussian_process.GaussianProcessClassifier"
SKLEARN_GAUSSIAN_PROCESS_REGRESSOR = "sklearn.gaussian_process.GaussianProcessRegressor"

SKLEARN_ENSEMBLE_CLASSIFIER = (
    "sklearn.ensemble.RandomForestClassifier",
    "sklearn.ensemble.ExtraTreesClassifier",
    "sklearn.ensemble.BaggingClassifier",
)
"""Lazy dispatch types for scikit-learn classifiers that average exchangeable members."""

SKLEARN_ENSEMBLE_REGRESSOR = (
    "sklearn.ensemble.RandomForestRegressor",
    "sklearn.ensemble.ExtraTreesRegressor",
    "sklearn.ensemble.BaggingRegressor",
)
"""Lazy dispatch types for scikit-learn regressors that average exchangeable members."""

RIVER_ARF_CLASSIFIER = "river.forest.adaptive_random_forest.ARFClassifier"
RIVER_ARF_REGRESSOR = "river.forest.adaptive_random_forest.ARFRegressor"

LAPLACE_BASE = "laplace.baselaplace.BaseLaplace"
