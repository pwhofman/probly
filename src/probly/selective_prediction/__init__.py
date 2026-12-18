"""Selective prediction: predict where the model is certain and abstain where it is not.

A :func:`selective_predictor` wraps any model probly can represent, for example an ensemble, an MC-dropout
model, an evidential model or a scikit-learn estimator. It scores every prediction with an uncertainty
criterion and accepts or rejects it with a rule that is fixed or fitted on calibration data.
"""

from __future__ import annotations

from probly.lazy_types import JAX_VALUE, SKLEARN_MODULE, TORCH_MODULE, TORCH_VALUE

from . import selectors as selectors
from ._common import (
    SelectivePrediction,
    SelectivePredictor,
    _concatenate,
    _to_numpy,
    selective_predictor,
    selective_predictor_generator,
)
from .selectors import CoverageSelector, RiskSelector, Selector, ThresholdSelector, selector


@selective_predictor_generator.delayed_register(SKLEARN_MODULE)
def _(_: type) -> None:
    from . import sklearn as sklearn  # noqa: PLC0415


@selective_predictor_generator.delayed_register(TORCH_MODULE)
@_concatenate.delayed_register(TORCH_VALUE)
@_to_numpy.delayed_register(TORCH_VALUE)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


@_concatenate.delayed_register(JAX_VALUE)
def _(_: type) -> None:
    from . import jax as jax  # noqa: PLC0415


__all__ = [
    "CoverageSelector",
    "RiskSelector",
    "SelectivePrediction",
    "SelectivePredictor",
    "Selector",
    "ThresholdSelector",
    "selective_predictor",
    "selector",
    "selectors",
]
