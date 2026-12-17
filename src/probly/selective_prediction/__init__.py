"""Selective prediction: predict where the model is certain and abstain where it is not.

A :func:`selective_predictor` wraps any model probly can represent, for example an ensemble, an MC-dropout
model, an evidential model or a scikit-learn estimator. It scores every prediction with an uncertainty
criterion and accepts or rejects it with a rule that is fixed or fitted on calibration data.
"""

from __future__ import annotations

from probly.lazy_types import SKLEARN_MODULE, TORCH_TENSOR

from . import selectors as selectors
from ._common import Criterion, SelectivePrediction, SelectivePredictor, inference_context, selective_predictor
from .selectors import CoverageSelector, RiskSelector, Selector, ThresholdSelector, selector


@selective_predictor.delayed_register(SKLEARN_MODULE)
def _(_: type) -> None:
    from . import sklearn as sklearn  # noqa: PLC0415


@inference_context.delayed_register(TORCH_TENSOR)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


__all__ = [
    "CoverageSelector",
    "Criterion",
    "RiskSelector",
    "SelectivePrediction",
    "SelectivePredictor",
    "Selector",
    "ThresholdSelector",
    "inference_context",
    "selective_predictor",
    "selector",
]
