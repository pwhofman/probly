"""Selective prediction: predict or abstain based on the uncertainty of an uncertainty-aware model.

A :func:`selective_predictor` wraps the :class:`~probly.representer.Representer` of a model that probly can represent,
e.g. an ensemble, an MC-dropout model, or a plain classifier declared with :func:`~probly.method.cast`, and accepts or
rejects each prediction with a :class:`~probly.selective_prediction.selectors.Selector`, a rule on the uncertainty
criterion.
"""

from __future__ import annotations

from probly.lazy_types import JAX_VALUE, TORCH_MODULE, TORCH_VALUE

from ._common import (
    SelectivePrediction,
    SelectivePredictor,
    _concatenate,
    _inference_context,
    selective_predictor,
)
from .selectors import Selector, selector


@_inference_context.delayed_register((TORCH_MODULE, *TORCH_VALUE))
@_concatenate.delayed_register(TORCH_VALUE)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


@_concatenate.delayed_register(JAX_VALUE)
def _(_: type) -> None:
    from . import jax as jax  # noqa: PLC0415


__all__ = [
    "SelectivePrediction",
    "SelectivePredictor",
    "Selector",
    "selective_predictor",
    "selector",
]
