"""Selectors: the rules by which a selective predictor accepts or rejects predictions."""

from __future__ import annotations

from probly.lazy_types import TORCH_TENSOR

from ._common import CoverageSelector, RiskSelector, Selector, ThresholdSelector, selector, to_numpy_scores


@to_numpy_scores.delayed_register(TORCH_TENSOR)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


__all__ = [
    "CoverageSelector",
    "RiskSelector",
    "Selector",
    "ThresholdSelector",
    "selector",
    "to_numpy_scores",
]
