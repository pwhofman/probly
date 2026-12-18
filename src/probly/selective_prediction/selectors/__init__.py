"""Selectors: the rules by which a selective predictor accepts or rejects predictions."""

from __future__ import annotations

from probly.lazy_types import TORCH_VALUE

from ._common import CoverageSelector, RiskSelector, Selector, ThresholdSelector, _to_numpy_scores, selector


@_to_numpy_scores.delayed_register(TORCH_VALUE)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


__all__ = [
    "CoverageSelector",
    "RiskSelector",
    "Selector",
    "ThresholdSelector",
    "selector",
]
