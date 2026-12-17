"""Metrics for selective prediction with backend dispatch for NumPy, PyTorch, and JAX.

The metrics score an uncertainty criterion by how well it ranks predictions from certain to uncertain: the
exact risk-coverage curve, its summaries AURC and AUGRC, and the risk or coverage at a single working point.
"""

from __future__ import annotations

from probly.lazy_types import JAX_VALUE, TORCH_VALUE

from . import numpy as numpy
from ._common import (
    RiskCoverageStatistics,
    augrc,
    aurc,
    coverage_at_risk,
    risk_at_coverage,
    risk_coverage_curve,
    risk_coverage_statistics,
)


@risk_coverage_statistics.delayed_register(TORCH_VALUE)
def _(_: type) -> None:
    from . import torch as torch  # noqa: PLC0415


@risk_coverage_statistics.delayed_register(JAX_VALUE)
def _(_: type) -> None:
    from . import jax as jax  # noqa: PLC0415


__all__ = [
    "RiskCoverageStatistics",
    "augrc",
    "aurc",
    "coverage_at_risk",
    "risk_at_coverage",
    "risk_coverage_curve",
    "risk_coverage_statistics",
]
