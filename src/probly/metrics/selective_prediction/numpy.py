"""NumPy implementation of the selective prediction metrics."""

from __future__ import annotations

import numpy as np

from ._common import RiskCoverageStatistics, risk_coverage_statistics


@risk_coverage_statistics.register(np.ndarray)
def numpy_risk_coverage_statistics(criterion: np.ndarray, losses: np.ndarray) -> RiskCoverageStatistics[np.ndarray]:
    """Compute the sorted risk-coverage statistics for NumPy arrays."""
    order = np.argsort(criterion, kind="stable")
    thresholds = criterion[order]
    sorted_losses = np.asarray(losses, dtype=np.result_type(losses.dtype, np.float32))[order]
    cumulative = np.concatenate([np.zeros(1, dtype=sorted_losses.dtype), np.cumsum(sorted_losses)])
    below = np.searchsorted(thresholds, thresholds, side="left")
    accepted = np.searchsorted(thresholds, thresholds, side="right")
    loss_below = cumulative[below]
    accepted_loss = cumulative[accepted]
    rank = np.arange(1, len(thresholds) + 1, dtype=sorted_losses.dtype)
    tie_mean = (accepted_loss - loss_below) / (accepted - below)
    expected_loss = loss_below + (rank - below) * tie_mean
    return RiskCoverageStatistics(thresholds, accepted.astype(sorted_losses.dtype), accepted_loss, rank, expected_loss)
