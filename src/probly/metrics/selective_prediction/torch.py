"""PyTorch implementation of the selective prediction metrics."""

from __future__ import annotations

import torch

from ._common import RiskCoverageStatistics, risk_coverage_statistics


@risk_coverage_statistics.register(torch.Tensor)
def torch_risk_coverage_statistics(
    criterion: torch.Tensor, losses: torch.Tensor
) -> RiskCoverageStatistics[torch.Tensor]:
    """Compute the sorted risk-coverage statistics for PyTorch tensors."""
    order = torch.argsort(criterion, stable=True)
    thresholds = criterion[order].contiguous()
    dtype = losses.dtype if losses.is_floating_point() else torch.get_default_dtype()
    sorted_losses = losses.to(dtype)[order]
    cumulative = torch.cat([sorted_losses.new_zeros(1), torch.cumsum(sorted_losses, dim=0)])
    below = torch.searchsorted(thresholds, thresholds, side="left")
    accepted = torch.searchsorted(thresholds, thresholds, side="right")
    loss_below = cumulative[below]
    accepted_loss = cumulative[accepted]
    rank = torch.arange(1, len(thresholds) + 1, dtype=dtype, device=losses.device)
    tie_mean = (accepted_loss - loss_below) / (accepted - below)
    expected_loss = loss_below + (rank - below) * tie_mean
    return RiskCoverageStatistics(thresholds, accepted.to(dtype), accepted_loss, rank, expected_loss)
