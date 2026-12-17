"""JAX implementation of the selective prediction metrics."""

from __future__ import annotations

import jax
from jax.core import Tracer
import jax.numpy as jnp

from ._common import RiskCoverageStatistics, risk_coverage_statistics


@risk_coverage_statistics.register((jax.Array, Tracer))
def jax_risk_coverage_statistics(criterion: jax.Array, losses: jax.Array) -> RiskCoverageStatistics[jax.Array]:
    """Compute the sorted risk-coverage statistics for JAX arrays."""
    order = jnp.argsort(criterion, stable=True)
    thresholds = criterion[order]
    dtype = jnp.result_type(losses.dtype, jnp.float32)
    sorted_losses = losses.astype(dtype)[order]
    cumulative = jnp.concatenate([jnp.zeros(1, dtype=dtype), jnp.cumsum(sorted_losses)])
    below = jnp.searchsorted(thresholds, thresholds, side="left")
    accepted = jnp.searchsorted(thresholds, thresholds, side="right")
    loss_below = cumulative[below]
    accepted_loss = cumulative[accepted]
    rank = jnp.arange(1, thresholds.shape[0] + 1, dtype=dtype)
    tie_mean = (accepted_loss - loss_below) / (accepted - below)
    expected_loss = loss_below + (rank - below) * tie_mean
    return RiskCoverageStatistics(thresholds, accepted.astype(dtype), accepted_loss, rank, expected_loss)
