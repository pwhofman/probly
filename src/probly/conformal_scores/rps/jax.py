"""JAX implementation for RPS scores."""

from __future__ import annotations

from jax import Array
from jax.core import Tracer
import jax.numpy as jnp

from probly.representation.distribution.jax_categorical import JaxCategoricalDistribution
from probly.representation.sample.jax import JaxSample

from ._common import rps_score


@rps_score.register((Array, Tracer))
def jax_compute_rps_score(probs: Array, y_cal: Array | None = None) -> Array:
    """RPS Nonconformity-Scores for JAX arrays."""
    probs_jnp = jnp.asarray(probs, dtype=float)
    if probs_jnp.ndim < 1:
        msg = f"probs must have at least one dimension with classes on the last axis, got shape {probs_jnp.shape}."
        raise ValueError(msg)

    n_classes = probs_jnp.shape[-1]
    if n_classes < 2:
        msg = f"RPS score requires at least two classes on the last axis, got shape {probs_jnp.shape}."
        raise ValueError(msg)

    # cumulative probabilities F(1), ..., F(K - 1)
    cdf = jnp.cumsum(probs_jnp, axis=-1)[..., :-1]

    # a label pays F(k)^2 at every threshold below it and (1 - F(k))^2 at every other threshold
    below = jnp.cumsum(cdf**2, axis=-1)
    above = jnp.flip(jnp.cumsum(jnp.flip((1.0 - cdf) ** 2, axis=-1), axis=-1), axis=-1)

    zeros = jnp.zeros_like(probs_jnp[..., :1])
    scores = (jnp.concatenate([zeros, below], axis=-1) + jnp.concatenate([above, zeros], axis=-1)) / (n_classes - 1)
    if y_cal is not None:
        labels = jnp.asarray(y_cal, dtype=jnp.int32)
        if labels.shape != probs_jnp.shape[:-1]:
            msg = (
                "y_cal must match probs batch shape (all axes except the class axis); "
                f"got y_cal shape {labels.shape} and probs shape {probs_jnp.shape}."
            )
            raise ValueError(msg)
        scores = jnp.take_along_axis(scores, labels[..., None], axis=-1)
        scores = jnp.squeeze(scores, axis=-1)
    return scores


@rps_score.register(JaxSample)
def _(probs: JaxSample, y_cal: Array | None = None) -> Array:
    """Compute RPS scores for JAX samples."""
    return rps_score(probs.array, y_cal)


@rps_score.register(JaxCategoricalDistribution)
def _(probs: JaxCategoricalDistribution, y_cal: Array | None = None) -> Array:
    """Compute RPS scores for JAX categorical distributions."""
    return rps_score(probs.probabilities, y_cal)
