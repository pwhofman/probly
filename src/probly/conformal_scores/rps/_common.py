"""RPS score implementation for ordinal classification."""

from __future__ import annotations

from flextype import flexdispatch
from ndlike.array_like import ArrayLike
import numpy as np

from probly.representation.distribution.numpy_categorical import NumpyCategoricalDistribution
from probly.representation.sample.numpy import NumpySample


@flexdispatch
def rps_score[T](probs: T, y_cal: T | None = None) -> T:
    """Compute the ranked probability score (RPS) as a nonconformity score based on :cite:`haasReliableConformal2026`.

    The classes on the last axis of ``probs`` are assumed to be in their ordinal order. With the
    predicted cumulative distribution ``F(k) = p_1 + ... + p_k`` over ``K`` classes, the score of a
    label ``y`` is ``1 / (K - 1) * sum_{k=1}^{K-1} (F(k) - 1[y <= k])^2``.

    Args:
        probs: Predicted class probabilities with the ordered classes on the last axis.
        y_cal: Optional class indices matching the batch shape of ``probs``.

    Returns:
        The scores of all classes if ``y_cal`` is ``None``, otherwise the scores of the given labels.
    """
    msg = "RPS score computation not implemented for this type."
    raise NotImplementedError(msg)


@rps_score.register(np.ndarray | ArrayLike)
def numpy_compute_rps_score(probs: np.ndarray | ArrayLike, y_cal: np.ndarray | ArrayLike | None = None) -> np.ndarray:
    """RPS Nonconformity-Scores for numpy arrays."""
    probs_np = np.asarray(probs, dtype=float)
    if probs_np.ndim < 1:
        msg = f"probs must have at least one dimension with classes on the last axis, got shape {probs_np.shape}."
        raise ValueError(msg)

    n_classes = probs_np.shape[-1]
    if n_classes < 2:
        msg = f"RPS score requires at least two classes on the last axis, got shape {probs_np.shape}."
        raise ValueError(msg)

    # cumulative probabilities F(1), ..., F(K - 1)
    cdf = np.cumsum(probs_np, axis=-1)[..., :-1]

    # A label pays F(k)^2 at every threshold below it and (1 - F(k))^2 at every other threshold.
    # All labels pay the smaller of the two. In addition, the labels above a threshold with
    # F(k) >= 0.5 pay 2 F(k) - 1 and the labels up to a threshold with F(k) < 0.5 pay 1 - 2 F(k).
    # The two running sums add non-negative terms only and one of them is exactly zero on either
    # side of the median, so the scores do not increase towards the median and do not decrease
    # after it in floating point either. Tied labels are then never reordered by rounding and
    # {y : s(x, y) <= q} is an interval for every q.
    past_median = cdf >= 0.5
    shared = np.sum(np.where(past_median, 1.0 - cdf, cdf) ** 2, axis=-1, keepdims=True)
    rise = np.cumsum(np.where(past_median, 2.0 * cdf - 1.0, 0.0), axis=-1)
    fall = np.flip(np.cumsum(np.flip(np.where(past_median, 0.0, 1.0 - 2.0 * cdf), axis=-1), axis=-1), axis=-1)

    zeros = np.zeros_like(probs_np[..., :1])
    scores = shared + np.concatenate([zeros, rise], axis=-1) + np.concatenate([fall, zeros], axis=-1)
    scores = scores / (n_classes - 1)
    if y_cal is not None:
        labels = np.asarray(y_cal, dtype=np.intp)
        if labels.shape != probs_np.shape[:-1]:
            msg = (
                "y_cal must match probs batch shape (all axes except the class axis); "
                f"got y_cal shape {labels.shape} and probs shape {probs_np.shape}."
            )
            raise ValueError(msg)
        scores = np.take_along_axis(scores, labels[..., np.newaxis], axis=-1)
        scores = np.squeeze(scores, axis=-1)
    return scores


@rps_score.register(NumpyCategoricalDistribution)
def numpy_compute_rps_score_categorical(
    probs: NumpyCategoricalDistribution, y_cal: np.ndarray | None = None
) -> np.ndarray:
    """Compute RPS scores from normalized categorical probabilities."""
    return rps_score(probs.probabilities, y_cal)


@rps_score.register(NumpySample)
def numpy_compute_rps_score_sample(probs: NumpySample, y_cal: np.ndarray | None = None) -> np.ndarray:
    """Compute memberwise RPS scores for NumPy samples."""
    return rps_score(probs.array, y_cal)
