"""RPS score computation for PyTorch tensors."""

from __future__ import annotations

import torch

from probly.representation.distribution.torch_categorical import TorchCategoricalDistribution
from probly.representation.sample.torch import TorchSample

from ._common import rps_score


@rps_score.register(torch.Tensor)
def torch_compute_rps_score(probs: torch.Tensor, y_cal: torch.Tensor | None = None) -> torch.Tensor:
    """RPS Nonconformity-Scores for PyTorch tensors."""
    probs_torch = torch.as_tensor(probs, dtype=torch.float)
    if probs_torch.ndim < 1:
        msg = (
            "probs must have at least one dimension with classes on the last axis, "
            f"got shape {tuple(probs_torch.shape)}."
        )
        raise ValueError(msg)

    n_classes = probs_torch.shape[-1]
    if n_classes < 2:
        msg = f"RPS score requires at least two classes on the last axis, got shape {tuple(probs_torch.shape)}."
        raise ValueError(msg)

    # cumulative probabilities F(1), ..., F(K - 1)
    cdf = torch.cumsum(probs_torch, dim=-1)[..., :-1]

    # a label pays F(k)^2 at every threshold below it and (1 - F(k))^2 at every other threshold
    below = torch.cumsum(cdf**2, dim=-1)
    above = torch.flip(torch.cumsum(torch.flip((1.0 - cdf) ** 2, dims=(-1,)), dim=-1), dims=(-1,))

    zeros = torch.zeros_like(probs_torch[..., :1])
    scores = (torch.cat([zeros, below], dim=-1) + torch.cat([above, zeros], dim=-1)) / (n_classes - 1)
    if y_cal is not None:
        labels = torch.as_tensor(y_cal, device=probs_torch.device, dtype=torch.long)
        if tuple(labels.shape) != tuple(probs_torch.shape[:-1]):
            msg = (
                "y_cal must match probs batch shape (all axes except the class axis); "
                f"got y_cal shape {tuple(labels.shape)} and probs shape {tuple(probs_torch.shape)}."
            )
            raise ValueError(msg)
        scores = torch.gather(scores, -1, labels.unsqueeze(-1))
        scores = scores.squeeze(-1)
    return scores


@rps_score.register(TorchSample)
def torch_compute_rps_score_sample(probs: TorchSample, y_cal: torch.Tensor | None = None) -> torch.Tensor:
    """Compute the RPS score for torch samples."""
    return rps_score(probs.tensor, y_cal)


@rps_score.register(TorchCategoricalDistribution)
def torch_compute_rps_score_categorical(
    probs: TorchCategoricalDistribution, y_cal: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute the RPS score for torch categorical distributions."""
    return rps_score(probs.probabilities, y_cal)
