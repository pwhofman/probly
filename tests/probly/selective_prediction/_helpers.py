"""Shared helpers for the selective predictor tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from probly.representation.distribution.numpy_categorical import (
    NumpyCategoricalDistributionSample,
    NumpyProbabilityCategoricalDistribution,
)
from probly.representer import Representer


def _identity(x: np.ndarray) -> np.ndarray:
    return x


class MembersRepresenter(Representer[Any, Any, Any, Any]):
    """Representer whose inputs already are the member probabilities, of shape ``(n, members, classes)``."""

    def __init__(self) -> None:
        super().__init__(_identity)
        self.calls = 0

    def represent(self, x: np.ndarray) -> NumpyCategoricalDistributionSample:
        self.calls += 1
        return NumpyCategoricalDistributionSample(array=NumpyProbabilityCategoricalDistribution(x), sample_axis=1)


class SingleRepresenter(Representer[Any, Any, Any, Any]):
    """Representer whose inputs already are class probabilities, of shape ``(n, classes)``."""

    def __init__(self) -> None:
        super().__init__(_identity)

    def represent(self, x: np.ndarray) -> NumpyProbabilityCategoricalDistribution:
        return NumpyProbabilityCategoricalDistribution(x)


class KeywordRepresenter(Representer[Any, Any, Any, Any]):
    """Representer with keyword inputs: per-instance ``weights`` and a ``mode`` that is not an array."""

    def __init__(self) -> None:
        super().__init__(_identity)
        self.seen: list[tuple[int, int, str]] = []

    def represent(self, x: np.ndarray, *, weights: np.ndarray, mode: str) -> NumpyProbabilityCategoricalDistribution:
        self.seen.append((len(x), len(weights), mode))
        probs = x * weights[:, None]
        return NumpyProbabilityCategoricalDistribution(probs / probs.sum(-1, keepdims=True))


def member_probabilities(n: int = 200, members: int = 5, classes: int = 3, seed: int = 0) -> np.ndarray:
    """Random member probabilities with instance-dependent sharpness and disagreement."""
    rng = np.random.default_rng(seed)
    sharpness = rng.uniform(0.2, 6.0, size=(n, 1, 1))
    logits = sharpness * rng.normal(size=(n, 1, classes)) + rng.normal(size=(n, members, classes))
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    return probs / probs.sum(-1, keepdims=True)


def sample_labels(probs: np.ndarray, seed: int = 1) -> np.ndarray:
    """Draw labels from the mean member distribution, so that the model is well calibrated."""
    rng = np.random.default_rng(seed)
    mean = probs.mean(1)
    return np.array([rng.choice(mean.shape[1], p=p) for p in mean])
