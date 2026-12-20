"""PyTorch tests for the point_from_mean decider."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from probly.decider import point_from_mean  # noqa: E402
from probly.representation.distribution import (  # noqa: E402
    create_categorical_distribution,
    create_gaussian_distribution,
)
from probly.representation.sample import create_sample  # noqa: E402


def test_torch_gaussian_sample_uses_the_weights_of_the_sample() -> None:
    weights = torch.tensor([0.5, 0.25, 0.25])
    gaussians = [create_gaussian_distribution(torch.tensor([mean, 1.0]), torch.ones(2)) for mean in (0.0, 2.0, 4.0)]
    torch.testing.assert_close(point_from_mean(create_sample(gaussians)), torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(point_from_mean(create_sample(gaussians, weights=weights)), torch.tensor([1.5, 1.0]))


def test_torch_categorical_sample_points_to_categorical_from_mean() -> None:
    members = [create_categorical_distribution(torch.tensor([[p, 1.0 - p]])) for p in (0.2, 0.6)]
    with pytest.raises(NotImplementedError, match="categorical_from_mean"):
        point_from_mean(create_sample(members))
