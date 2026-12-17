"""Common deciders that reduce representations to point predictions."""

from __future__ import annotations

from typing import Any

from flextype import flexdispatch

from probly.representation.distribution import GaussianDistribution, GaussianDistributionSample
from probly.representation.sample import Sample


@flexdispatch
def point_from_mean(representation: object) -> Any:  # noqa: ANN401
    """Reduce a representation of a regression model to its mean prediction.

    - A Gaussian distribution gives its mean.
    - A sample of Gaussian distributions gives the mean of the member means.
    - A sample of point predictions gives the mean over the members.

    Args:
        representation: The representation to reduce.

    Returns:
        The point prediction of each instance, as an array of the backend of the representation.

    Raises:
        NotImplementedError: If the representation has no mean prediction.
    """
    msg = f"point_from_mean decider not supported for {type(representation).__name__}."
    raise NotImplementedError(msg)


@point_from_mean.register(GaussianDistribution)
def _gaussian_point_from_mean(representation: GaussianDistribution) -> Any:  # noqa: ANN401
    return representation.mean


@point_from_mean.register(GaussianDistributionSample)
def _gaussian_sample_point_from_mean(representation: GaussianDistributionSample) -> Any:  # noqa: ANN401
    return representation.samples.mean.mean(0)


@point_from_mean.register(Sample)
def _sample_point_from_mean(representation: Sample) -> Any:  # noqa: ANN401
    return representation.sample_mean()
