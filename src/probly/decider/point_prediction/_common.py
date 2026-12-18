"""Common deciders that reduce representations to point predictions."""

from __future__ import annotations

from typing import Any

from flextype import flexdispatch

from probly.representation.distribution import (
    CategoricalDistributionSample,
    DistributionSample,
    GaussianDistribution,
    GaussianDistributionSample,
)
from probly.representation.sample import Sample, create_sample


@flexdispatch
def point_from_mean(representation: object) -> Any:  # noqa: ANN401
    """Reduce a representation of a regression model to its mean prediction.

    - A Gaussian distribution gives its mean.
    - A sample of Gaussian distributions gives the mean of the member means.
    - A sample of point predictions gives the mean over the members.

    Both means use the weights of the sample, if it has any.

    Args:
        representation: The representation to reduce.

    Returns:
        The point prediction of each instance, as an array of the backend of the representation.

    Raises:
        NotImplementedError: If the representation has no mean prediction, such as a sample of categorical
            distributions, for which there is :func:`~probly.decider.categorical_from_mean`.
    """
    msg = f"point_from_mean decider not supported for {type(representation).__name__}."
    raise NotImplementedError(msg)


@point_from_mean.register(GaussianDistribution)
def _gaussian_point_from_mean(representation: GaussianDistribution) -> Any:  # noqa: ANN401
    return representation.mean


@point_from_mean.register(GaussianDistributionSample)
def _gaussian_sample_point_from_mean(representation: GaussianDistributionSample) -> Any:  # noqa: ANN401
    # The members' means are point predictions, which are averaged with the weights of the sample.
    member_means = create_sample(list(representation.samples.mean), weights=representation.weights)
    return member_means.sample_mean()


@point_from_mean.register(Sample)
def _sample_point_from_mean(representation: Sample) -> Any:  # noqa: ANN401
    if isinstance(representation, CategoricalDistributionSample):
        msg = (
            "point_from_mean reduces regression representations, but got a sample of categorical distributions. "
            "Use probly.decider.categorical_from_mean for the mean distribution of a classifier."
        )
        raise NotImplementedError(msg)
    if isinstance(representation, DistributionSample):
        msg = f"point_from_mean decider not supported for a sample of {representation.sample_space.__name__}."
        raise NotImplementedError(msg)
    return representation.sample_mean()
