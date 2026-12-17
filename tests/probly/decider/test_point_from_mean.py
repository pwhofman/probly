"""Tests for the point_from_mean decider."""

from __future__ import annotations

import numpy as np
import pytest

from probly.decider import point_from_mean
from probly.metrics import squared_error_per_instance
from probly.representation.distribution import create_categorical_distribution, create_gaussian_distribution
from probly.representation.distribution.numpy_gaussian import NumpyGaussianDistributionSample
from probly.representation.sample.numpy import NumpySample


def test_gaussian_gives_its_mean() -> None:
    gaussian = create_gaussian_distribution(np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    np.testing.assert_allclose(point_from_mean(gaussian), [1.0, 2.0])


def test_gaussian_sample_gives_mean_of_member_means() -> None:
    gaussians = [create_gaussian_distribution(np.array([mean, 1.0]), np.ones(2)) for mean in (0.0, 2.0)]
    sample = NumpyGaussianDistributionSample.from_iterable(gaussians, sample_axis=0)
    np.testing.assert_allclose(point_from_mean(sample), [1.0, 1.0])


def test_point_sample_gives_mean_over_members() -> None:
    sample = NumpySample(array=np.array([[1.0, 3.0], [2.0, 4.0]]), sample_axis=1)
    np.testing.assert_allclose(point_from_mean(sample), [2.0, 3.0])


def test_unsupported_representation_raises() -> None:
    with pytest.raises(NotImplementedError, match="point_from_mean"):
        point_from_mean(create_categorical_distribution(np.array([[0.5, 0.5]])))


def test_squared_error_per_instance() -> None:
    np.testing.assert_allclose(squared_error_per_instance(np.array([1.0, 2.0]), np.array([0.0, 4.0])), [1.0, 4.0])
    # A trailing output axis of size one is matched to flat targets, and several outputs are summed.
    np.testing.assert_allclose(squared_error_per_instance(np.array([[1.0], [2.0]]), np.array([0.0, 4.0])), [1.0, 4.0])
    multi = squared_error_per_instance(np.array([[1.0, 1.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 2.0]]))
    np.testing.assert_allclose(multi, [2.0, 4.0])
    gaussian = create_gaussian_distribution(np.array([1.0, 2.0]), np.ones(2))
    np.testing.assert_allclose(squared_error_per_instance(gaussian, np.array([0.0, 4.0])), [1.0, 4.0])
