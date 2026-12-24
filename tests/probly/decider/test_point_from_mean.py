"""Tests for the point_from_mean decider."""

from __future__ import annotations

import numpy as np
import pytest

from probly.decider import categorical_from_mean, point_from_mean
from probly.metrics import squared_error_per_instance
from probly.representation.distribution import create_categorical_distribution, create_gaussian_distribution
from probly.representation.distribution.numpy_gaussian import NumpyGaussianDistributionSample
from probly.representation.sample import create_sample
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


def test_weights_of_the_sample_are_used() -> None:
    weights = np.array([0.5, 0.25, 0.25])
    gaussians = [create_gaussian_distribution(np.array([mean, 1.0]), np.ones(2)) for mean in (0.0, 2.0, 4.0)]
    np.testing.assert_allclose(point_from_mean(create_sample(gaussians, weights=weights)), [1.5, 1.0])
    points = [np.array([mean, 1.0]) for mean in (0.0, 2.0, 4.0)]
    np.testing.assert_allclose(point_from_mean(create_sample(points, weights=weights)), [1.5, 1.0])


def test_categorical_sample_points_to_categorical_from_mean() -> None:
    members = [create_categorical_distribution(np.array([[p, 1.0 - p]])) for p in (0.2, 0.6)]
    with pytest.raises(NotImplementedError, match="categorical_from_mean"):
        point_from_mean(create_sample(members))
    np.testing.assert_allclose(categorical_from_mean(create_sample(members)).probabilities, [[0.4, 0.6]])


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


def test_squared_error_does_not_broadcast_mismatched_shapes() -> None:
    np.testing.assert_allclose(squared_error_per_instance(np.ones(3), np.zeros((3, 1))), np.ones(3))
    for prediction, target in [((3, 2), (3,)), ((3, 2), (2, 3)), ((3,), (3, 2)), ((3,), (1,))]:
        with pytest.raises(ValueError, match="do not match predictions"):
            squared_error_per_instance(np.zeros(prediction), np.zeros(target))


def test_squared_error_rejects_samples_and_class_distributions() -> None:
    with pytest.raises(TypeError, match="needs point predictions"):
        squared_error_per_instance(create_sample([np.zeros(2), np.ones(2)]), np.zeros(2))
    with pytest.raises(TypeError, match="needs point predictions"):
        squared_error_per_instance(create_categorical_distribution(np.array([[0.5, 0.5]])), np.zeros(1))
