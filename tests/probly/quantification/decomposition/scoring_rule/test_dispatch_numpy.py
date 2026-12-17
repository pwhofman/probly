"""Tests for the loss-matched ``scoring_rule_decomposition`` dispatch on NumPy representations."""

from __future__ import annotations

import numpy as np
import pytest

from probly.metrics import (
    brier_loss_per_instance,
    log_loss_per_instance,
    squared_error_per_instance,
    zero_one_loss_per_instance,
)
from probly.quantification import (
    DirichletZeroOneDecomposition,
    SecondOrderScoringRuleDecomposition,
    SecondOrderVarianceDecomposition,
    SecondOrderZeroOneDecomposition,
    scoring_rule_decomposition,
)
from probly.representation.distribution import create_gaussian_distribution
from probly.representation.distribution.numpy_categorical import (
    NumpyCategoricalDistributionSample,
    NumpyProbabilityCategoricalDistribution,
)
from probly.representation.distribution.numpy_dirichlet import NumpyDirichletDistribution
from probly.representation.distribution.numpy_gaussian import NumpyGaussianDistributionSample
from probly.representation.sample.numpy import NumpySample

_PROBS = np.array(
    [
        [[0.70, 0.20, 0.10], [0.15, 0.35, 0.50]],
        [[0.60, 0.30, 0.10], [0.20, 0.30, 0.50]],
        [[0.80, 0.10, 0.10], [0.10, 0.40, 0.50]],
    ],
)


def _categorical_sample() -> NumpyCategoricalDistributionSample:
    return NumpyCategoricalDistributionSample(array=NumpyProbabilityCategoricalDistribution(_PROBS), sample_axis=0)


def test_categorical_sample_zero_one_loss() -> None:
    decomposition = scoring_rule_decomposition(_categorical_sample(), zero_one_loss_per_instance)
    assert isinstance(decomposition, SecondOrderZeroOneDecomposition)
    np.testing.assert_allclose(decomposition.total, 1.0 - _PROBS.mean(0).max(-1))
    np.testing.assert_allclose(decomposition.aleatoric, (1.0 - _PROBS.max(-1)).mean(0))


@pytest.mark.parametrize("loss", [log_loss_per_instance, brier_loss_per_instance])
def test_categorical_sample_other_scoring_rules(loss: object) -> None:
    decomposition = scoring_rule_decomposition(_categorical_sample(), loss)
    assert isinstance(decomposition, SecondOrderScoringRuleDecomposition)
    np.testing.assert_allclose(decomposition.total, decomposition.aleatoric + decomposition.epistemic)


def test_single_categorical_gives_total_only() -> None:
    distribution = NumpyProbabilityCategoricalDistribution(_PROBS[0])
    decomposition = scoring_rule_decomposition(distribution, zero_one_loss_per_instance)
    assert [notion.__name__ for notion in decomposition.components] == ["TotalUncertainty"]
    np.testing.assert_allclose(decomposition.total, 1.0 - _PROBS[0].max(-1))
    entropy = scoring_rule_decomposition(distribution, log_loss_per_instance).total
    np.testing.assert_allclose(entropy, -(_PROBS[0] * np.log(_PROBS[0])).sum(-1))


def test_dirichlet_zero_one_loss() -> None:
    alphas = np.array([[5.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    decomposition = scoring_rule_decomposition(NumpyDirichletDistribution(alphas), zero_one_loss_per_instance)
    assert isinstance(decomposition, DirichletZeroOneDecomposition)
    np.testing.assert_allclose(decomposition.total, 1.0 - (alphas / alphas.sum(-1, keepdims=True)).max(-1))
    assert decomposition.epistemic.shape == (2,)
    assert (np.asarray(decomposition.epistemic) > 0).all()
    with pytest.raises(NotImplementedError, match="log_loss_per_instance"):
        scoring_rule_decomposition(NumpyDirichletDistribution(alphas), log_loss_per_instance)


def test_gaussian_squared_error_is_variance() -> None:
    gaussian = create_gaussian_distribution(np.array([0.0, 1.0]), np.array([0.5, 2.0]))
    decomposition = scoring_rule_decomposition(gaussian, squared_error_per_instance)
    assert [notion.__name__ for notion in decomposition.components] == ["TotalUncertainty"]
    np.testing.assert_allclose(decomposition.total, [0.5, 2.0])
    with pytest.raises(NotImplementedError, match="zero_one_loss_per_instance"):
        scoring_rule_decomposition(gaussian, zero_one_loss_per_instance)


def test_point_sample_squared_error_is_all_epistemic() -> None:
    predictions = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    sample = NumpySample(array=predictions, sample_axis=1)
    decomposition = scoring_rule_decomposition(sample, squared_error_per_instance)
    assert isinstance(decomposition, SecondOrderVarianceDecomposition)
    np.testing.assert_allclose(decomposition.total, [2 / 3, 0.0])
    np.testing.assert_allclose(decomposition.aleatoric, [0.0, 0.0])
    with pytest.raises(NotImplementedError, match="zero_one_loss_per_instance"):
        scoring_rule_decomposition(sample, zero_one_loss_per_instance)


def test_gaussian_sample_squared_error_follows_law_of_total_variance() -> None:
    means = np.array([[0.0, 1.0], [2.0, 1.0]])
    gaussians = [create_gaussian_distribution(mean, np.array([1.0, 4.0])) for mean in means]
    sample = NumpyGaussianDistributionSample.from_iterable(gaussians, sample_axis=0)
    decomposition = scoring_rule_decomposition(sample, squared_error_per_instance)
    np.testing.assert_allclose(decomposition.aleatoric, [1.0, 4.0])
    np.testing.assert_allclose(decomposition.epistemic, [1.0, 0.0])
    np.testing.assert_allclose(decomposition.total, [2.0, 4.0])


def test_categorical_sample_rejects_unknown_and_regression_losses() -> None:
    with pytest.raises(NotImplementedError, match="squared_error_per_instance"):
        scoring_rule_decomposition(_categorical_sample(), squared_error_per_instance)
    with pytest.raises(NotImplementedError, match="induces no uncertainty decomposition"):
        scoring_rule_decomposition(_categorical_sample(), lambda decision, y: decision + y)


def test_unknown_representation_raises() -> None:
    with pytest.raises(NotImplementedError, match="induces no uncertainty decomposition of object"):
        scoring_rule_decomposition(object(), zero_one_loss_per_instance)
