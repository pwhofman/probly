"""Tests for the scoring-rule decomposition on NumPy representations."""

from __future__ import annotations

import numpy as np
import pytest

from probly.metrics import (
    brier_loss,
    brier_loss_per_instance,
    log_loss_per_instance,
    spherical_loss_per_instance,
    squared_error_per_instance,
    zero_one_loss_per_instance,
)
from probly.quantification import (
    DirichletZeroOneDecomposition,
    PointSampleVarianceDecomposition,
    SecondOrderEntropyDecomposition,
    SecondOrderScoringRuleDecomposition,
    SecondOrderVarianceDecomposition,
    SecondOrderZeroOneDecomposition,
    scoring_rule_decomposition,
)
from probly.representation.distribution import create_bernoulli_distribution, create_gaussian_distribution
from probly.representation.distribution.numpy_categorical import (
    NumpyCategoricalDistributionSample,
    NumpyProbabilityCategoricalDistribution,
)
from probly.representation.distribution.numpy_dirichlet import NumpyDirichletDistribution
from probly.representation.distribution.numpy_gaussian import NumpyGaussianDistributionSample
from probly.representation.sample import create_sample
from probly.representation.sample.numpy import NumpySample

_PROBS = np.array(
    [
        [[0.70, 0.20, 0.10], [0.15, 0.35, 0.50]],
        [[0.60, 0.30, 0.10], [0.20, 0.30, 0.50]],
        [[0.80, 0.10, 0.10], [0.10, 0.40, 0.50]],
    ],
    dtype=float,
)


def _sample() -> NumpyCategoricalDistributionSample:
    return NumpyCategoricalDistributionSample(
        array=NumpyProbabilityCategoricalDistribution(_PROBS),
        sample_axis=0,
    )


def test_log_loss_matches_entropy_decomposition() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), log_loss_per_instance)
    ent = SecondOrderEntropyDecomposition(_sample())
    np.testing.assert_allclose(sr.total, ent.total, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sr.aleatoric, ent.aleatoric, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sr.epistemic, ent.epistemic, rtol=1e-10, atol=1e-12)


def test_log_loss_matches_entropy_with_zero_probabilities() -> None:
    # theta_bar stays positive, but individual members put exact zero mass on some classes;
    # the 0 log 0 = 0 convention must keep the decomposition finite and equal to entropy.
    probs = np.array(
        [
            [[1.00, 0.00, 0.00], [0.50, 0.50, 0.00]],
            [[0.20, 0.50, 0.30], [0.10, 0.30, 0.60]],
        ],
        dtype=float,
    )
    sample = NumpyCategoricalDistributionSample(array=NumpyProbabilityCategoricalDistribution(probs), sample_axis=0)
    sr = SecondOrderScoringRuleDecomposition(sample, log_loss_per_instance)
    ent = SecondOrderEntropyDecomposition(sample)
    assert np.all(np.isfinite(np.asarray(sr.total)))
    assert np.all(np.isfinite(np.asarray(sr.aleatoric)))
    np.testing.assert_allclose(sr.total, ent.total, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sr.aleatoric, ent.aleatoric, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sr.epistemic, ent.epistemic, rtol=1e-10, atol=1e-12)


def test_zero_one_loss_matches_zero_one_decomposition() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), zero_one_loss_per_instance)
    zo = SecondOrderZeroOneDecomposition(_sample())
    np.testing.assert_allclose(sr.total, zo.total, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr.aleatoric, zo.aleatoric, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr.epistemic, zo.epistemic, rtol=1e-12, atol=1e-12)


def test_brier_loss_matches_gini_closed_form() -> None:
    mean = _PROBS.mean(axis=0)
    tu = 1.0 - np.sum(mean**2, axis=-1)
    au = np.mean(1.0 - np.sum(_PROBS**2, axis=-1), axis=0)
    sr = SecondOrderScoringRuleDecomposition(_sample(), brier_loss_per_instance)
    np.testing.assert_allclose(sr.total, tu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr.aleatoric, au, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr.epistemic, tu - au, rtol=1e-12, atol=1e-12)


def test_spherical_loss_matches_closed_form_and_is_additive() -> None:
    mean = _PROBS.mean(axis=0)
    tu = 1.0 - np.sqrt(np.sum(mean**2, axis=-1))
    au = np.mean(1.0 - np.sqrt(np.sum(_PROBS**2, axis=-1)), axis=0)
    sr = SecondOrderScoringRuleDecomposition(_sample(), spherical_loss_per_instance)
    np.testing.assert_allclose(sr.total, tu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr.aleatoric, au, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr.total, sr.aleatoric + sr.epistemic, rtol=1e-12, atol=1e-12)
    assert np.all(sr.epistemic >= -1e-12)


def test_averaged_rule_is_rejected() -> None:
    # An averaged metric collapses the batch to one number, which would silently broadcast through the decomposition.
    sr = SecondOrderScoringRuleDecomposition(_sample(), brier_loss)
    with pytest.raises(ValueError, match="one loss per instance"):
        _ = sr.total


# scoring_rule_decomposition: the decomposition matched to a task loss


def test_categorical_sample_zero_one_loss() -> None:
    decomposition = scoring_rule_decomposition(_sample(), zero_one_loss_per_instance)
    assert isinstance(decomposition, SecondOrderZeroOneDecomposition)
    np.testing.assert_allclose(decomposition.total, 1.0 - _PROBS.mean(0).max(-1))
    np.testing.assert_allclose(decomposition.aleatoric, (1.0 - _PROBS.max(-1)).mean(0))


@pytest.mark.parametrize("loss", [log_loss_per_instance, brier_loss_per_instance])
def test_categorical_sample_other_scoring_rules(loss: object) -> None:
    decomposition = scoring_rule_decomposition(_sample(), loss)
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
    # Diffuse Dirichlets: their epistemic part is far larger than the noise of its Monte-Carlo estimate.
    alphas = np.array([[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])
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
    assert isinstance(decomposition, PointSampleVarianceDecomposition)
    assert [notion.__name__ for notion in decomposition.components] == ["TotalUncertainty", "EpistemicUncertainty"]
    np.testing.assert_allclose(decomposition.total, [2 / 3, 0.0])
    np.testing.assert_allclose(decomposition.epistemic, [2 / 3, 0.0])
    with pytest.raises(KeyError):
        decomposition["aleatoric"]
    with pytest.raises(NotImplementedError, match="zero_one_loss_per_instance"):
        scoring_rule_decomposition(sample, zero_one_loss_per_instance)


def test_gaussian_sample_squared_error_follows_law_of_total_variance() -> None:
    means = np.array([[0.0, 1.0], [2.0, 1.0]])
    gaussians = [create_gaussian_distribution(mean, np.array([1.0, 4.0])) for mean in means]
    sample = NumpyGaussianDistributionSample.from_iterable(gaussians, sample_axis=0)
    decomposition = scoring_rule_decomposition(sample, squared_error_per_instance)
    assert isinstance(decomposition, SecondOrderVarianceDecomposition)
    np.testing.assert_allclose(decomposition.aleatoric, [1.0, 4.0])
    np.testing.assert_allclose(decomposition.epistemic, [1.0, 0.0])
    np.testing.assert_allclose(decomposition.total, [2.0, 4.0])


def test_categorical_sample_accepts_a_custom_scoring_rule() -> None:
    def pseudo_spherical_loss(y_prob: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        norm = np.sum(y_prob**3, axis=-1, keepdims=True) ** (1 / 3)
        return np.sum(y_true * (1.0 - y_prob**2 / norm**2), axis=-1)

    decomposition = scoring_rule_decomposition(_sample(), pseudo_spherical_loss)
    assert isinstance(decomposition, SecondOrderScoringRuleDecomposition)
    mean = _PROBS.mean(0)
    np.testing.assert_allclose(decomposition.total, 1.0 - np.sum(mean**3, axis=-1) ** (1 / 3))
    np.testing.assert_allclose(decomposition.total, decomposition.aleatoric + decomposition.epistemic)
    assert (np.asarray(decomposition.epistemic) > 0).all()


def test_categorical_sample_rejects_regression_losses_and_non_callables() -> None:
    with pytest.raises(NotImplementedError, match="squared_error_per_instance"):
        scoring_rule_decomposition(_sample(), squared_error_per_instance)
    with pytest.raises(NotImplementedError, match="induces no uncertainty decomposition"):
        scoring_rule_decomposition(_sample(), "log")
    with pytest.raises(ValueError, match="one loss per instance"):
        _ = scoring_rule_decomposition(_sample(), brier_loss).total


def test_single_categorical_rejects_unknown_rules() -> None:
    distribution = NumpyProbabilityCategoricalDistribution(_PROBS[0])
    with pytest.raises(NotImplementedError, match="induces no uncertainty decomposition"):
        scoring_rule_decomposition(distribution, lambda y_prob, y_true: (y_prob * y_true).sum(-1))
    with pytest.raises(NotImplementedError, match="squared_error_per_instance"):
        scoring_rule_decomposition(distribution, squared_error_per_instance)


_BERNOULLI = np.array([[0.9, 0.2, 0.5], [0.7, 0.4, 0.5], [0.8, 0.9, 0.5]])


@pytest.mark.parametrize(
    "loss",
    [zero_one_loss_per_instance, log_loss_per_instance, brier_loss_per_instance, spherical_loss_per_instance],
)
def test_bernoulli_sample_is_decomposed_as_two_class_categorical(loss: object) -> None:
    bernoulli = create_sample([create_bernoulli_distribution(member) for member in _BERNOULLI])
    two_class = np.stack([1.0 - _BERNOULLI, _BERNOULLI], axis=-1)
    categorical = create_sample([NumpyProbabilityCategoricalDistribution(member) for member in two_class])

    decomposition = scoring_rule_decomposition(bernoulli, loss)
    expected = scoring_rule_decomposition(categorical, loss)

    assert np.asarray(decomposition.total).shape == (3,)
    for notion in ("total", "aleatoric", "epistemic"):
        np.testing.assert_allclose(decomposition[notion], expected[notion])
    assert (np.asarray(decomposition.epistemic) >= -1e-12).all()
    assert np.asarray(decomposition.epistemic)[1] > 0.05
    assert np.asarray(decomposition.epistemic)[2] == pytest.approx(0.0, abs=1e-12)


def test_bernoulli_sample_keeps_its_weights() -> None:
    members = [create_bernoulli_distribution(member) for member in _BERNOULLI]
    weights = np.array([0.5, 0.25, 0.25])
    decomposition = scoring_rule_decomposition(create_sample(members, weights=weights), zero_one_loss_per_instance)
    mean = weights @ _BERNOULLI
    np.testing.assert_allclose(decomposition.total, 1.0 - np.maximum(mean, 1.0 - mean))


def test_single_bernoulli_gives_total_only() -> None:
    total = scoring_rule_decomposition(create_bernoulli_distribution(_BERNOULLI[0]), brier_loss_per_instance).total
    np.testing.assert_allclose(total, 2 * _BERNOULLI[0] * (1 - _BERNOULLI[0]))


def test_unknown_representation_raises() -> None:
    with pytest.raises(NotImplementedError, match="induces no uncertainty decomposition of object"):
        scoring_rule_decomposition(object(), zero_one_loss_per_instance)
