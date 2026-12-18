"""Tests for the scoring-rule decomposition on PyTorch representations."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch

from probly.metrics import (
    brier_loss,
    brier_loss_per_instance,
    log_loss_per_instance,
    spherical_loss_per_instance,
    squared_error_per_instance,
    zero_one_loss_per_instance,
)
from probly.quantification import (
    PointSampleVarianceDecomposition,
    SecondOrderEntropyDecomposition,
    SecondOrderScoringRuleDecomposition,
    SecondOrderZeroOneDecomposition,
    scoring_rule_decomposition,
)
from probly.representation.distribution import (
    create_bernoulli_distribution,
    create_categorical_distribution,
    create_gaussian_distribution,
)
from probly.representation.distribution.torch_categorical import (
    TorchCategoricalDistributionSample,
    TorchProbabilityCategoricalDistribution,
)
from probly.representation.distribution.torch_dirichlet import TorchDirichletDistribution
from probly.representation.sample import create_sample
from probly.representation.sample.torch import TorchSample

_PROBS = torch.tensor(
    [
        [[0.70, 0.20, 0.10], [0.15, 0.35, 0.50]],
        [[0.60, 0.30, 0.10], [0.20, 0.30, 0.50]],
        [[0.80, 0.10, 0.10], [0.10, 0.40, 0.50]],
    ],
    dtype=torch.float64,
)


def _sample() -> TorchCategoricalDistributionSample:
    return TorchCategoricalDistributionSample(
        tensor=TorchProbabilityCategoricalDistribution(_PROBS),
        sample_dim=0,
    )


def test_torch_log_loss_matches_entropy_decomposition() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), log_loss_per_instance)
    ent = SecondOrderEntropyDecomposition(_sample())
    assert torch.allclose(sr.total, ent.total, rtol=1e-10, atol=1e-12)
    assert torch.allclose(sr.aleatoric, ent.aleatoric, rtol=1e-10, atol=1e-12)
    assert torch.allclose(sr.epistemic, ent.epistemic, rtol=1e-10, atol=1e-12)


def test_torch_log_loss_matches_entropy_with_zero_probabilities() -> None:
    # theta_bar stays positive, but individual members put exact zero mass on some classes;
    # the 0 log 0 = 0 convention must keep the decomposition finite and equal to entropy.
    probs = torch.tensor(
        [
            [[1.00, 0.00, 0.00], [0.50, 0.50, 0.00]],
            [[0.20, 0.50, 0.30], [0.10, 0.30, 0.60]],
        ],
        dtype=torch.float64,
    )
    sample = TorchCategoricalDistributionSample(tensor=TorchProbabilityCategoricalDistribution(probs), sample_dim=0)
    sr = SecondOrderScoringRuleDecomposition(sample, log_loss_per_instance)
    ent = SecondOrderEntropyDecomposition(sample)
    assert torch.all(torch.isfinite(sr.total))
    assert torch.all(torch.isfinite(sr.aleatoric))
    assert torch.allclose(sr.total, ent.total, rtol=1e-10, atol=1e-12)
    assert torch.allclose(sr.aleatoric, ent.aleatoric, rtol=1e-10, atol=1e-12)
    assert torch.allclose(sr.epistemic, ent.epistemic, rtol=1e-10, atol=1e-12)


def test_torch_zero_one_loss_matches_zero_one_decomposition() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), zero_one_loss_per_instance)
    zo = SecondOrderZeroOneDecomposition(_sample())
    assert torch.allclose(sr.total, zo.total, rtol=1e-12, atol=1e-12)
    assert torch.allclose(sr.aleatoric, zo.aleatoric, rtol=1e-12, atol=1e-12)
    assert torch.allclose(sr.epistemic, zo.epistemic, rtol=1e-12, atol=1e-12)


def test_torch_brier_loss_matches_gini_closed_form() -> None:
    mean = _PROBS.mean(dim=0)
    tu = 1.0 - torch.sum(mean**2, dim=-1)
    au = torch.mean(1.0 - torch.sum(_PROBS**2, dim=-1), dim=0)
    sr = SecondOrderScoringRuleDecomposition(_sample(), brier_loss_per_instance)
    assert torch.allclose(sr.total, tu, rtol=1e-12, atol=1e-12)
    assert torch.allclose(sr.aleatoric, au, rtol=1e-12, atol=1e-12)


def test_torch_spherical_loss_is_additive_and_nonnegative_eu() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), spherical_loss_per_instance)
    assert torch.allclose(sr.total, sr.aleatoric + sr.epistemic, rtol=1e-12, atol=1e-12)
    assert torch.all(sr.epistemic >= -1e-12)


def test_torch_notion_indexing_matches_properties() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), brier_loss_per_instance)
    assert torch.allclose(sr["tu"], sr.total)
    assert torch.allclose(sr["au"], sr.aleatoric)
    assert torch.allclose(sr["eu"], sr.epistemic)


def test_torch_averaged_rule_is_rejected() -> None:
    sr = SecondOrderScoringRuleDecomposition(_sample(), brier_loss)
    with pytest.raises(ValueError, match="one loss per instance"):
        _ = sr.aleatoric


# scoring_rule_decomposition: the decomposition matched to a task loss


def test_torch_categorical_sample_zero_one_loss() -> None:
    probabilities = torch.tensor([[[0.7, 0.3], [0.4, 0.6]], [[0.9, 0.1], [0.6, 0.4]]])
    sample = create_sample([create_categorical_distribution(member) for member in probabilities])
    decomposition = scoring_rule_decomposition(sample, zero_one_loss_per_instance)
    torch.testing.assert_close(decomposition.total, torch.tensor([0.2, 0.5]))
    torch.testing.assert_close(decomposition.aleatoric, torch.tensor([0.2, 0.4]))
    torch.testing.assert_close(decomposition.epistemic, torch.tensor([0.0, 0.1]), atol=1e-6, rtol=0)


def test_torch_single_categorical_and_dirichlet() -> None:
    distribution = create_categorical_distribution(torch.tensor([[0.7, 0.3], [0.5, 0.5]]))
    total = scoring_rule_decomposition(distribution, zero_one_loss_per_instance).total
    torch.testing.assert_close(total, torch.tensor([0.3, 0.5]))
    dirichlet = TorchDirichletDistribution(torch.tensor([[8.0, 2.0], [1.0, 1.0]]))
    decomposition = scoring_rule_decomposition(dirichlet, zero_one_loss_per_instance)
    torch.testing.assert_close(decomposition.total, torch.tensor([0.2, 0.5]))
    assert decomposition.epistemic.shape == (2,)


def test_torch_regression_representations() -> None:
    gaussian = create_gaussian_distribution(torch.zeros(3), torch.tensor([1.0, 2.0, 3.0]))
    total = scoring_rule_decomposition(gaussian, squared_error_per_instance).total
    torch.testing.assert_close(total, torch.tensor([1.0, 2.0, 3.0]))
    sample = TorchSample(tensor=torch.tensor([[1.0, 3.0], [2.0, 2.0]]), sample_dim=1)
    decomposition = scoring_rule_decomposition(sample, squared_error_per_instance)
    assert isinstance(decomposition, PointSampleVarianceDecomposition)
    torch.testing.assert_close(decomposition.total, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(decomposition.epistemic, torch.tensor([1.0, 0.0]))
    with pytest.raises(KeyError):
        decomposition["aleatoric"]


@pytest.mark.parametrize(
    "loss",
    [zero_one_loss_per_instance, log_loss_per_instance, brier_loss_per_instance, spherical_loss_per_instance],
)
def test_torch_bernoulli_sample_is_decomposed_as_two_class_categorical(loss: object) -> None:
    probabilities = torch.tensor([[0.9, 0.2, 0.5], [0.7, 0.4, 0.5], [0.8, 0.9, 0.5]])
    bernoulli = create_sample([create_bernoulli_distribution(member) for member in probabilities])
    two_class = torch.stack([1.0 - probabilities, probabilities], dim=-1)
    categorical = create_sample([create_categorical_distribution(member) for member in two_class])

    decomposition = scoring_rule_decomposition(bernoulli, loss)
    expected = scoring_rule_decomposition(categorical, loss)

    assert decomposition.total.shape == (3,)
    for notion in ("total", "aleatoric", "epistemic"):
        torch.testing.assert_close(decomposition[notion], expected[notion])
    assert (decomposition.epistemic >= -1e-6).all()
    assert decomposition.epistemic[1] > 0.05


def test_torch_categorical_sample_accepts_a_custom_scoring_rule() -> None:
    def pseudo_spherical_loss(y_prob: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        norm = torch.sum(y_prob**3, dim=-1, keepdim=True) ** (1 / 3)
        return torch.sum(y_true * (1.0 - y_prob**2 / norm**2), dim=-1)

    probabilities = torch.tensor([[[0.7, 0.3], [0.4, 0.6]], [[0.9, 0.1], [0.6, 0.4]]])
    sample = create_sample([create_categorical_distribution(member) for member in probabilities])
    decomposition = scoring_rule_decomposition(sample, pseudo_spherical_loss)
    assert isinstance(decomposition, SecondOrderScoringRuleDecomposition)
    torch.testing.assert_close(decomposition.total, 1.0 - torch.sum(probabilities.mean(0) ** 3, dim=-1) ** (1 / 3))
    assert (decomposition.epistemic > 0).all()
