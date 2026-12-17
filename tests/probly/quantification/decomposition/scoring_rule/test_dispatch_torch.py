"""Tests for the loss-matched ``scoring_rule_decomposition`` dispatch on PyTorch representations."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from probly.metrics import squared_error_per_instance, zero_one_loss_per_instance  # noqa: E402
from probly.quantification import scoring_rule_decomposition  # noqa: E402
from probly.representation.distribution import (  # noqa: E402
    create_categorical_distribution,
    create_gaussian_distribution,
)
from probly.representation.distribution.torch_dirichlet import TorchDirichletDistribution  # noqa: E402
from probly.representation.sample import create_sample  # noqa: E402
from probly.representation.sample.torch import TorchSample  # noqa: E402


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
    torch.testing.assert_close(decomposition.total, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(decomposition.epistemic, torch.tensor([1.0, 0.0]))
