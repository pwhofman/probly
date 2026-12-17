"""Decomposition of second-order uncertainty for an arbitrary scoring rule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, override

from flextype import flexdispatch

from probly.metrics import (
    brier_loss_per_instance,
    log_loss_per_instance,
    spherical_loss_per_instance,
    squared_error_per_instance,
    zero_one_loss_per_instance,
)
from probly.quantification.decomposition.decomposition import AdditiveDecomposition, ConstantTotalDecomposition
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition
from probly.quantification.decomposition.zero_one import SecondOrderZeroOneDecomposition
from probly.quantification.measure.distribution._common import (
    _generalized_entropy,
    expected_generalized_entropy,
    expected_max_probability_complement,
    generalized_entropy_of_expected,
    max_probability_complement_of_expected,
)
from probly.representation.distribution import (
    CategoricalDistribution,
    CategoricalDistributionSample,
    DirichletDistribution,
    DistributionSample,
    GaussianDistribution,
    GaussianDistributionSample,
)
from probly.representation.sample import Sample

if TYPE_CHECKING:
    from probly.metrics import ScoringRule
    from probly.quantification.decomposition.decomposition import Decomposition
    from probly.quantification.measure.distribution._common import SecondOrderDistributionLike

CATEGORICAL_SCORING_RULES: tuple[ScoringRule, ...] = (
    zero_one_loss_per_instance,
    log_loss_per_instance,
    brier_loss_per_instance,
    spherical_loss_per_instance,
)
"""The scoring rules of :mod:`probly.metrics` that induce a decomposition of categorical representations."""


@dataclass(frozen=True, slots=True, weakref_slot=True, repr=False)
class SecondOrderScoringRuleDecomposition[T](AdditiveDecomposition[T, T, T]):
    """Total/aleatoric/epistemic decomposition induced by a per-instance scoring rule.

    The scoring rule is a function such as :func:`probly.metrics.log_loss_per_instance`. For a second-order
    categorical distribution ``Q`` with Bayesian model average ``theta_bar = E[theta]`` and generalized entropy
    ``G(theta) = scoring_rule(theta, theta)``, the expected loss of ``theta`` under itself:

    - Total uncertainty: ``G(theta_bar)``.
    - Aleatoric uncertainty: ``E_{theta ~ Q}[G(theta)]``.
    - Epistemic uncertainty: ``total - aleatoric`` (a Jensen gap, non-negative when the rule is proper).

    The decomposition is additive: ``total == aleatoric + epistemic``.

    Example:
        A custom pseudo-spherical rule of order 3, with ``G(theta) = 1 - ||theta||_3``, only needs to accept
        target probabilities::

            def pseudo_spherical_loss(y_prob, y_true):
                norm = torch.sum(y_prob**3, dim=-1, keepdim=True) ** (1 / 3)
                return torch.sum(y_true * (1.0 - y_prob**2 / norm**2), dim=-1)

            decomposition = SecondOrderScoringRuleDecomposition(sample, pseudo_spherical_loss)
    """

    distribution: SecondOrderDistributionLike
    scoring_rule: ScoringRule

    @override
    @property
    def _total(self) -> T:
        """The total uncertainty of the decomposition."""
        return generalized_entropy_of_expected(self.distribution, self.scoring_rule)  # ty:ignore[invalid-return-type]

    @override
    @property
    def _aleatoric(self) -> T:
        """The aleatoric uncertainty of the decomposition."""
        return expected_generalized_entropy(self.distribution, self.scoring_rule)  # ty:ignore[invalid-return-type]


@dataclass(frozen=True, slots=True, weakref_slot=True, repr=False)
class DirichletZeroOneDecomposition[T](AdditiveDecomposition[T, T, T]):
    """Zero-one decomposition of a Dirichlet distribution.

    The total uncertainty ``1 - max_k E[theta_k]`` is exact. The aleatoric uncertainty
    ``E[1 - max_k theta_k]`` is a Monte-Carlo estimate, so it varies slightly between calls. The epistemic
    uncertainty is their difference.
    """

    distribution: SecondOrderDistributionLike

    @override
    @property
    def _total(self) -> T:
        """The total uncertainty of the decomposition."""
        return max_probability_complement_of_expected(self.distribution)  # ty:ignore[invalid-return-type]

    @override
    @property
    def _aleatoric(self) -> T:
        """The aleatoric uncertainty of the decomposition."""
        return expected_max_probability_complement(self.distribution)  # ty:ignore[invalid-return-type]


def _loss_name(loss: object) -> str:
    return getattr(loss, "__name__", type(loss).__name__)


def _unsupported(representation: object, loss: object) -> NotImplementedError:
    msg = (
        f"{_loss_name(loss)} induces no uncertainty decomposition of {type(representation).__name__}. "
        "Use probly.quantification.quantify for the default decomposition of the representation."
    )
    return NotImplementedError(msg)


@flexdispatch
def scoring_rule_decomposition(representation: object, loss: ScoringRule) -> Decomposition:
    """Decompose the uncertainty of a representation as induced by a task loss.

    Matching the uncertainty measure to the loss the predictions are judged by puts the uncertainty on the scale
    of that loss: under the zero-one loss the total uncertainty of a classifier is its own estimate of the
    probability that its prediction is wrong.

    Supported combinations:

    - A sample of categorical distributions with :func:`~probly.metrics.zero_one_loss_per_instance`
      (:class:`~probly.quantification.SecondOrderZeroOneDecomposition`), or with the log, Brier or spherical loss
      (:class:`~probly.quantification.SecondOrderScoringRuleDecomposition`).
    - A single categorical distribution with one of these four rules: the expected loss of the distribution
      under itself, as total uncertainty only.
    - A Dirichlet distribution with the zero-one loss (:class:`DirichletZeroOneDecomposition`).
    - A sample of Gaussian distributions or of point predictions with
      :func:`~probly.metrics.squared_error_per_instance`
      (:class:`~probly.quantification.SecondOrderVarianceDecomposition`).
    - A single Gaussian distribution with the squared error: its variance, as total uncertainty only.

    Args:
        representation: The representation to decompose.
        loss: The task loss, one of the per-instance losses of :mod:`probly.metrics` named above.

    Returns:
        The decomposition of the representation.

    Raises:
        NotImplementedError: If the loss induces no decomposition of the type of ``representation``.
    """
    raise _unsupported(representation, loss)


@scoring_rule_decomposition.register(Sample)
def _sample_decomposition(representation: Sample, loss: ScoringRule) -> Decomposition:
    # One registration for every kind of sample: the sample protocols overlap with the concrete sample classes, so
    # registering them separately makes the dispatch ambiguous.
    if isinstance(representation, CategoricalDistributionSample):
        if loss is zero_one_loss_per_instance:
            # Unlike total minus aleatoric, its epistemic part is exactly zero where all members agree.
            return SecondOrderZeroOneDecomposition(representation)
        if any(loss is rule for rule in CATEGORICAL_SCORING_RULES):
            return SecondOrderScoringRuleDecomposition(representation, loss)
        raise _unsupported(representation, loss)
    if loss is squared_error_per_instance and (
        isinstance(representation, GaussianDistributionSample) or not isinstance(representation, DistributionSample)
    ):
        return SecondOrderVarianceDecomposition(representation)
    raise _unsupported(representation, loss)


@scoring_rule_decomposition.register(CategoricalDistribution)
def _categorical_decomposition(representation: CategoricalDistribution, loss: ScoringRule) -> Decomposition:
    if not any(loss is rule for rule in CATEGORICAL_SCORING_RULES):
        raise _unsupported(representation, loss)
    probabilities = cast("Any", representation.probabilities)
    # A NaN probability must give a NaN uncertainty, so that a selector rejects the instance.
    total = _generalized_entropy(loss, probabilities) + 0.0 * probabilities.sum(-1)
    return ConstantTotalDecomposition(total)


@scoring_rule_decomposition.register(DirichletDistribution)
def _dirichlet_decomposition(representation: DirichletDistribution, loss: ScoringRule) -> Decomposition:
    if loss is not zero_one_loss_per_instance:
        raise _unsupported(representation, loss)
    return DirichletZeroOneDecomposition(representation)


@scoring_rule_decomposition.register(GaussianDistribution)
def _gaussian_decomposition(representation: GaussianDistribution, loss: ScoringRule) -> Decomposition:
    if loss is not squared_error_per_instance:
        raise _unsupported(representation, loss)
    return ConstantTotalDecomposition(representation.var)
