"""Decomposition of second-order uncertainty for an arbitrary scoring rule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, override

from flextype import flexdispatch, switchdispatch

from probly.metrics import (
    brier_loss_per_instance,
    log_loss_per_instance,
    spherical_loss_per_instance,
    squared_error_per_instance,
    zero_one_loss_per_instance,
)
from probly.quantification.decomposition.decomposition import AdditiveDecomposition, ConstantTotalDecomposition
from probly.quantification.decomposition.variance import (
    PointSampleVarianceDecomposition,
    SecondOrderVarianceDecomposition,
)
from probly.quantification.decomposition.zero_one import SecondOrderZeroOneDecomposition
from probly.quantification.measure.distribution import (
    expected_generalized_entropy,
    expected_max_probability_complement,
    generalized_entropy_of_expected,
    max_probability_complement_of_expected,
)
from probly.representation.distribution import (
    BernoulliDistributionSample,
    CategoricalDistribution,
    CategoricalDistributionSample,
    DirichletDistribution,
    DistributionSample,
    GaussianDistribution,
    GaussianDistributionSample,
)
from probly.representation.sample import Sample, create_sample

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
"""The scoring rules of :mod:`probly.metrics` for categorical representations.

A sample of categorical distributions can also be decomposed under a scoring rule of your own, see
:class:`SecondOrderScoringRuleDecomposition`.
"""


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
      (:class:`~probly.quantification.SecondOrderZeroOneDecomposition`), or with any other per-instance scoring
      rule: the log, Brier or spherical loss, or a rule of your own
      (:class:`~probly.quantification.SecondOrderScoringRuleDecomposition`). A sample of Bernoulli distributions
      is decomposed as a sample of two-class categorical distributions.
    - A single categorical distribution with the zero-one, log, Brier or spherical loss: the expected loss of the
      distribution under itself, as total uncertainty only.
    - A Dirichlet distribution with the zero-one loss (:class:`DirichletZeroOneDecomposition`).
    - A sample of Gaussian distributions with :func:`~probly.metrics.squared_error_per_instance`
      (:class:`~probly.quantification.SecondOrderVarianceDecomposition`).
    - A sample of point predictions with the squared error: the variance across the members, as epistemic and
      total uncertainty, without an aleatoric part
      (:class:`~probly.quantification.PointSampleVarianceDecomposition`).
    - A single Gaussian distribution with the squared error: its variance, as total uncertainty only.

    Args:
        representation: The representation to decompose.
        loss: The task loss, a per-instance loss ``(y_prob, y_true) -> losses`` such as those of
            :mod:`probly.metrics` named above.

    Returns:
        The decomposition of the representation.

    Raises:
        NotImplementedError: If the loss induces no decomposition of the type of ``representation``.
    """
    raise _unsupported(representation, loss)


# For each kind of representation, the decomposition is chosen by the loss.


@switchdispatch
def _categorical_sample_decomposition(
    loss: ScoringRule, representation: CategoricalDistributionSample
) -> Decomposition:
    # Any rule without a decomposition of its own is taken as a scoring rule for probabilities.
    if not callable(loss):
        raise _unsupported(representation, loss)
    return SecondOrderScoringRuleDecomposition(representation, loss)


@_categorical_sample_decomposition.register(zero_one_loss_per_instance)
def _(_loss: ScoringRule, representation: CategoricalDistributionSample) -> Decomposition:
    # Unlike total minus aleatoric, its epistemic part is exactly zero where all members agree.
    return SecondOrderZeroOneDecomposition(representation)


@_categorical_sample_decomposition.register(squared_error_per_instance)
def _(loss: ScoringRule, representation: CategoricalDistributionSample) -> Decomposition:
    # The squared error compares point predictions; as a rule for probabilities its entropy would be zero.
    raise _unsupported(representation, loss)


@switchdispatch
def _categorical_decomposition(loss: ScoringRule, representation: CategoricalDistribution) -> Decomposition:
    raise _unsupported(representation, loss)


@_categorical_decomposition.multi_register(CATEGORICAL_SCORING_RULES)
def _(loss: ScoringRule, representation: CategoricalDistribution) -> Decomposition:
    probabilities = cast("Any", representation.probabilities)
    # The expected loss of the distribution under itself. A NaN probability must give a NaN uncertainty, which
    # the zero-one loss alone would not, so that a selector rejects the instance.
    total = loss(probabilities, probabilities) + 0.0 * probabilities.sum(-1)
    return ConstantTotalDecomposition(total)


@switchdispatch
def _dirichlet_decomposition(loss: ScoringRule, representation: DirichletDistribution) -> Decomposition:
    raise _unsupported(representation, loss)


@_dirichlet_decomposition.register(zero_one_loss_per_instance)
def _(_loss: ScoringRule, representation: DirichletDistribution) -> Decomposition:
    return DirichletZeroOneDecomposition(representation)


@switchdispatch
def _gaussian_decomposition(loss: ScoringRule, representation: GaussianDistribution) -> Decomposition:
    raise _unsupported(representation, loss)


@_gaussian_decomposition.register(squared_error_per_instance)
def _(_loss: ScoringRule, representation: GaussianDistribution) -> Decomposition:
    return ConstantTotalDecomposition(representation.var)


@switchdispatch
def _gaussian_sample_decomposition(loss: ScoringRule, representation: GaussianDistributionSample) -> Decomposition:
    raise _unsupported(representation, loss)


@_gaussian_sample_decomposition.register(squared_error_per_instance)
def _(_loss: ScoringRule, representation: GaussianDistributionSample) -> Decomposition:
    return SecondOrderVarianceDecomposition(representation)


@switchdispatch
def _point_sample_decomposition(loss: ScoringRule, representation: Sample) -> Decomposition:
    raise _unsupported(representation, loss)


@_point_sample_decomposition.register(squared_error_per_instance)
def _(_loss: ScoringRule, representation: Sample) -> Decomposition:
    # Point predictions have no aleatoric part: their variance across the members is epistemic.
    return PointSampleVarianceDecomposition(cast("Any", representation))


# The kind of representation is chosen by its type.


@scoring_rule_decomposition.register(Sample)
def _(representation: Sample, loss: ScoringRule) -> Decomposition:
    # One registration for every kind of sample: the sample protocols overlap with the concrete sample classes, so
    # registering them separately makes the dispatch ambiguous.
    if isinstance(representation, BernoulliDistributionSample):
        # Bernoulli members hold the probability of class 1 only; the rules need both class probabilities.
        members = list(cast("Any", representation.samples).to_categorical())
        representation = create_sample(members, weights=representation.weights)
    if isinstance(representation, CategoricalDistributionSample):
        return _categorical_sample_decomposition(loss, representation)
    if isinstance(representation, GaussianDistributionSample):
        return _gaussian_sample_decomposition(loss, representation)
    if isinstance(representation, DistributionSample):
        raise _unsupported(representation, loss)
    return _point_sample_decomposition(loss, representation)


@scoring_rule_decomposition.register(CategoricalDistribution)
def _(representation: CategoricalDistribution, loss: ScoringRule) -> Decomposition:
    return _categorical_decomposition(loss, representation)


@scoring_rule_decomposition.register(DirichletDistribution)
def _(representation: DirichletDistribution, loss: ScoringRule) -> Decomposition:
    return _dirichlet_decomposition(loss, representation)


@scoring_rule_decomposition.register(GaussianDistribution)
def _(representation: GaussianDistribution, loss: ScoringRule) -> Decomposition:
    return _gaussian_decomposition(loss, representation)
