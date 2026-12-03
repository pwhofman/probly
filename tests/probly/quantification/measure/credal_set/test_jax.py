"""Tests for jax credal set uncertainty measures.

Mirrors ``test_torch.py``. JAX defaults to float32, so the tolerances here are
looser than the torch (float64) ones. The convex upper entropy uses BFGS rather
than torch's L-BFGS, so it is checked against mathematical invariants
(``>= max vertex entropy``, ``<= log K``) instead of exact values.

Torch is deliberately never imported here: the CI jax job installs no torch.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("jax")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import entropy as scipy_entropy

from probly.quantification.measure.credal_set import (
    generalized_hartley,
    lower_entropy,
    upper_entropy,
)
from probly.representation.credal_set.jax import (
    JaxConvexCredalSet,
    JaxDirichletLevelSetCredalSet,
    JaxDistanceBasedCredalSet,
    JaxProbabilityIntervalsCredalSet,
)
from probly.representation.distribution.jax_categorical import (
    JaxProbabilityCategoricalDistribution,
)
from probly.utils.jax import jax_entropy

from ._entropy_suite import (
    DistanceBasedEntropySuite,
    IntervalLowerEntropySuite,
    assert_in_intervals,
    entropy,
    interval_min_entropy,
    previous_greedy_min_entropy,
)

_ATOL = 1e-4


def _intervals_credal_set(lower: list, upper: list) -> JaxProbabilityIntervalsCredalSet:
    return JaxProbabilityIntervalsCredalSet(
        lower_bounds=jnp.asarray(lower),
        upper_bounds=jnp.asarray(upper),
    )


def _convex_credal_set(vertices: list) -> JaxConvexCredalSet:
    return JaxConvexCredalSet(tensor=JaxProbabilityCategoricalDistribution(jnp.asarray(vertices)))


def _distance_credal_set(nominal: list[float], radius: float) -> JaxDistanceBasedCredalSet:
    return JaxDistanceBasedCredalSet(
        nominal=JaxProbabilityCategoricalDistribution(jnp.asarray(nominal)),
        radius=jnp.asarray(radius),
    )


def test_intervals_upper_entropy_singleton_returns_exact_entropy() -> None:
    """When lower == upper the set is a singleton and upper == lower entropy."""
    probs = [0.2, 0.5, 0.3]
    cs = _intervals_credal_set(probs, probs)
    expected = float(scipy_entropy(probs))
    assert float(upper_entropy(cs)) == pytest.approx(expected, abs=_ATOL)
    assert float(lower_entropy(cs)) == pytest.approx(expected, abs=_ATOL)


def test_intervals_upper_ge_lower_entropy() -> None:
    """Upper entropy must be >= lower entropy for any valid credal set."""
    cs = JaxProbabilityIntervalsCredalSet(
        lower_bounds=jnp.array([[0.1, 0.2, 0.1], [0.0, 0.3, 0.2]]),
        upper_bounds=jnp.array([[0.4, 0.6, 0.5], [0.5, 0.6, 0.5]]),
    )
    assert bool(jnp.all(upper_entropy(cs) >= lower_entropy(cs) - _ATOL))


def test_intervals_upper_entropy_base2() -> None:
    """Upper entropy with base=2 equals natural upper entropy / ln(2)."""
    cs = _intervals_credal_set([0.1, 0.2, 0.1], [0.4, 0.5, 0.5])
    ue_nat = upper_entropy(cs)
    ue_2 = upper_entropy(cs, base=2.0)
    assert float(ue_2) == pytest.approx(float(ue_nat) / np.log(2), abs=_ATOL)


def test_intervals_upper_entropy_normalize() -> None:
    """Normalized upper entropy is in [0, 1]."""
    cs = _intervals_credal_set([[0.0, 0.0, 0.0]], [[1.0, 1.0, 1.0]])
    assert bool(jnp.allclose(upper_entropy(cs, base="normalize"), 1.0, atol=_ATOL))


def test_intervals_lower_entropy_degenerate_is_zero() -> None:
    """A distribution concentrated on one class has zero lower entropy."""
    cs = _intervals_credal_set([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert float(lower_entropy(cs)) == pytest.approx(0.0, abs=_ATOL)


def test_intervals_batch_shape_preserved() -> None:
    """Upper/lower entropy output shape matches batch dims of the credal set."""
    cs = JaxProbabilityIntervalsCredalSet(lower_bounds=jnp.zeros((4, 3)), upper_bounds=jnp.ones((4, 3)))
    assert upper_entropy(cs).shape == (4,)
    assert lower_entropy(cs).shape == (4,)


def test_convex_upper_entropy_single_vertex_equals_entropy() -> None:
    """A singleton convex credal set (one vertex) gives exact entropy."""
    probs = [[0.2, 0.5, 0.3]]
    cs = _convex_credal_set(probs)
    expected = float(scipy_entropy(probs[0]))
    assert float(upper_entropy(cs)) == pytest.approx(expected, abs=_ATOL)


def test_convex_upper_entropy_invariants() -> None:
    """Upper entropy is between the largest vertex entropy and ``log K``.

    The BFGS optimizer differs from torch's L-BFGS, so only the mathematical
    invariants of the maximum over the hull are asserted.
    """
    vertices = jnp.array(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.6, 0.3],
            [0.3, 0.3, 0.4],
        ]
    )
    cs = JaxConvexCredalSet(tensor=JaxProbabilityCategoricalDistribution(vertices))
    ue = float(upper_entropy(cs))
    assert ue >= float(jnp.max(jax_entropy(vertices))) - _ATOL
    assert ue <= np.log(3) + _ATOL


def test_convex_upper_entropy_with_a_class_that_is_zero_in_every_vertex() -> None:
    """Regression: the nan gradient through log(0) made BFGS fall back to uniform weights."""
    cs = _convex_credal_set([[0.9, 0.1, 0.0], [0.5, 0.5, 0.0]])

    assert float(upper_entropy(cs)) == pytest.approx(float(np.log(2)), abs=_ATOL)


def test_convex_upper_entropy_recovers_from_failed_bfgs_iterate() -> None:
    vertices = np.array(
        [
            [0.031282384, 0.935407877, 0.033309750],
            [0.995511591, 0.0021431835, 0.0023452058],
            [0.040209554, 0.927039504, 0.032750942],
            [0.469053388, 0.082905725, 0.448040873],
        ],
        dtype=np.float32,
    )
    cs = JaxConvexCredalSet(JaxProbabilityCategoricalDistribution(jnp.stack([vertices, vertices])))
    normalized = np.asarray(cs.tensor.probabilities[0], dtype=np.float64)
    reference = scipy_minimize(
        lambda weights: -scipy_entropy(weights @ normalized),
        np.full(4, 0.25),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 4,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"ftol": 1e-12},
    )
    assert reference.success
    compiled = jax.jit(lambda c: upper_entropy(c, return_distribution=True))
    for measured, distribution in (upper_entropy(cs, return_distribution=True), compiled(cs)):
        np.testing.assert_allclose(measured, -reference.fun, atol=_ATOL)
        assert jnp.all(measured >= jax_entropy(cs.tensor.probabilities.mean(axis=-2)))
        assert jnp.all(distribution >= 0)
        np.testing.assert_allclose(distribution.sum(axis=-1), 1.0, atol=1e-6)
        np.testing.assert_allclose(jax_entropy(distribution), measured, atol=1e-6)


@pytest.mark.parametrize("failed_logits", [[100.0, -100.0], [float("nan"), float("nan")]])
def test_convex_upper_entropy_fallback_reaches_feasible_optimum(monkeypatch, failed_logits) -> None:
    from probly.quantification.measure.credal_set import jax as jax_measures  # noqa: PLC0415

    def failed_minimize(*args: object, **kwargs: object):
        del args, kwargs
        return SimpleNamespace(x=jnp.array(failed_logits), success=jnp.array(False))

    monkeypatch.setattr(jax_measures.jax.scipy.optimize, "minimize", failed_minimize)
    # The uniform mixture of these vertices is not itself the maximum-entropy
    # distribution, so merely falling back to the initial weights is insufficient.
    cs = _convex_credal_set([[0.9, 0.1], [0.2, 0.8]])
    measured, distribution = upper_entropy(cs, return_distribution=True)
    assert float(measured) == pytest.approx(np.log(2), abs=_ATOL)
    np.testing.assert_allclose(distribution, [0.5, 0.5], atol=_ATOL)


def test_jax_entropy_gradient_is_finite_at_exact_zeros() -> None:
    p = jnp.array([0.5, 0.5, 0.0])

    gradient = jax.grad(lambda x: jax_entropy(x).sum())(p)

    assert bool(jnp.all(jnp.isfinite(gradient)))


def test_convex_upper_ge_lower_entropy() -> None:
    """Upper entropy >= lower entropy for convex credal sets."""
    cs = _convex_credal_set(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.6, 0.3],
            [0.3, 0.3, 0.4],
        ]
    )
    assert float(upper_entropy(cs)) >= float(lower_entropy(cs)) - _ATOL


def test_convex_lower_entropy_is_min_vertex_entropy() -> None:
    """Lower entropy over a hull is exactly the smallest vertex entropy."""
    vertices = jnp.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]])
    cs = JaxConvexCredalSet(tensor=JaxProbabilityCategoricalDistribution(vertices))
    assert float(lower_entropy(cs)) == pytest.approx(float(jnp.min(jax_entropy(vertices))), abs=_ATOL)


def test_convex_batch_shape_preserved() -> None:
    """Upper/lower entropy output shape matches batch dims of the credal set."""
    vertices = jax.random.uniform(jax.random.key(0), (5, 4, 3))
    vertices = vertices / jnp.sum(vertices, axis=-1, keepdims=True)
    cs = JaxConvexCredalSet(tensor=JaxProbabilityCategoricalDistribution(vertices))
    assert upper_entropy(cs).shape == (5,)
    assert lower_entropy(cs).shape == (5,)


def test_generalized_hartley_single_vertex_is_zero() -> None:
    """A credal set with a single vertex (singleton) has zero Hartley measure."""
    cs = _convex_credal_set([[0.3, 0.5, 0.2]])
    assert float(generalized_hartley(cs)) == pytest.approx(0.0, abs=_ATOL)


def test_generalized_hartley_corner_vertices_known_value() -> None:
    """GH for the 3-class corner-vertex credal set equals the known Moebius value.

    With all three unit-basis vertices, the upper probability of every non-empty
    subset is 1. The Moebius inversion gives ``GH_nat = ln(3)``.
    """
    cs = _convex_credal_set([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert float(generalized_hartley(cs)) == pytest.approx(np.log(3), abs=_ATOL)
    assert float(generalized_hartley(cs, base=2.0)) == pytest.approx(np.log2(3), abs=_ATOL)


def test_generalized_hartley_base_consistency() -> None:
    """GH with base=2 equals GH with natural log divided by ln(2)."""
    cs = _convex_credal_set([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.4, 0.4, 0.2]])
    gh_nat = generalized_hartley(cs)
    gh_2 = generalized_hartley(cs, base=2.0)
    assert float(gh_2) == pytest.approx(float(gh_nat) / np.log(2), abs=_ATOL)


def test_distance_upper_entropy_singleton_returns_exact_entropy() -> None:
    """When radius is 0, upper == lower == nominal entropy."""
    probs = [0.2, 0.5, 0.3]
    cs = _distance_credal_set(probs, 0.0)
    expected = float(scipy_entropy(probs))
    assert float(upper_entropy(cs)) == pytest.approx(expected, abs=_ATOL)
    assert float(lower_entropy(cs)) == pytest.approx(expected, abs=_ATOL)


def test_distance_upper_ge_lower_entropy() -> None:
    """Upper entropy must be >= lower entropy."""
    cs = _distance_credal_set([0.6, 0.3, 0.1], 0.2)
    assert float(upper_entropy(cs)) >= float(lower_entropy(cs)) - _ATOL


def test_distance_matches_equivalent_intervals() -> None:
    """Distance-based entropy must match the equivalent probability-intervals credal set.

    A TV ball with nominal p and radius r implies
    ``lower_i = max(0, p_i - r)`` and ``upper_i = min(1, p_i + r)``.
    """
    nominal = [0.5, 0.3, 0.2]
    radius = 0.15
    cs_dist = _distance_credal_set(nominal, radius)
    cs_int = _intervals_credal_set(
        [max(0.0, p - radius) for p in nominal],
        [min(1.0, p + radius) for p in nominal],
    )
    assert float(upper_entropy(cs_dist)) == pytest.approx(float(upper_entropy(cs_int)), abs=_ATOL)
    assert float(lower_entropy(cs_dist)) == pytest.approx(float(lower_entropy(cs_int)), abs=_ATOL)


def test_distance_batch_shape_preserved() -> None:
    """Entropy output shape matches batch dims."""
    nominal = jax.random.uniform(jax.random.key(1), (4, 3))
    nominal = nominal / jnp.sum(nominal, axis=-1, keepdims=True)
    cs = JaxDistanceBasedCredalSet(
        nominal=JaxProbabilityCategoricalDistribution(nominal),
        radius=jnp.full((4,), 0.1),
    )
    assert upper_entropy(cs).shape == (4,)
    assert lower_entropy(cs).shape == (4,)


def test_distance_upper_entropy_base2() -> None:
    """Upper entropy with base=2 equals natural upper entropy / ln(2)."""
    cs = _distance_credal_set([0.5, 0.3, 0.2], 0.1)
    ue_nat = upper_entropy(cs)
    ue_2 = upper_entropy(cs, base=2.0)
    assert float(ue_2) == pytest.approx(float(ue_nat) / np.log(2), abs=_ATOL)


def _dirichlet_credal_set() -> JaxDirichletLevelSetCredalSet:
    return JaxDirichletLevelSetCredalSet(
        alphas=jnp.array([[2.0, 5.0, 3.0]]),
        threshold=jnp.array(0.5),
    )


def test_dirichlet_upper_entropy_finite() -> None:
    """Upper entropy of a Dirichlet level set is finite with the right batch shape."""
    result = upper_entropy(_dirichlet_credal_set())
    assert bool(jnp.isfinite(result).all())
    assert result.shape == (1,)


def test_dirichlet_lower_entropy_finite() -> None:
    """Lower entropy of a Dirichlet level set is finite with the right batch shape."""
    result = lower_entropy(_dirichlet_credal_set())
    assert bool(jnp.isfinite(result).all())
    assert result.shape == (1,)


def test_dirichlet_upper_entropy_with_explicit_base() -> None:
    """Normalized Dirichlet-level-set upper entropy stays in [0, 1]."""
    cs = _dirichlet_credal_set()
    assert bool(jnp.isfinite(upper_entropy(cs, base=None)).all())
    assert bool((upper_entropy(cs, base="normalize") <= 1.0 + _ATOL).all())


def _assert_simplex(p: jax.Array, atol: float = _ATOL) -> None:
    """Check that the last axis of ``p`` is a probability simplex element."""
    assert bool((p >= -atol).all()), p
    sums = jnp.sum(p, axis=-1)
    assert bool(jnp.allclose(sums, jnp.ones_like(sums), atol=atol)), sums


def _assert_entropy_matches(entropy: jax.Array, p: jax.Array, atol: float = _ATOL) -> None:
    """The returned entropy equals ``jax_entropy(p)`` (natural log, no base rescaling)."""
    assert bool(jnp.allclose(entropy, jax_entropy(p), atol=atol))


def test_intervals_upper_entropy_return_distribution() -> None:
    lower = jnp.array([[0.1, 0.2, 0.1], [0.0, 0.3, 0.2]])
    upper = jnp.array([[0.4, 0.6, 0.5], [0.5, 0.6, 0.5]])
    cs = JaxProbabilityIntervalsCredalSet(lower_bounds=lower, upper_bounds=upper)
    ue, p = upper_entropy(cs, return_distribution=True)
    assert bool(jnp.allclose(ue, upper_entropy(cs)))
    assert p.shape == (2, 3)
    _assert_simplex(p)
    assert bool((p >= lower - _ATOL).all())
    assert bool((p <= upper + _ATOL).all())
    _assert_entropy_matches(ue, p)


def test_intervals_lower_entropy_return_distribution() -> None:
    lower = jnp.array([[0.1, 0.2, 0.1], [0.0, 0.3, 0.2]])
    upper = jnp.array([[0.4, 0.6, 0.5], [0.5, 0.6, 0.5]])
    cs = JaxProbabilityIntervalsCredalSet(lower_bounds=lower, upper_bounds=upper)
    le, p = lower_entropy(cs, return_distribution=True)
    assert bool(jnp.allclose(le, lower_entropy(cs)))
    assert p.shape == (2, 3)
    _assert_simplex(p)
    assert bool((p >= lower - _ATOL).all())
    assert bool((p <= upper + _ATOL).all())
    _assert_entropy_matches(le, p)


def test_intervals_singleton_returns_the_singleton() -> None:
    probs_list = [0.2, 0.5, 0.3]
    cs = _intervals_credal_set(probs_list, probs_list)
    _, p_up = upper_entropy(cs, return_distribution=True)
    _, p_lo = lower_entropy(cs, return_distribution=True)
    expected = jnp.asarray(probs_list)
    assert bool(jnp.allclose(p_up, expected, atol=_ATOL))
    assert bool(jnp.allclose(p_lo, expected, atol=_ATOL))


def test_intervals_full_simplex_lower_entropy_is_extreme_point() -> None:
    """With no bounds (lower=0, upper=1) the lower-entropy minimizer is a corner."""
    cs = _intervals_credal_set([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    le, p = lower_entropy(cs, return_distribution=True)
    assert float(le) == pytest.approx(0.0, abs=_ATOL)
    assert float(jnp.max(p)) == pytest.approx(1.0, abs=_ATOL)
    assert float(jnp.min(p)) == pytest.approx(0.0, abs=_ATOL)


def test_intervals_upper_entropy_distribution_unchanged_by_base() -> None:
    cs = _intervals_credal_set([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    ue_nat, p_nat = upper_entropy(cs, return_distribution=True)
    ue_2, p_2 = upper_entropy(cs, base=2.0, return_distribution=True)
    assert bool(jnp.allclose(p_nat, p_2))
    assert float(ue_2) == pytest.approx(float(ue_nat) / np.log(2), abs=_ATOL)


def test_distance_upper_entropy_return_distribution() -> None:
    nominal = [0.5, 0.3, 0.2]
    radius = 0.15
    cs = _distance_credal_set(nominal, radius)
    ue, p = upper_entropy(cs, return_distribution=True)
    assert bool(jnp.allclose(ue, upper_entropy(cs)))
    _assert_simplex(p)
    lower = jnp.asarray([max(0.0, x - radius) for x in nominal])
    upper = jnp.asarray([min(1.0, x + radius) for x in nominal])
    assert bool((p >= lower - _ATOL).all())
    assert bool((p <= upper + _ATOL).all())
    _assert_entropy_matches(ue, p)


def test_distance_lower_entropy_return_distribution() -> None:
    nominal = [0.5, 0.3, 0.2]
    radius = 0.15
    cs = _distance_credal_set(nominal, radius)
    le, p = lower_entropy(cs, return_distribution=True)
    assert bool(jnp.allclose(le, lower_entropy(cs)))
    _assert_simplex(p)
    lower = jnp.asarray([max(0.0, x - radius) for x in nominal])
    upper = jnp.asarray([min(1.0, x + radius) for x in nominal])
    assert bool((p >= lower - _ATOL).all())
    assert bool((p <= upper + _ATOL).all())
    _assert_entropy_matches(le, p)


def test_convex_upper_entropy_return_distribution() -> None:
    cs = _convex_credal_set(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.6, 0.3],
            [0.3, 0.3, 0.4],
        ]
    )
    ue, p = upper_entropy(cs, return_distribution=True)
    assert bool(jnp.allclose(ue, upper_entropy(cs)))
    assert p.shape == (3,)
    _assert_simplex(p)
    _assert_entropy_matches(ue, p)


def test_convex_lower_entropy_return_distribution_is_a_vertex() -> None:
    vertices = [
        [0.7, 0.2, 0.1],
        [0.1, 0.6, 0.3],
        [0.3, 0.3, 0.4],
    ]
    cs = _convex_credal_set(vertices)
    le, p = lower_entropy(cs, return_distribution=True)
    assert bool(jnp.allclose(le, lower_entropy(cs)))
    assert p.shape == (3,)
    v = jnp.asarray(vertices)
    assert bool((jnp.linalg.norm(v - p, axis=-1) < _ATOL).any())
    _assert_entropy_matches(le, p)


def test_convex_upper_entropy_return_distribution_batched() -> None:
    vertices = jax.random.uniform(jax.random.key(2), (5, 4, 3))
    vertices = vertices / jnp.sum(vertices, axis=-1, keepdims=True)
    cs = JaxConvexCredalSet(tensor=JaxProbabilityCategoricalDistribution(vertices))
    ue, p = upper_entropy(cs, return_distribution=True)
    assert p.shape == (5, 3)
    _assert_simplex(p)
    _assert_entropy_matches(ue, p)


def test_convex_lower_entropy_return_distribution_batched() -> None:
    vertices = jax.random.uniform(jax.random.key(3), (5, 4, 3))
    vertices = vertices / jnp.sum(vertices, axis=-1, keepdims=True)
    cs = JaxConvexCredalSet(tensor=JaxProbabilityCategoricalDistribution(vertices))
    le, p = lower_entropy(cs, return_distribution=True)
    assert p.shape == (5, 3)
    _assert_simplex(p)
    diffs = jnp.linalg.norm(vertices - jnp.expand_dims(p, axis=-2), axis=-1)
    assert bool((jnp.min(diffs, axis=-1) < _ATOL).all())
    _assert_entropy_matches(le, p)


def test_dirichlet_level_set_upper_entropy_return_distribution() -> None:
    cred = _dirichlet_credal_set()
    ue, p = upper_entropy(cred, return_distribution=True)
    assert bool(jnp.allclose(ue, upper_entropy(cred)))
    assert p.shape == (1, 3)
    _assert_simplex(p)
    _assert_entropy_matches(ue, p)
    assert bool((p >= cred.lower() - _ATOL).all())
    assert bool((p <= cred.upper() + _ATOL).all())


def test_dirichlet_level_set_lower_entropy_return_distribution() -> None:
    cred = _dirichlet_credal_set()
    le, p = lower_entropy(cred, return_distribution=True)
    assert bool(jnp.allclose(le, lower_entropy(cred)))
    assert p.shape == (1, 3)
    _assert_simplex(p)
    _assert_entropy_matches(le, p)
    assert bool((p >= cred.lower() - _ATOL).all())
    assert bool((p <= cred.upper() + _ATOL).all())


def test_credal_set_entropy_decomposition_unchanged() -> None:
    """``CredalSetEntropyDecomposition`` never sets ``return_distribution``; values must match."""
    from probly.quantification.decomposition.entropy._common import CredalSetEntropyDecomposition  # noqa: PLC0415

    cs = JaxProbabilityIntervalsCredalSet(
        lower_bounds=jnp.array([[0.1, 0.2, 0.1], [0.0, 0.3, 0.2]]),
        upper_bounds=jnp.array([[0.4, 0.6, 0.5], [0.5, 0.6, 0.5]]),
    )
    dec: CredalSetEntropyDecomposition[jax.Array] = CredalSetEntropyDecomposition(credal_set=cs)
    assert bool(jnp.allclose(dec.total, upper_entropy(cs)))
    assert bool(jnp.allclose(dec.aleatoric, lower_entropy(cs)))


class _JaxBackend:
    """Builds jax credal sets from numpy arrays for the shared correctness suite."""

    @staticmethod
    def intervals(lower: np.ndarray, upper: np.ndarray) -> JaxProbabilityIntervalsCredalSet:
        return JaxProbabilityIntervalsCredalSet(lower_bounds=jnp.asarray(lower), upper_bounds=jnp.asarray(upper))

    @staticmethod
    def distance(nominal: np.ndarray, radius: np.ndarray) -> JaxDistanceBasedCredalSet:
        return JaxDistanceBasedCredalSet(
            nominal=JaxProbabilityCategoricalDistribution(jnp.asarray(nominal)),
            radius=jnp.asarray(radius),
        )

    @staticmethod
    def numpy(value: jax.Array) -> np.ndarray:
        return np.asarray(value)


@pytest.fixture
def backend():
    """Run the shared suite with float64 enabled, so both float32 and float64 inputs keep their dtype."""
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        yield _JaxBackend()
    finally:
        jax.config.update("jax_enable_x64", previous)


class TestJaxIntervalLowerEntropy(IntervalLowerEntropySuite):
    """Probability-interval lower entropy on jax arrays."""


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_dirichlet_level_set_lower_entropy_is_the_minimum_over_its_bounds(backend, monkeypatch, dtype) -> None:
    """The lower entropy of a level set is the minimum over its bounds, which the greedy search missed.

    The level set gets fixed bounds, on which the greedy search is more than 0.1 nats above the
    minimum, so the test does not depend on the Monte Carlo sampler.
    """
    del backend  # Only needed to enable float64.
    lower = np.array([[0.14, 0.01, 0.19, 0.13], [0.03, 0.16, 0.1, 0.18]])
    upper = np.array([[0.34, 0.41, 0.38, 0.38], [0.37, 0.4, 0.54, 0.51]])
    monkeypatch.setattr(JaxDirichletLevelSetCredalSet, "lower", lambda _: jnp.asarray(lower, dtype=dtype))
    monkeypatch.setattr(JaxDirichletLevelSetCredalSet, "upper", lambda _: jnp.asarray(upper, dtype=dtype))
    cred = JaxDirichletLevelSetCredalSet(
        alphas=jnp.array([[2.0, 5.0, 3.0, 1.5], [1.5, 1.2, 6.0, 2.5]], dtype=dtype),
        threshold=jnp.array(0.3, dtype=dtype),
    )

    value, p = lower_entropy(cred, return_distribution=True)

    expected = [interval_min_entropy(lo, up) for lo, up in zip(lower, upper, strict=True)]
    greedy = [previous_greedy_min_entropy(lo, up) for lo, up in zip(lower, upper, strict=True)]
    assert np.all(np.asarray(greedy) > np.asarray(expected) + 0.1)
    atol = 1e-5 if dtype == jnp.float32 else 1e-10
    np.testing.assert_allclose(np.asarray(value), expected, atol=atol)
    assert_in_intervals(np.asarray(p), lower, upper, atol=atol)


@pytest.mark.parametrize("approximate", [False, True, "auto"])
def test_convex_lower_entropy_accepts_approximate(approximate) -> None:
    """An exact result is admissible for every approximation setting."""
    credal_set = _convex_credal_set([[0.2, 0.8], [0.6, 0.4]])
    np.testing.assert_allclose(
        np.asarray(lower_entropy(credal_set, approximate=approximate)), np.asarray(lower_entropy(credal_set))
    )


def test_distance_lower_entropy_is_exact_for_every_approximate_value() -> None:
    credal_set = _distance_credal_set([0.3, 0.7], 0.1)
    for approximate in (False, True, "auto"):
        np.testing.assert_allclose(
            np.asarray(lower_entropy(credal_set, approximate=approximate)), np.asarray(lower_entropy(credal_set))
        )


class TestJaxDistanceBasedEntropy(DistanceBasedEntropySuite):
    """Total-variation ball entropies on jax arrays."""


def test_quantify_distance_based_uses_the_ball() -> None:
    """End to end: quantify on total-variation sets gives the entropies of the ball, not of its box.

    Around (.5, .5, 0, 0) with radius .3 the maximum lowers the two large classes to .35 and
    raises the empty ones to .15. Around the uniform distribution with radius .25 the minimum
    moves .25 into one class from one other class.
    """
    from probly.quantification import quantify  # noqa: PLC0415

    nominal = np.array([[0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
    radius = np.array([0.3, 0.25], dtype=np.float32)
    cs = JaxDistanceBasedCredalSet(
        nominal=JaxProbabilityCategoricalDistribution(jnp.asarray(nominal)), radius=jnp.asarray(radius)
    )

    decomposition = quantify(cs)

    expected_total = entropy(np.array([[0.35, 0.35, 0.15, 0.15], [0.25, 0.25, 0.25, 0.25]]))
    expected_aleatoric = entropy(np.array([[0.8, 0.2, 0.0, 0.0], [0.5, 0.25, 0.25, 0.0]]))
    np.testing.assert_allclose(np.asarray(decomposition.total), expected_total, atol=_ATOL)
    np.testing.assert_allclose(np.asarray(decomposition.aleatoric), expected_aleatoric, atol=_ATOL)
    np.testing.assert_allclose(
        np.asarray(decomposition.epistemic),
        np.asarray(decomposition.total) - np.asarray(decomposition.aleatoric),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        ([0.1, 0.2, 0.1], [0.4, 0.6, 0.5]),
        ([[0.1, 0.2, 0.1], [0.0, 0.3, 0.2]], [[0.4, 0.6, 0.5], [0.5, 0.6, 0.5]]),
    ],
    ids=["unbatched", "batched"],
)
def test_intervals_entropies_jittable(lower: list, upper: list) -> None:
    """Probability-interval upper and lower entropies trace and match eager results under ``jax.jit``."""
    cs = _intervals_credal_set(lower, upper)
    # The JAX override uses lax.fori_loop rather than unrolling 64 bisection iterations into the jaxpr.
    assert len(jax.make_jaxpr(upper_entropy)(cs).jaxpr.eqns) < 30

    for fn in (
        upper_entropy,
        lambda c: upper_entropy(c, base=2.0, return_distribution=True),
        lambda c: lower_entropy(c, approximate=False, return_distribution=True),
        lambda c: lower_entropy(c, approximate=True, return_distribution=True),
    ):
        eager = fn(cs)
        compiled = jax.jit(fn)(cs)
        if isinstance(eager, tuple):
            for e, j in zip(eager, compiled, strict=True):
                np.testing.assert_allclose(np.asarray(j), np.asarray(e), atol=1e-6)
        else:
            np.testing.assert_allclose(np.asarray(compiled), np.asarray(eager), atol=1e-6)


def test_distance_based_entropies_jittable() -> None:
    """Distance-based upper and lower entropies trace and match eager results under ``jax.jit`` and ``jax.vmap``."""
    cs = JaxDistanceBasedCredalSet(
        nominal=JaxProbabilityCategoricalDistribution(jnp.array([[0.5, 0.3, 0.2], [0.25, 0.25, 0.5]])),
        radius=jnp.array([0.15, 0.1]),
    )
    for fn in (
        lambda c: upper_entropy(c, return_distribution=True),
        lambda c: lower_entropy(c, return_distribution=True),
    ):
        eager_h, eager_p = fn(cs)
        jit_h, jit_p = jax.jit(fn)(cs)
        np.testing.assert_allclose(np.asarray(jit_h), np.asarray(eager_h), atol=1e-6)
        np.testing.assert_allclose(np.asarray(jit_p), np.asarray(eager_p), atol=1e-6)

    np.testing.assert_allclose(
        np.asarray(jax.jit(jax.vmap(upper_entropy))(cs)), np.asarray(upper_entropy(cs)), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(jax.vmap(lower_entropy))(cs)), np.asarray(lower_entropy(cs)), atol=1e-6
    )


def test_convex_lower_entropy_and_generalized_hartley_jittable() -> None:
    """Convex lower entropy and generalized Hartley measure trace and match eager results under ``jax.jit``."""
    cs = _convex_credal_set([[[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]]])
    eager_h, eager_p = lower_entropy(cs, return_distribution=True)
    jit_h, jit_p = jax.jit(lambda c: lower_entropy(c, return_distribution=True))(cs)
    np.testing.assert_allclose(np.asarray(jit_h), np.asarray(eager_h), atol=1e-6)
    np.testing.assert_allclose(np.asarray(jit_p), np.asarray(eager_p), atol=1e-6)

    for base in (None, 2.0):
        np.testing.assert_allclose(
            np.asarray(jax.jit(lambda c, b=base: generalized_hartley(c, base=b))(cs)),
            np.asarray(generalized_hartley(cs, base=base)),
            atol=1e-6,
        )


def test_dirichlet_level_set_entropies_jittable() -> None:
    """Dirichlet level-set upper and lower entropies trace and match eager results under ``jax.jit``."""
    cs = _dirichlet_credal_set()
    for fn in (
        lambda c: upper_entropy(c, return_distribution=True),
        lambda c: lower_entropy(c, return_distribution=True),
    ):
        eager_h, eager_p = fn(cs)
        jit_h, jit_p = jax.jit(fn)(cs)
        np.testing.assert_allclose(np.asarray(jit_h), np.asarray(eager_h), atol=1e-5)
        np.testing.assert_allclose(np.asarray(jit_p), np.asarray(eager_p), atol=1e-5)


def test_lazy_dispatch_loads_jax_module_inside_jit() -> None:
    """Calling generalized credal measures inside ``jax.jit`` first still triggers lazy JAX registration."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    program = (
        "import sys; "
        "import jax; "
        "import jax.numpy as jnp; "
        "from probly.quantification.measure.credal_set import lower_entropy, upper_entropy; "
        "from probly.representation.credal_set.jax import JaxProbabilityIntervalsCredalSet; "
        "cs = JaxProbabilityIntervalsCredalSet("
        "lower_bounds=jnp.array([[0.1, 0.2, 0.1]]), "
        "upper_bounds=jnp.array([[0.4, 0.6, 0.5]]),"
        "); "
        "assert 'probly.quantification.measure.credal_set.jax' not in sys.modules, 'preloaded'; "
        "lo = jax.jit(lower_entropy)(cs); "
        "assert 'probly.quantification.measure.credal_set.jax' in sys.modules, 'not lazy-loaded'; "
        "hi = jax.jit(upper_entropy)(cs); "
        "assert bool(jnp.all(hi >= lo - 1e-5)), (lo, hi)"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
