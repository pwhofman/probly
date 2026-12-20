"""Backend-parametrized checks shared by the selective prediction metric tests."""

from __future__ import annotations

from collections.abc import Callable
import itertools
from typing import Any

import numpy as np
import pytest

from probly.metrics import (
    augrc,
    aurc,
    coverage_at_risk,
    risk_at_coverage,
    risk_coverage_curve,
)

type ArrayFn = Callable[[Any], Any]


def _brute_force_aurc(criterion: np.ndarray, losses: np.ndarray) -> tuple[float, float]:
    """AURC and AUGRC averaged over every order of the tied instances."""
    n = len(criterion)
    groups = [np.flatnonzero(criterion == value) for value in np.unique(criterion)]
    aurcs, augrcs = [], []
    for permutations in itertools.product(*(itertools.permutations(group) for group in groups)):
        order = np.concatenate([np.asarray(p) for p in permutations])
        cumulative = np.cumsum(losses[order])
        aurcs.append(np.mean(cumulative / np.arange(1, n + 1)))
        generalized = np.concatenate([[0.0], cumulative / n])
        augrcs.append(np.trapezoid(generalized, np.linspace(0, 1, n + 1)))
    return float(np.mean(aurcs)), float(np.mean(augrcs))


def run_curve_without_ties(array: ArrayFn) -> None:
    criterion = array([0.3, 0.1, 0.4, 0.2])
    losses = array([1.0, 0.0, 1.0, 0.0])
    coverage, risk, thresholds = risk_coverage_curve(criterion, losses)
    np.testing.assert_allclose(np.asarray(coverage), [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(np.asarray(risk), [0.0, 0.0, 1 / 3, 0.5], atol=1e-6)
    np.testing.assert_allclose(np.asarray(thresholds), [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    assert type(coverage) is type(criterion)


def run_curve_with_ties(array: ArrayFn) -> None:
    criterion = array([0.5, 0.1, 0.5, 0.1, 0.9])
    losses = array([1.0, 0.0, 0.0, 1.0, 1.0])
    coverage, risk, _ = risk_coverage_curve(criterion, losses)
    np.testing.assert_allclose(np.asarray(coverage), [0.4, 0.4, 0.8, 0.8, 1.0])
    np.testing.assert_allclose(np.asarray(risk), [0.5, 0.5, 0.5, 0.5, 0.6], atol=1e-6)


def run_areas_match_brute_force(array: ArrayFn) -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        criterion = rng.integers(0, 4, size=7).astype(np.float64)
        losses = rng.random(7)
        expected_aurc, expected_augrc = _brute_force_aurc(criterion, losses)
        assert float(aurc(array(criterion), array(losses))) == pytest.approx(expected_aurc, abs=1e-5)
        assert float(augrc(array(criterion), array(losses))) == pytest.approx(expected_augrc, abs=1e-5)


def run_areas_are_permutation_invariant(array: ArrayFn) -> None:
    rng = np.random.default_rng(1)
    criterion = rng.integers(0, 5, size=50).astype(np.float64)
    losses = (rng.random(50) < 0.3).astype(np.float64)
    permutation = rng.permutation(50)
    for metric in (aurc, augrc):
        first = float(metric(array(criterion), array(losses)))
        second = float(metric(array(criterion[permutation]), array(losses[permutation])))
        assert first == pytest.approx(second, abs=1e-6)


def run_augrc_closed_form(array: ArrayFn) -> None:
    """For binary losses, AUGRC = (1 - AUROC) * acc * (1 - acc) + (1 - acc)^2 / 2 (Traub et al., 2024)."""
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    rng = np.random.default_rng(2)
    criterion = np.round(rng.random(200), 1)
    losses = (rng.random(200) < 0.2 + 0.5 * criterion).astype(np.float64)
    error = losses.mean()
    auroc = roc_auc_score(losses, criterion)
    expected = (1 - auroc) * error * (1 - error) + error**2 / 2
    assert float(augrc(array(criterion), array(losses))) == pytest.approx(expected, abs=1e-5)


def run_perfect_and_constant_ranking(array: ArrayFn) -> None:
    losses = array([0.0, 0.0, 1.0, 1.0])
    assert float(aurc(array([0.1, 0.2, 0.3, 0.4]), losses)) == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4, abs=1e-6)
    # A constant criterion carries no ranking: every prefix has the mean loss in expectation.
    assert float(aurc(array([1.0, 1.0, 1.0, 1.0]), losses)) == pytest.approx(0.5, abs=1e-6)
    assert float(augrc(array([1.0, 1.0, 1.0, 1.0]), losses)) == pytest.approx(0.25, abs=1e-6)


def run_working_points(array: ArrayFn) -> None:
    criterion = array([0.1, 0.2, 0.3, 0.4, 0.5])
    losses = array([0.0, 0.0, 1.0, 0.0, 1.0])
    risk, coverage = risk_at_coverage(criterion, losses, 0.6)
    assert (risk, coverage) == (pytest.approx(1 / 3, abs=1e-6), pytest.approx(0.6))
    risk, coverage = risk_at_coverage(criterion, losses, 0.5)
    assert coverage == pytest.approx(0.6)
    risk, coverage = risk_at_coverage(criterion, losses, 1.0)
    assert (risk, coverage) == (pytest.approx(0.4), pytest.approx(1.0))
    coverage, risk = coverage_at_risk(criterion, losses, 0.25)
    assert (coverage, risk) == (pytest.approx(0.8), pytest.approx(0.25))
    coverage, risk = coverage_at_risk(array([0.1, 0.2]), array([1.0, 1.0]), 0.5)
    assert coverage == 0.0
    assert np.isnan(risk)
    with pytest.raises(ValueError, match="coverage must be in"):
        risk_at_coverage(criterion, losses, 0.0)


def run_integer_losses(array: ArrayFn) -> None:
    criterion = array([0.1, 0.2, 0.3, 0.4])
    losses = array(np.array([0, 0, 1, 1]))
    assert float(aurc(criterion, losses)) == pytest.approx((1 / 3 + 1 / 2) / 4, abs=1e-6)


def run_invalid_shapes(array: ArrayFn) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        aurc(array([[0.1, 0.2]]), array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="same shape"):
        aurc(array([0.1, 0.2]), array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="at least one"):
        aurc(array(np.zeros(0)), array(np.zeros(0)))


def run_nan_criterion_counts_as_most_uncertain(array: ArrayFn) -> None:
    criterion = array([0.2, np.nan, 0.1, np.nan, np.inf])
    losses = array([0.0, 1.0, 1.0, 0.0, 1.0])
    coverage, risk, thresholds = risk_coverage_curve(criterion, losses)
    np.testing.assert_allclose(np.asarray(coverage), [0.2, 0.4, 0.6, 1.0, 1.0])
    np.testing.assert_allclose(np.asarray(risk), [1.0, 0.5, 2 / 3, 0.6, 0.6], atol=1e-6)
    np.testing.assert_array_equal(np.isnan(np.asarray(thresholds)), [False, False, False, True, True])
    # The two NaN are one run of ties after infinity: the expected summed losses are 1, 1, 2, 2.5, 3.
    assert float(aurc(criterion, losses)) == pytest.approx((1 + 1 / 2 + 2 / 3 + 2.5 / 4 + 3 / 5) / 5, abs=1e-6)
    assert float(augrc(criterion, losses)) == pytest.approx((1 + 1 + 2 + 2.5 + 3 - 1.5) / 25, abs=1e-6)
    assert risk_at_coverage(criterion, losses, 0.7) == (pytest.approx(0.6), pytest.approx(1.0))
    all_nan = array([np.nan, np.nan])
    assert float(aurc(all_nan, array([0.0, 1.0]))) == pytest.approx(0.5)


ALL_CHECKS = [
    run_curve_without_ties,
    run_curve_with_ties,
    run_areas_match_brute_force,
    run_areas_are_permutation_invariant,
    run_augrc_closed_form,
    run_perfect_and_constant_ranking,
    run_working_points,
    run_integer_losses,
    run_invalid_shapes,
    run_nan_criterion_counts_as_most_uncertain,
]
