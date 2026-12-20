"""Backend-agnostic tests for the selectors."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from probly.selective_prediction.selectors import (
    CoverageSelector,
    RiskSelector,
    ThresholdSelector,
    selector,
)


def test_selector_factory_builds_each_rule() -> None:
    assert isinstance(selector(threshold=0.1), ThresholdSelector)
    assert isinstance(selector(coverage=0.9), CoverageSelector)
    assert isinstance(selector(risk=0.05, delta=0.1), RiskSelector)
    assert repr(selector(coverage=0.9)) == "selector(coverage=0.9)"


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"threshold": 0.1, "coverage": 0.9}, {"coverage": 0.9, "risk": 0.1, "delta": 0.1}],
)
def test_selector_factory_needs_exactly_one_rule(kwargs: dict[str, float]) -> None:
    with pytest.raises(TypeError, match="exactly one rule"):
        selector(**kwargs)


@pytest.mark.parametrize("kwargs", [{"risk": 0.1}, {"delta": 0.1}])
def test_selector_factory_needs_risk_and_delta_together(kwargs: dict[str, float]) -> None:
    with pytest.raises(TypeError, match="risk and delta must be given together"):
        selector(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"threshold": math.nan}, "must not be NaN"),
        ({"coverage": 0.0}, r"coverage must be in \(0, 1\]"),
        ({"coverage": 1.5}, r"coverage must be in \(0, 1\]"),
        ({"risk": 0.0, "delta": 0.1}, r"risk must be in \(0, 1\)"),
        ({"risk": 0.1, "delta": 1.0}, r"delta must be in \(0, 1\)"),
    ],
)
def test_selector_factory_validates_ranges(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        selector(**kwargs)


def test_threshold_selector_accepts_ties_and_rejects_nan() -> None:
    rule = selector(threshold=0.5)
    assert rule.is_calibrated
    assert rule.calibrate(np.array([1.0])) is rule
    accepted = rule.select(np.array([0.1, 0.5, 0.6, np.nan]))
    np.testing.assert_array_equal(accepted, [True, True, False, False])


def test_select_checks_input() -> None:
    rule = selector(threshold=0.5)
    with pytest.raises(ValueError, match="one-dimensional"):
        rule.select(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="one-dimensional"):
        rule.select(0.1)
    with pytest.raises(ValueError, match="one-dimensional"):
        rule.select([[0.1, 0.2]])


def test_lists_are_accepted_and_give_numpy_masks() -> None:
    rule = selector(coverage=0.5).calibrate([0.4, 0.1, 0.3, 0.2, 0.5])
    assert rule.threshold == 0.3
    accepted = rule.select([0.1, 0.3, 0.6])
    assert isinstance(accepted, np.ndarray)
    assert accepted.dtype == bool
    np.testing.assert_array_equal(accepted, [True, True, False])
    risk_rule = selector(risk=0.2, delta=0.1).calibrate(list(np.linspace(0, 1, 100)), [0] * 100)
    assert risk_rule.threshold == 1.0


def test_pandas_series_are_accepted_and_give_numpy_masks() -> None:
    pd = pytest.importorskip("pandas")
    scores = pd.Series([0.4, 0.1, 0.3, 0.2, 0.5], index=list("abcde"))
    rule = selector(coverage=0.5).calibrate(scores)
    assert rule.threshold == 0.3
    accepted = rule.select(scores)
    assert isinstance(accepted, np.ndarray)
    np.testing.assert_array_equal(accepted, [False, True, True, True, False])


def test_coverage_selector_uses_conformal_quantile() -> None:
    scores = np.arange(1.0, 10.0)  # 9 values: rank ceil(10 * 0.8) = 8
    rule = selector(coverage=0.8)
    assert not rule.is_calibrated
    with pytest.raises(ValueError, match="not calibrated"):
        rule.select(scores)
    rule.calibrate(scores[::-1])
    assert rule.threshold == 8.0
    assert rule.select(scores).sum() == 8


def test_coverage_selector_with_few_instances_warns_and_accepts_everything() -> None:
    with pytest.warns(UserWarning, match="too few calibration instances for coverage=0.9: got 2, and at least 9"):
        rule = selector(coverage=0.9).calibrate(np.array([0.3, 0.1]))
    assert rule.threshold == math.inf
    assert rule.select(np.array([0.0, 1e300, math.inf])).all()
    with pytest.warns(UserWarning, match="no finite number is enough"):
        assert selector(coverage=1.0).calibrate(np.arange(5.0)).threshold == math.inf


def test_coverage_selector_with_just_enough_instances_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rule = selector(coverage=0.9).calibrate(np.arange(9.0))
    assert rule.threshold == 8.0


@pytest.mark.parametrize("n", [1, 2, 9, 10, 50, 99, 333])
def test_coverage_selector_threshold_is_the_exact_order_statistic(n: int) -> None:
    scores = np.random.default_rng(n).permutation(n).astype(float)
    for rank in range(1, n + 1):
        # A coverage of rank / (n + 1) asks for exactly the rank-th smallest value.
        assert selector(coverage=rank / (n + 1)).calibrate(scores).threshold == rank - 1


def test_coverage_selector_float_rank_is_exact() -> None:
    # (n + 1) * coverage = 9.000000000000002 in floats must still give rank 9.
    rule = selector(coverage=0.9).calibrate(np.arange(1.0, 10.0))
    assert rule.threshold == 9.0


def test_coverage_selector_marginal_coverage_holds() -> None:
    rng = np.random.default_rng(0)
    realized = []
    for _ in range(300):
        rule = selector(coverage=0.8).calibrate(rng.random(50))
        realized.append(rule.select(rng.random(200)).mean())
    # Expected coverage is ceil(51 * 0.8) / 51 = 0.804.
    assert np.mean(realized) == pytest.approx(41 / 51, abs=0.01)


def test_calibration_checks_inputs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        selector(coverage=0.9).calibrate(np.zeros(0))
    with pytest.raises(ValueError, match="must not contain NaN"):
        selector(coverage=0.9).calibrate(np.array([0.1, np.nan]))
    with pytest.raises(ValueError, match="one-dimensional"):
        selector(coverage=0.9).calibrate(np.zeros((2, 2)))


def test_risk_selector_start_count() -> None:
    assert selector(risk=0.05, delta=0.1).min_accepted == 45
    assert selector(risk=0.5, delta=0.5).min_accepted == 1
    # 0.9 ** 22 = 0.098 is the first power below delta = 0.1.
    assert selector(risk=0.1, delta=0.1).min_accepted == 22


def test_risk_selector_certifies_error_free_data_fully() -> None:
    scores = np.linspace(0.0, 1.0, 100)
    rule = selector(risk=0.05, delta=0.1).calibrate(scores, np.zeros(100))
    assert rule.threshold == 1.0
    assert selector(risk=0.05, delta=0.1).takes_losses


def test_risk_selector_stops_before_the_errors() -> None:
    scores = np.arange(200.0)
    losses = (scores >= 100).astype(float)
    rule = selector(risk=0.05, delta=0.1).calibrate(scores, losses)
    assert rule.threshold is not None
    # All 100 error-free instances are certified, and a few errors beyond them are still within the bound.
    assert 99.0 <= rule.threshold < 110.0
    accepted = scores <= rule.threshold
    assert losses[accepted].mean() < 0.05


def test_risk_selector_rejects_everything_when_nothing_passes() -> None:
    scores = np.linspace(0.0, 1.0, 100)
    with pytest.warns(UserWarning, match="No threshold could be certified"):
        rule = selector(risk=0.05, delta=0.1).calibrate(scores, np.ones(100))
    assert rule.threshold == -math.inf
    assert not rule.select(scores).any()
    with pytest.warns(UserWarning, match="No threshold could be certified"):
        # Fewer instances than the 45 needed to certify 5% risk at delta = 0.1.
        selector(risk=0.05, delta=0.1).calibrate(np.linspace(0, 1, 40), np.zeros(40))


def test_risk_selector_survives_an_error_among_the_most_certain() -> None:
    """One mislabeled instance at the very top must not make the rule reject everything."""
    scores = np.arange(1000.0)
    losses = np.zeros(1000)
    losses[3] = 1.0
    rule = selector(risk=0.05, delta=0.1).calibrate(scores, losses)
    assert rule.threshold == 999.0


def test_risk_selector_splits_delta_over_its_sequences() -> None:
    """With 120 instances and 45 needed, there are two sequences at level delta / 2, which need 59 instances."""
    scores = np.arange(120.0)
    assert 0.95**58 > 0.05 >= 0.95**59
    with pytest.warns(UserWarning, match="No threshold could be certified"):
        selector(risk=0.05, delta=0.1).calibrate(scores, (scores >= 58).astype(float))
    assert selector(risk=0.05, delta=0.1).calibrate(scores, (scores >= 59).astype(float)).threshold == 58.0


def test_risk_selector_only_budgets_for_sequences_that_fit() -> None:
    """With 100 instances a second sequence would start at 118, so the full delta goes to the first one."""
    scores = np.arange(100.0)
    assert selector(risk=0.05, delta=0.1).calibrate(scores, (scores >= 45).astype(float)).threshold == 44.0


def test_risk_selector_treats_ties_as_one_candidate() -> None:
    scores = np.repeat([0.1, 0.2, 0.3], 60)
    losses = np.concatenate([np.zeros(60), np.zeros(60), np.ones(60)])
    rule = selector(risk=0.05, delta=0.1).calibrate(scores, losses)
    assert rule.threshold == 0.2
    permutation = np.random.default_rng(0).permutation(180)
    permuted = selector(risk=0.05, delta=0.1).calibrate(scores[permutation], losses[permutation])
    assert permuted.threshold == 0.2


def test_risk_selector_checks_inputs() -> None:
    rule = selector(risk=0.1, delta=0.1)
    with pytest.raises(TypeError, match="needs the losses"):
        rule.calibrate(np.zeros(5))
    with pytest.raises(ValueError, match="same length"):
        rule.calibrate(np.zeros(5), np.zeros(4))
    with pytest.raises(ValueError, match="zero-one losses"):
        rule.calibrate(np.zeros(5), np.full(5, 0.5))
    assert rule.threshold is None


@pytest.mark.parametrize("method", ["learn_then_test", "sgr"])
@pytest.mark.parametrize(
    ("num_calibration", "risk", "delta", "slope", "decimals"),
    [(500, 0.1, 0.1, 0.3, None), (2000, 0.05, 0.1, 0.2, None), (300, 0.1, 0.2, 1.0, None), (500, 0.1, 0.1, 0.3, 1)],
)
def test_risk_selector_guarantee_holds_in_simulation(
    num_calibration: int, risk: float, delta: float, slope: float, decimals: int | None, method: str
) -> None:
    """The true selective risk exceeds the target in at most a fraction delta of calibration draws.

    The uncertainty is uniform on [0, 1] and the error probability is ``slope * uncertainty``, so the true risk of
    a threshold is known and crosses the target inside the range. With ``decimals`` the scores are rounded, which
    creates many ties.
    """
    rng = np.random.default_rng(0)
    population = rng.random(200_000)
    if decimals is not None:
        population = np.round(population, decimals)
    error_probability = slope * population

    num_trials = 1000
    violations = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(num_trials):
            index = rng.integers(0, len(population), size=num_calibration)
            losses = (rng.random(num_calibration) < error_probability[index]).astype(float)
            threshold = selector(risk=risk, delta=delta, method=method).calibrate(population[index], losses).threshold
            accepted = population <= threshold
            if accepted.any() and error_probability[accepted].mean() > risk:
                violations += 1
    # Three standard errors of slack on the nominal level.
    assert violations / num_trials <= delta + 3 * math.sqrt(delta * (1 - delta) / num_trials)


def test_sgr_method_is_built_by_the_factory() -> None:
    rule = selector(risk=0.05, delta=0.1, method="sgr")
    assert rule.method == "sgr"
    assert repr(rule) == "selector(risk=0.05, delta=0.1, method='sgr')"
    assert selector(risk=0.05, delta=0.1).method == "learn_then_test"
    assert repr(selector(risk=0.05, delta=0.1)) == "selector(risk=0.05, delta=0.1)"
    with pytest.raises(ValueError, match="'learn_then_test' or 'sgr'"):
        selector(risk=0.05, delta=0.1, method="other")
    with pytest.raises(TypeError, match="needs risk"):
        selector(coverage=0.9, method="sgr")


def test_sgr_certifies_error_free_data_and_stops_before_errors() -> None:
    scores = np.arange(1024.0)
    rule = selector(risk=0.05, delta=0.1, method="sgr").calibrate(scores, np.zeros(1024))
    # The binary search takes ceil(log2(n)) steps, so it can stop one candidate short of the last one.
    assert rule.threshold >= 1022.0
    losses = (scores >= 512).astype(float)
    rule = selector(risk=0.05, delta=0.1, method="sgr").calibrate(scores, losses)
    assert 500.0 <= rule.threshold < 560.0
    assert losses[scores <= rule.threshold].mean() < 0.05


def test_sgr_tests_at_level_delta_over_log_n() -> None:
    """With 64 instances SGR runs 6 tests at level 0.1 / 6, which no 64 error-free instances can pass."""
    assert 0.95**64 > 0.1 / 6
    scores = np.arange(64.0)
    with pytest.warns(UserWarning, match="No threshold could be certified"):
        rejected = selector(risk=0.05, delta=0.1, method="sgr").calibrate(scores, np.zeros(64))
    assert rejected.threshold == -math.inf
    # Learn then Test runs a single sequence at the full level here and certifies everything.
    assert selector(risk=0.05, delta=0.1).calibrate(scores, np.zeros(64)).threshold == 63.0


def test_sgr_is_no_more_lenient_than_its_level_allows() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(800)
    losses = (rng.random(800) < 0.4 * scores).astype(float)
    sgr = selector(risk=0.1, delta=0.1, method="sgr").calibrate(scores, losses)
    accepted = scores <= sgr.threshold
    assert accepted.any()
    assert losses[accepted].mean() < 0.1
