"""NumPy backend tests for selective prediction."""

from __future__ import annotations

import numpy as np
import pytest

from probly.evaluation.selective_prediction import selective_prediction


def test_selective_prediction_shapes() -> None:
    rng = np.random.default_rng()
    auroc, bin_losses = selective_prediction(rng.random(10), rng.random(10), n_bins=5)
    assert isinstance(auroc, float)
    assert isinstance(bin_losses, np.ndarray)
    assert bin_losses.shape == (5,)


def test_selective_prediction_order() -> None:
    criterion = np.linspace(0, 1, 10)
    losses = np.linspace(0, 1, 10)
    _, bin_losses = selective_prediction(criterion, losses, n_bins=5)
    assert np.all(np.diff(bin_losses) <= 0)


def test_selective_prediction_exact_values() -> None:
    criterion = np.array([3.0, 1.0, 2.0, 0.0])
    losses = np.array([30.0, 10.0, 20.0, 0.0])
    aurc, bin_losses = selective_prediction(criterion, losses, n_bins=2)
    np.testing.assert_array_equal(bin_losses, [15.0, 5.0])
    assert aurc == 10.0


def test_selective_prediction_too_many_bins() -> None:
    rng = np.random.default_rng()
    with pytest.raises(ValueError, match="The number of bins can not be larger than the number of elements criterion"):
        selective_prediction(rng.random(5), rng.random(5), n_bins=10)


def test_selective_prediction_breaks_ties_by_input_order() -> None:
    # Equal criteria: earlier elements are rejected first, so the curve is deterministic.
    criterion = np.array([1.0, 1.0, 1.0, 1.0])
    losses = np.array([0.0, 10.0, 20.0, 30.0])
    _, bin_losses = selective_prediction(criterion, losses, n_bins=2)
    np.testing.assert_allclose(np.asarray(bin_losses), [15.0, 25.0])


def test_evaluate_selective_prediction_defaults_and_working_points() -> None:
    from probly.evaluation.selective_prediction import evaluate_selective_prediction  # noqa: PLC0415

    criterion = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    losses = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
    result = evaluate_selective_prediction(criterion, losses)
    assert set(result) == {"aurc", "augrc", "risk@1", "risk@1:coverage"}
    assert result["risk@1"] == pytest.approx(0.4)
    assert all(isinstance(value, float) for value in result.values())

    result = evaluate_selective_prediction(criterion, losses, metrics=["risk@60%", "coverage@0.25"])
    assert result["risk@60%"] == pytest.approx(1 / 3)
    assert result["risk@60%:coverage"] == pytest.approx(0.6)
    assert result["coverage@0.25"] == pytest.approx(0.8)
    assert result["coverage@0.25:risk"] == pytest.approx(0.25)
    assert evaluate_selective_prediction(criterion, losses, metrics="aurc").keys() == {"aurc"}


def test_evaluate_selective_prediction_all_and_spelling() -> None:
    from probly.evaluation.selective_prediction import evaluate_selective_prediction  # noqa: PLC0415

    criterion = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    losses = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
    everything = evaluate_selective_prediction(criterion, losses, metrics="all")
    assert everything == evaluate_selective_prediction(criterion, losses)
    assert set(everything) == {"aurc", "augrc", "risk@1", "risk@1:coverage"}
    # As in evaluate_ood, names are matched without case and spaces, and the keys are the names as given.
    result = evaluate_selective_prediction(criterion, losses, metrics=["AURC", " Risk @ 60% "])
    assert set(result) == {"AURC", " Risk @ 60% ", " Risk @ 60% :coverage"}
    assert result["AURC"] == everything["aurc"]
    assert result[" Risk @ 60% "] == pytest.approx(1 / 3)
