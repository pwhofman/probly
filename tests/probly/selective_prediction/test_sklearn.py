"""scikit-learn tests for selective predictors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from probly.representer import representer
from probly.selective_prediction import selective_predictor, selector as make_selector

_RNG = np.random.default_rng(0)
X = _RNG.normal(size=(600, 4))
Y = (X[:, 0] + 0.5 * _RNG.normal(size=600) > 0).astype(int)
TRAIN, CALIB, TEST = slice(0, 200), slice(200, 400), slice(400, 600)


@pytest.mark.parametrize("classes", [np.array(["cat", "dog"]), np.array([-1, 1]), np.array([False, True])])
def test_estimator_predicts_and_is_evaluated_on_its_labels(classes: np.ndarray) -> None:
    y = classes[Y]
    estimator = LogisticRegression().fit(X[TRAIN], y[TRAIN])
    sp = selective_predictor(representer(estimator), selector=make_selector(risk=0.15, delta=0.1))
    sp.calibrate(y[CALIB], X[CALIB])

    out = sp.predict(X[TEST])
    result = sp.evaluate(y[TEST], X[TEST])

    assert out.prediction.dtype == classes.dtype
    np.testing.assert_array_equal(out.prediction, estimator.predict(X[TEST]))
    assert result["risk@1"] == pytest.approx(1.0 - estimator.score(X[TEST], y[TEST]))
    assert result["selected:risk"] == pytest.approx((out.prediction != y[TEST])[out.accepted].mean())


@pytest.mark.parametrize("estimator", [LogisticRegression(), GaussianProcessClassifier()], ids=["logistic", "gp"])
def test_batched_results_equal_the_unbatched_ones(estimator: Any) -> None:  # noqa: ANN401
    estimator.fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(representer(estimator), selector=make_selector(threshold=0.2))

    batched, whole = sp.predict(X[TEST], batch_size=33), sp.predict(X[TEST])

    np.testing.assert_array_equal(batched.prediction, whole.prediction)
    np.testing.assert_allclose(batched.uncertainty, whole.uncertainty, rtol=0, atol=1e-12)


def test_list_of_estimators_uses_the_labels_its_members_agree_on() -> None:
    y = np.where(Y == 1, 1, -1)
    members = [LogisticRegression().fit(X[i:200:3], y[i:200:3]) for i in range(3)]
    sp = selective_predictor(representer(members), selector=make_selector(threshold=1.0, notion="epistemic"))

    out = sp.predict(X[TEST])

    assert set(np.unique(out.prediction)) == {-1, 1}
    assert sp.evaluate(y[TEST], X[TEST])["risk@1"] == pytest.approx(np.mean(out.prediction != y[TEST]))


def test_list_of_estimators_with_different_labels_raises() -> None:
    members = [LogisticRegression().fit(X[TRAIN], labels[Y[TRAIN]]) for labels in (np.array([0, 1]), np.array([1, 2]))]
    sp = selective_predictor(representer(members), selector=make_selector(threshold=1.0))

    with pytest.raises(ValueError, match="different classes_"):
        sp.predict(X[TEST])


def test_gaussian_process_needs_no_custom_functions() -> None:
    y = X[:, 0] + 0.1 * _RNG.normal(size=600)
    gp = GaussianProcessRegressor(alpha=0.1).fit(X[TRAIN], y[TRAIN])
    sp = selective_predictor(representer(gp), selector=make_selector(coverage=0.8)).calibrate(None, X[CALIB])

    out, batched = sp.predict(X[TEST]), sp.predict(X[TEST], batch_size=33)

    mean, std = gp.predict(X[TEST], return_std=True)
    np.testing.assert_allclose(out.prediction, mean)
    np.testing.assert_allclose(out.uncertainty, std**2)
    np.testing.assert_allclose(batched.uncertainty, out.uncertainty)
    assert sp.evaluate(y[TEST], X[TEST])["risk@1"] == pytest.approx(np.mean((mean - y[TEST]) ** 2))


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_list_of_regressors_is_an_ensemble(num_outputs: int) -> None:
    y = X[:, 0] if num_outputs == 1 else X[:, :2]
    y = y + _RNG.normal(size=y.shape)
    members = [Ridge().fit(X[i:200:3], y[i:200:3]) for i in range(3)]
    sp = selective_predictor(representer(members), selector=make_selector(threshold=1.0))

    out = sp.predict(X[TEST])

    predictions = np.stack([member.predict(X[TEST]) for member in members]).reshape(3, 200, num_outputs)
    np.testing.assert_allclose(out.uncertainty, predictions.var(0).sum(-1))
    errors = (predictions.mean(0) - y[TEST].reshape(200, num_outputs)) ** 2
    assert sp.evaluate(y[TEST], X[TEST])["risk@1"] == pytest.approx(errors.sum(-1).mean())
