"""Tests for the scikit-learn flavor of the selective predictor."""

from __future__ import annotations

import pickle
import subprocess
import sys
from typing import Any
import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.base import clone
from sklearn.datasets import make_classification, make_moons, make_regression
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from probly.metrics import squared_error_per_instance, zero_one_loss_per_instance
from probly.predictor import predict
from probly.quantification import mutual_information
from probly.representation.distribution import CategoricalDistributionSample
from probly.selective_prediction import SelectivePredictor, selective_predictor, selector
from probly.selective_prediction._common import GenericSelectivePredictor
from probly.selective_prediction.sklearn import SklearnSelectivePredictor

X, Y = make_moons(600, noise=0.3, random_state=0)
TRAIN, CALIB, TEST = slice(0, 300), slice(300, 450), slice(450, 600)
XR, YR = make_regression(400, 3, noise=20.0, random_state=0)
RTRAIN, RCALIB, RTEST = slice(0, 200), slice(200, 300), slice(300, 400)
NAMES = np.array(["cat", "dog"])


@pytest.fixture(scope="module")
def forest() -> RandomForestClassifier:
    return RandomForestClassifier(30, min_samples_leaf=5, random_state=0).fit(X[TRAIN], Y[TRAIN])


@pytest.fixture(scope="module")
def forest_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(30, random_state=0).fit(XR[RTRAIN], YR[RTRAIN])


@pytest.fixture(scope="module")
def logistic() -> LogisticRegression:
    return LogisticRegression().fit(X[TRAIN], Y[TRAIN])


@pytest.fixture(scope="module")
def gaussian_process() -> GaussianProcessRegressor:
    return GaussianProcessRegressor(alpha=1.0).fit(XR[RTRAIN], YR[RTRAIN])


# -- the wrapper pattern


def test_estimator_gives_the_sklearn_flavor(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8)
    assert isinstance(sp, SklearnSelectivePredictor)
    assert isinstance(sp, SelectivePredictor)
    assert not isinstance(logistic, SelectivePredictor)
    assert sp.predictor is logistic
    assert sp.estimator is logistic
    sp.estimator = logistic
    assert sp.predictor is logistic
    assert not hasattr(sp, "base")


def test_probly_predict_calls_the_selective_predictor(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8).fit(X[CALIB])
    np.testing.assert_array_equal(predict(sp, X[TEST]).accepted, sp.predict(X[TEST]).accepted)
    direct = SklearnSelectivePredictor(logistic, criterion="total", threshold=sp.threshold_)
    assert isinstance(direct, SelectivePredictor)
    np.testing.assert_array_equal(predict(direct, X[TEST]).accepted, sp.predict(X[TEST]).accepted)


def test_list_of_estimators_gives_the_generic_flavor(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(list(forest.estimators_), criterion="epistemic", coverage=0.8)
    assert type(sp) is GenericSelectivePredictor
    assert isinstance(sp, SelectivePredictor)
    assert 0.6 <= sp.calibrate(None, X[CALIB]).predict(X[TEST]).coverage <= 1.0


# -- forests and bagging: the sample of the members, through the plain representer


@pytest.mark.parametrize("model", [RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier])
@pytest.mark.parametrize("criterion", ["total", "aleatoric", "epistemic", mutual_information])
def test_member_ensembles_have_all_notions(model: type, criterion: object) -> None:
    leaves = {"min_samples_leaf": 5}
    options = {"estimator": DecisionTreeClassifier(**leaves)} if model is BaggingClassifier else leaves
    estimator = model(n_estimators=20, random_state=0, **options).fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion=criterion, coverage=0.8).fit(X[CALIB])
    assert isinstance(sp.representer_.represent(X[TEST]), CategoricalDistributionSample)
    out = sp.predict(X[TEST])
    assert out.uncertainty.shape == (150,)
    assert out.accepted.dtype == bool
    assert out.coverage >= 0.6


def test_forest_total_matches_predict_proba(forest: RandomForestClassifier) -> None:
    out = selective_predictor(forest, criterion="total", threshold=0.2).predict(X[TEST])
    probabilities = forest.predict_proba(X[TEST])
    np.testing.assert_allclose(out.decision.probabilities, probabilities, atol=1e-12)
    np.testing.assert_allclose(out.uncertainty, 1.0 - probabilities.max(-1), atol=1e-12)


@pytest.mark.parametrize("options", [{"max_features": 0.5}, {"bootstrap_features": True}])
def test_bagging_members_get_their_own_feature_columns(options: dict[str, object]) -> None:
    features, labels = make_classification(400, 6, n_informative=4, random_state=0)
    bagging = BaggingClassifier(LogisticRegression(), n_estimators=8, random_state=0, **options)
    bagging.fit(features[:300], labels[:300])
    out = selective_predictor(bagging, criterion="total", threshold=1.0).predict(features[300:])
    np.testing.assert_allclose(out.decision.probabilities, bagging.predict_proba(features[300:]), atol=1e-12)


def test_forest_regressor_epistemic_is_the_variance_over_trees(forest_regressor: RandomForestRegressor) -> None:
    sp = selective_predictor(forest_regressor, criterion="epistemic", coverage=0.8).fit(XR[RCALIB])
    out = sp.predict(XR[RTEST])
    trees = np.stack([tree.predict(XR[RTEST]) for tree in forest_regressor.estimators_])
    np.testing.assert_allclose(out.decision, forest_regressor.predict(XR[RTEST]))
    np.testing.assert_allclose(out.prediction, forest_regressor.predict(XR[RTEST]))
    assert np.corrcoef(out.uncertainty, trees.var(0))[0, 1] > 0.999


def test_fully_grown_trees_warn_about_a_constant_aleatoric_criterion() -> None:
    estimator = RandomForestClassifier(20, random_state=0).fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion="aleatoric", coverage=0.8)
    with pytest.warns(UserWarning, match="does not distinguish"):
        sp.fit(X[CALIB])


def test_boosting_has_total_only() -> None:
    estimator = GradientBoostingClassifier(n_estimators=10, random_state=0).fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8)
    assert sp.fit(X[CALIB]).predict(X[TEST]).coverage > 0.6
    with pytest.raises(KeyError, match="only 'total'"):
        selective_predictor(estimator, criterion="epistemic", coverage=0.8).fit(X[CALIB])


# -- classifiers: criterion, rule and labels


def test_abstaining_lowers_the_error(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.7).fit(X[CALIB])
    result = sp.evaluate(Y[TEST], X[TEST])
    assert 0.55 <= result["coverage"] <= 0.85
    assert result["selective_risk"] < result["risk"]


@pytest.mark.parametrize("method", ["learn_then_test", "sgr"])
def test_risk_rule_on_a_forest(forest: RandomForestClassifier, method: str) -> None:
    sp = selective_predictor(forest, criterion="total", risk=0.1, delta=0.1, method=method).fit(X[CALIB], Y[CALIB])
    result = sp.evaluate(Y[TEST], X[TEST])
    assert sp.get_params(deep=False)["method"] == method
    assert result["coverage"] > 0.0
    assert result["selective_risk"] <= 0.15


def test_plain_classifier_has_total_only(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8).fit(X[CALIB])
    assert 0.65 <= sp.predict(X[TEST]).coverage <= 0.95
    with pytest.raises(KeyError, match="only 'total'"):
        selective_predictor(logistic, criterion="epistemic", coverage=0.8).fit(X[CALIB])


def test_gaussian_process_classifier() -> None:
    estimator = GaussianProcessClassifier().fit(X[:100], Y[:100])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8).fit(X[CALIB])
    assert sp.evaluate(Y[TEST], X[TEST])["selective_risk"] <= 0.2


@pytest.mark.parametrize("classes", [NAMES, np.array([-1, 1]), np.array([0, 1])])
def test_prediction_holds_the_labels_of_the_classifier(classes: np.ndarray) -> None:
    estimator = LogisticRegression().fit(X[TRAIN], classes[Y[TRAIN]])
    out = selective_predictor(estimator, criterion="total", threshold=0.3).predict(X[TEST])
    assert isinstance(out.prediction, np.ndarray)
    assert out.prediction.dtype == classes.dtype
    np.testing.assert_array_equal(out.prediction, estimator.predict(X[TEST]))
    np.testing.assert_array_equal(out.prediction[out.accepted], estimator.predict(X[TEST][out.accepted]))
    np.testing.assert_allclose(out.decision.probabilities, estimator.predict_proba(X[TEST]))


def test_custom_decider_keeps_its_decision_as_the_prediction(logistic: LogisticRegression) -> None:
    def confident_class(representation: Any) -> np.ndarray:  # noqa: ANN401
        return (representation.probabilities[:, 1] > 0.9).astype(int)

    sp = selective_predictor(
        logistic, criterion=lambda rep: 1.0 - rep.probabilities.max(-1), threshold=0.3, decider=confident_class
    )
    out = sp.predict(X[TEST])
    np.testing.assert_array_equal(out.prediction, (logistic.predict_proba(X[TEST])[:, 1] > 0.9).astype(int))
    assert out.prediction is out.decision


def test_original_labels_are_mapped_through_classes() -> None:
    estimator = RandomForestClassifier(20, min_samples_leaf=5, random_state=0).fit(X[TRAIN], NAMES[Y[TRAIN]])
    sp = selective_predictor(estimator, criterion="total", risk=0.1, delta=0.1).fit(X[CALIB], NAMES[Y[CALIB]])
    result = sp.evaluate(NAMES[Y[TEST]], X[TEST])
    assert result["risk"] == pytest.approx(1.0 - estimator.score(X[TEST], NAMES[Y[TEST]]))
    with pytest.raises(ValueError, match="not trained on"):
        sp.evaluate(np.array(["bird"] * 150), X[TEST])


def test_builtin_loss_maps_labels_like_the_default_loss() -> None:
    labels = np.where(Y == 1, 1, -1)
    estimator = LogisticRegression().fit(X[TRAIN], labels[TRAIN])
    default = selective_predictor(estimator, criterion="total", coverage=0.8).fit(X[CALIB])
    explicit = selective_predictor(estimator, criterion="total", coverage=0.8, loss=zero_one_loss_per_instance).fit(
        X[CALIB]
    )
    expected = 1.0 - estimator.score(X[TEST], labels[TEST])
    assert default.evaluate(labels[TEST], X[TEST])["risk"] == pytest.approx(expected)
    assert explicit.evaluate(labels[TEST], X[TEST])["risk"] == pytest.approx(expected)


def test_evaluate_of_a_prediction_equals_what_it_implies() -> None:
    estimator = LogisticRegression().fit(X[TRAIN], NAMES[Y[TRAIN]])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8).fit(X[CALIB])
    out = sp.predict(X[TEST])
    result = sp.evaluate(NAMES[Y[TEST]], prediction=out)
    errors = out.prediction != NAMES[Y[TEST]]
    assert result["risk"] == pytest.approx(errors.mean())
    assert result["coverage"] == pytest.approx(out.coverage)
    assert result["selective_risk"] == pytest.approx(errors[out.accepted].mean())
    assert result == pytest.approx(sp.evaluate(NAMES[Y[TEST]], X[TEST]))
    with pytest.raises(TypeError, match="both"):
        sp.evaluate(NAMES[Y[TEST]], X[TEST], prediction=out)
    with pytest.raises(TypeError, match="neither"):
        sp.evaluate(NAMES[Y[TEST]])


# -- regression


def test_gaussian_process_regressor_uses_the_predictive_variance(gaussian_process: GaussianProcessRegressor) -> None:
    sp = selective_predictor(gaussian_process, criterion="total", coverage=0.8).fit(XR[RCALIB])
    out = sp.predict(XR[RTEST])
    mean, std = gaussian_process.predict(XR[RTEST], return_std=True)
    np.testing.assert_allclose(out.prediction, mean)
    np.testing.assert_allclose(out.decision, mean)
    np.testing.assert_allclose(out.uncertainty, std**2)
    result = sp.evaluate(YR[RTEST], XR[RTEST])
    assert result["risk"] == pytest.approx(np.mean((mean - YR[RTEST]) ** 2))
    assert result["selective_risk"] == pytest.approx(np.mean((mean - YR[RTEST])[out.accepted] ** 2))


def test_regression_rejects_the_risk_rule_under_the_squared_error(gaussian_process: GaussianProcessRegressor) -> None:
    sp = selective_predictor(gaussian_process, criterion="total", risk=0.1, delta=0.1)
    with pytest.raises(ValueError, match="0 or 1"):
        sp.fit(XR[RCALIB], YR[RCALIB])


def test_regression_with_a_zero_one_loss_supports_the_risk_rule(gaussian_process: GaussianProcessRegressor) -> None:
    def too_far(decision: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (np.abs(decision - y) > 60.0).astype(float)

    def variance(representation: Any) -> np.ndarray:  # noqa: ANN401
        return representation.var

    by_name = selective_predictor(gaussian_process, criterion="total", risk=0.3, delta=0.2, loss=too_far)
    with pytest.raises(NotImplementedError, match="criterion as a function"):
        by_name.fit(XR[RCALIB], YR[RCALIB])
    sp = selective_predictor(gaussian_process, criterion=variance, risk=0.3, delta=0.2, loss=too_far)
    sp.fit(XR[RCALIB], YR[RCALIB])
    out = sp.predict(XR[RTEST])
    _, std = gaussian_process.predict(XR[RTEST], return_std=True)
    np.testing.assert_allclose(out.uncertainty, std**2)
    assert 0.0 <= sp.evaluate(YR[RTEST], prediction=out)["risk"] <= 1.0


def test_list_of_regressors_is_an_ensemble() -> None:
    rng = np.random.default_rng(0)
    members = []
    for _ in range(5):
        index = rng.integers(0, 200, 200)
        members.append(Ridge().fit(XR[index], YR[index]))
    sp = selective_predictor(members, criterion="epistemic", coverage=0.8).calibrate(None, XR[RCALIB])
    assert 0.6 <= sp.predict(XR[RTEST]).coverage <= 1.0


def test_plain_regressor_points_to_an_ensemble() -> None:
    with pytest.raises(NotImplementedError) as info:
        selective_predictor(Ridge().fit(XR[RTRAIN], YR[RTRAIN]), criterion="total", coverage=0.8)
    note = " ".join(info.value.__notes__)
    assert "regressor" in note
    assert "ensemble" in note


def test_gaussian_process_works_in_a_fresh_interpreter() -> None:
    code = (
        "import numpy as np\n"
        "from sklearn.gaussian_process import GaussianProcessRegressor\n"
        "from probly.selective_prediction import selective_predictor\n"
        "x = np.linspace(0, 1, 20)[:, None]\n"
        "gp = GaussianProcessRegressor(alpha=0.1).fit(x, x[:, 0])\n"
        "print(selective_predictor(gp, criterion='total', coverage=0.5).fit(x).predict(x).coverage)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, result.stderr
    assert 0.4 <= float(result.stdout.strip().splitlines()[-1]) <= 0.7


# -- batching


def test_batched_results_equal_the_unbatched_ones(logistic: LogisticRegression) -> None:
    whole = selective_predictor(logistic, criterion="total", coverage=0.8).fit(X[CALIB])
    batched = selective_predictor(logistic, criterion="total", coverage=0.8).fit(X[CALIB], batch_size=40)
    assert batched.threshold_ == whole.threshold_
    out, reference = batched.predict(X[TEST], batch_size=40), whole.predict(X[TEST])
    np.testing.assert_array_equal(out.prediction, reference.prediction)
    np.testing.assert_allclose(out.decision.probabilities, reference.decision.probabilities, rtol=0, atol=1e-15)
    np.testing.assert_allclose(out.uncertainty, reference.uncertainty, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(out.accepted, reference.accepted)
    assert batched.evaluate(Y[TEST], X[TEST], batch_size=40) == pytest.approx(whole.evaluate(Y[TEST], X[TEST]))


def test_batched_regression_equals_the_unbatched_one(gaussian_process: GaussianProcessRegressor) -> None:
    sp = selective_predictor(gaussian_process, criterion="total", threshold=1.0)
    out, reference = sp.predict(XR[RTEST], batch_size=33), sp.predict(XR[RTEST])
    assert isinstance(out.prediction, np.ndarray)
    np.testing.assert_allclose(out.prediction, reference.prediction, rtol=1e-12)
    np.testing.assert_allclose(out.uncertainty, reference.uncertainty, rtol=1e-9)


# -- the scikit-learn estimator interface


def test_fit_requires_a_fitted_estimator() -> None:
    sp = selective_predictor(RandomForestClassifier(5), criterion="total", coverage=0.8)
    with pytest.raises(NotFittedError):
        sp.fit(X[CALIB])


def test_predict_before_fit_raises_not_fitted_and_names_fit(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8)
    with pytest.raises(NotFittedError, match=r"fit\(X_calib"):
        sp.predict(X[TEST])


def test_sklearn_fitted_state_follows_calibration(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8)
    with pytest.raises(NotFittedError):
        check_is_fitted(sp)
    check_is_fitted(sp.fit(X[CALIB]))
    check_is_fitted(selective_predictor(logistic, criterion="total", threshold=0.2))


def test_get_params_set_params_and_clone(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8).fit(X[CALIB])
    params = sp.get_params(deep=False)
    assert set(params) == {
        "predictor",
        "criterion",
        "coverage",
        "risk",
        "delta",
        "threshold",
        "selector",
        "method",
        "loss",
        "decider",
        "representer_kwargs",
    }
    assert params["criterion"] == "total"
    assert params["coverage"] == 0.8
    assert params["predictor"] is logistic
    assert "predictor__C" in sp.get_params()
    copy = clone(sp)
    assert isinstance(copy, SklearnSelectivePredictor)
    assert isinstance(copy, SelectivePredictor)
    assert not copy.is_calibrated
    sp.set_params(coverage=0.5)
    assert not sp.is_calibrated
    assert sp.fit(X[CALIB]).predict(X[TEST]).coverage < 0.7
    with pytest.raises(TypeError):
        sp.set_params(coverage=None)
    assert "coverage" in repr(copy)


def test_failed_set_params_leaves_the_estimator_unchanged(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", risk=0.2, delta=0.1).fit(X[CALIB], Y[CALIB])
    threshold = sp.threshold_
    with pytest.raises(TypeError):
        sp.set_params(coverage=0.5)
    assert sp.get_params(deep=False)["coverage"] is None
    assert sp.threshold_ == threshold
    assert isinstance(clone(sp), SklearnSelectivePredictor)


def test_cloned_predictor_with_a_selector_is_not_calibrated(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", selector=selector(coverage=0.8)).fit(X[CALIB])
    assert sp.is_calibrated
    assert not clone(sp).is_calibrated
    assert not sp.set_params(criterion=lambda rep: 1.0 - rep.probabilities.max(-1)).is_calibrated


def test_representer_options_are_one_dictionary(logistic: LogisticRegression) -> None:
    with pytest.raises(TypeError) as info:
        selective_predictor(logistic, criterion="total", coverage=0.8, num_samples=3)
    assert any("num_samples" in note for note in info.value.__notes__)
    with pytest.raises(TypeError):
        SklearnSelectivePredictor(logistic, criterion="total", coverage=0.8, representer_kwargs={"num_samples": 3})
    sp = SklearnSelectivePredictor(logistic, criterion="total", coverage=0.8, representer_kwargs={})
    assert sp.get_params(deep=False)["representer_kwargs"] == {}


def test_pickle_round_trip_keeps_the_threshold(logistic: LogisticRegression) -> None:
    sp = selective_predictor(logistic, criterion="total", coverage=0.8).fit(X[CALIB])
    restored = pickle.loads(pickle.dumps(sp))  # noqa: S301
    assert restored.threshold_ == sp.threshold_
    np.testing.assert_array_equal(restored.predict(X[TEST]).accepted, sp.predict(X[TEST]).accepted)


def test_data_frames_and_series_are_accepted(gaussian_process: GaussianProcessRegressor) -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=["a", "b"])
    estimator = RandomForestClassifier(10, min_samples_leaf=5, random_state=0).fit(frame[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.fit(frame[CALIB])
        assert "selective_risk" in sp.evaluate(pd.Series(Y[TEST]), frame[TEST])
        batched = sp.predict(frame[TEST], batch_size=64)
    np.testing.assert_array_equal(batched.prediction, estimator.predict(frame[TEST]))
    rp = selective_predictor(gaussian_process, criterion="total", coverage=0.8).fit(XR[RCALIB])
    assert rp.evaluate(pd.Series(YR[RTEST]), XR[RTEST])["risk"] == pytest.approx(
        rp.evaluate(list(YR[RTEST]), XR[RTEST])["risk"]
    )


def test_squared_error_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="do not match"):
        squared_error_per_instance(np.zeros((2, 3)), np.zeros((3, 2)))
    np.testing.assert_allclose(squared_error_per_instance(np.ones((3, 1)), np.zeros(3)), np.ones(3))


def test_a_forest_predictor_can_be_pickled_and_copied() -> None:
    import copy  # noqa: PLC0415

    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4))
    y = (x[:, 0] > 0).astype(int)
    forest = RandomForestClassifier(n_estimators=5, min_samples_leaf=3, random_state=0).fit(x, y)
    sp = selective_predictor(forest, criterion="total", coverage=0.8).fit(x)
    for restored in (pickle.loads(pickle.dumps(sp)), copy.deepcopy(sp)):  # noqa: S301
        assert restored.threshold_ == sp.threshold_
        np.testing.assert_array_equal(restored.predict(x).accepted, sp.predict(x).accepted)


def test_a_list_of_classifiers_keeps_their_labels() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = np.where(x[:, 0] > 0.5, 1, -1)
    members = [LogisticRegression().fit(x[i::3], y[i::3]) for i in range(3)]
    sp = selective_predictor(members, criterion="epistemic", threshold=1.0)
    out = sp.predict(x)
    assert set(np.unique(out.prediction)) <= {-1, 1}
    assert sp.evaluate(y, x)["risk"] == pytest.approx(np.mean(out.prediction != y))


def test_risk_rule_for_regression_with_a_tolerance_loss() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, size=(200, 1))
    y = np.sin(x[:, 0]) + rng.normal(scale=0.1, size=200)
    gp = GaussianProcessRegressor(alpha=0.01).fit(x[:50], y[:50])
    sp = selective_predictor(
        gp,
        criterion=lambda gaussian: gaussian.var,
        risk=0.3,
        delta=0.1,
        loss=lambda prediction, target: np.abs(prediction - target) > 0.3,
    ).fit(x[50:], y[50:])
    assert sp.is_calibrated
