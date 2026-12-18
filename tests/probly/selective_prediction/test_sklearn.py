"""Tests for the scikit-learn flavor of the selective predictor."""

from __future__ import annotations

import pickle
import subprocess
import sys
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
from sklearn.utils.validation import check_is_fitted

from probly.metrics import squared_error_per_instance, zero_one_loss_per_instance
from probly.quantification import mutual_information
from probly.representation.distribution import CategoricalDistributionSample, GaussianDistribution
from probly.representer import representer
from probly.representer.sampler.sklearn import SklearnEnsembleSampler
from probly.selective_prediction import SelectivePredictor, selective_predictor, selector
from probly.selective_prediction.sklearn import SklearnSelectivePredictor

X, Y = make_moons(600, noise=0.3, random_state=0)
TRAIN, CALIB, TEST = slice(0, 300), slice(300, 450), slice(450, 600)
XR, YR = make_regression(400, 3, noise=20.0, random_state=0)
RTRAIN, RCALIB, RTEST = slice(0, 200), slice(200, 300), slice(300, 400)


@pytest.fixture(scope="module")
def forest() -> RandomForestClassifier:
    return RandomForestClassifier(30, min_samples_leaf=5, random_state=0).fit(X[TRAIN], Y[TRAIN])


@pytest.fixture(scope="module")
def forest_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(30, random_state=0).fit(XR[RTRAIN], YR[RTRAIN])


def test_estimator_gives_the_sklearn_flavor(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.8)
    assert isinstance(sp, SklearnSelectivePredictor)
    assert isinstance(sp, SelectivePredictor)
    assert isinstance(sp.representer_, SklearnEnsembleSampler)


def test_list_of_estimators_gives_the_generic_class(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(list(forest.estimators_), criterion="epistemic", coverage=0.8)
    assert type(sp) is SelectivePredictor
    assert 0.6 <= sp.calibrate(None, X[CALIB]).predict(X[TEST]).coverage <= 1.0


@pytest.mark.parametrize("model", [RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier])
@pytest.mark.parametrize("criterion", ["total", "aleatoric", "epistemic", mutual_information])
def test_member_ensembles_have_all_notions(model: type, criterion: object) -> None:
    options = {} if model is BaggingClassifier else {"min_samples_leaf": 5}
    estimator = model(n_estimators=20, random_state=0, **options).fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion=criterion, coverage=0.8).fit(X[CALIB])
    out = sp.predict(X[TEST])
    assert isinstance(out.representation, CategoricalDistributionSample)
    assert out.uncertainty.shape == (150,)
    assert out.accepted.dtype == bool
    assert out.coverage >= 0.6


def test_forest_total_matches_predict_proba(forest: RandomForestClassifier) -> None:
    out = selective_predictor(forest, criterion="total", threshold=0.2).predict(X[TEST])
    probabilities = forest.predict_proba(X[TEST])
    np.testing.assert_allclose(out.decision.probabilities, probabilities, atol=1e-12)
    np.testing.assert_allclose(out.uncertainty, 1.0 - probabilities.max(-1), atol=1e-12)


def test_representer_of_a_forest_is_unchanged(forest: RandomForestClassifier) -> None:
    assert not isinstance(representer(forest), SklearnEnsembleSampler)


def test_abstaining_lowers_the_error(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.7).fit(X[CALIB])
    result = sp.evaluate(Y[TEST], X[TEST])
    assert 0.55 <= result["selected:coverage"] <= 0.85
    assert result["selected:risk"] < result["risk@1"]


def test_risk_rule_on_a_forest(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", risk=0.1, delta=0.1).fit(X[CALIB], Y[CALIB])
    result = sp.evaluate(Y[TEST], X[TEST])
    assert result["selected:coverage"] > 0.0
    assert result["selected:risk"] <= 0.15


def test_original_labels_are_mapped_through_classes() -> None:
    names = np.array(["cat", "dog"])
    estimator = RandomForestClassifier(20, min_samples_leaf=5, random_state=0).fit(X[TRAIN], names[Y[TRAIN]])
    sp = selective_predictor(estimator, criterion="total", risk=0.1, delta=0.1).fit(X[CALIB], names[Y[CALIB]])
    result = sp.evaluate(names[Y[TEST]], X[TEST])
    assert result["risk@1"] == pytest.approx(1.0 - estimator.score(X[TEST], names[Y[TEST]]))
    with pytest.raises(ValueError, match="not trained on"):
        sp.evaluate(np.array(["bird"] * 150), X[TEST])


def test_plain_classifier_has_total_only() -> None:
    estimator = LogisticRegression().fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8).fit(X[CALIB])
    assert 0.65 <= sp.predict(X[TEST]).coverage <= 0.95
    with pytest.raises(KeyError, match="only 'total'"):
        selective_predictor(estimator, criterion="epistemic", coverage=0.8).fit(X[CALIB])


def test_gaussian_process_classifier() -> None:
    estimator = GaussianProcessClassifier().fit(X[:100], Y[:100])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8).fit(X[CALIB])
    assert sp.evaluate(Y[TEST], X[TEST])["selected:risk"] <= 0.2


def test_boosting_is_not_treated_as_a_member_ensemble() -> None:
    estimator = GradientBoostingClassifier(n_estimators=10, random_state=0).fit(X[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8)
    assert not isinstance(sp.representer_, SklearnEnsembleSampler)
    assert sp.fit(X[CALIB]).predict(X[TEST]).coverage > 0.6


def test_gaussian_process_regressor_uses_the_predictive_variance() -> None:
    estimator = GaussianProcessRegressor(alpha=1.0).fit(XR[RTRAIN], YR[RTRAIN])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8).fit(XR[RCALIB])
    out = sp.predict(XR[RTEST])
    mean, std = estimator.predict(XR[RTEST], return_std=True)
    assert isinstance(out.representation, GaussianDistribution)
    np.testing.assert_allclose(out.decision, mean)
    np.testing.assert_allclose(out.uncertainty, std**2)
    result = sp.evaluate(YR[RTEST], XR[RTEST])
    assert result["risk@1"] == pytest.approx(np.mean((mean - YR[RTEST]) ** 2))


def test_regression_rejects_the_risk_rule() -> None:
    estimator = GaussianProcessRegressor(alpha=1.0).fit(XR[RTRAIN], YR[RTRAIN])
    sp = selective_predictor(estimator, criterion="total", risk=0.1, delta=0.1)
    with pytest.raises(ValueError, match="0 or 1"):
        sp.fit(XR[RCALIB], YR[RCALIB])


def test_forest_regressor_epistemic_is_the_variance_over_trees(forest_regressor: RandomForestRegressor) -> None:
    sp = selective_predictor(forest_regressor, criterion="epistemic", coverage=0.8).fit(XR[RCALIB])
    out = sp.predict(XR[RTEST])
    trees = np.stack([tree.predict(XR[RTEST]) for tree in forest_regressor.estimators_])
    np.testing.assert_allclose(out.decision, forest_regressor.predict(XR[RTEST]))
    assert np.corrcoef(out.uncertainty, trees.var(0))[0, 1] > 0.999


def test_list_of_regressors_is_an_ensemble() -> None:
    rng = np.random.default_rng(0)
    members = []
    for _ in range(5):
        index = rng.integers(0, 200, 200)
        members.append(Ridge().fit(XR[index], YR[index]))
    sp = selective_predictor(members, criterion="epistemic", coverage=0.8).calibrate(None, XR[RCALIB])
    assert 0.6 <= sp.predict(XR[RTEST]).coverage <= 1.0


def test_fit_requires_a_fitted_estimator() -> None:
    sp = selective_predictor(RandomForestClassifier(5), criterion="total", coverage=0.8)
    with pytest.raises(NotFittedError):
        sp.fit(X[CALIB])


def test_sklearn_fitted_state_follows_calibration(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.8)
    with pytest.raises(NotFittedError):
        check_is_fitted(sp)
    check_is_fitted(sp.fit(X[CALIB]))
    check_is_fitted(selective_predictor(forest, criterion="total", threshold=0.2))


def test_get_params_set_params_and_clone(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.8).fit(X[CALIB])
    params = sp.get_params(deep=False)
    assert params["criterion"] == "total"
    assert params["coverage"] == 0.8
    assert params["base"] is forest
    assert "base__n_estimators" in sp.get_params()
    copy = clone(sp)
    assert isinstance(copy, SklearnSelectivePredictor)
    assert not copy.is_calibrated
    sp.set_params(coverage=0.5)
    assert not sp.is_calibrated
    assert sp.fit(X[CALIB]).predict(X[TEST]).coverage < 0.7
    with pytest.raises(TypeError):
        sp.set_params(coverage=None)
    assert "coverage" in repr(copy)


def test_representer_options_are_one_dictionary(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.8, sample_axis=0)
    assert sp.get_params(deep=False)["representer_kwargs"] == {"sample_axis": 0}
    assert sp.representer_.sample_axis == 0
    with pytest.raises(TypeError):
        selective_predictor(LogisticRegression(), criterion="total", coverage=0.8, num_samples=3)


def test_pickle_round_trip(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", coverage=0.8).fit(X[CALIB])
    restored = pickle.loads(pickle.dumps(sp))  # noqa: S301
    assert restored.threshold_ == sp.threshold_
    np.testing.assert_array_equal(restored.predict(X[TEST]).accepted, sp.predict(X[TEST]).accepted)


def test_ensemble_sampler_rejects_other_estimators() -> None:
    with pytest.raises(TypeError, match="ensemble"):
        SklearnEnsembleSampler(LogisticRegression())
    with pytest.raises(NotFittedError):
        SklearnEnsembleSampler(RandomForestClassifier(5)).represent(X[TEST])


@pytest.mark.parametrize("options", [{"max_features": 0.5}, {"bootstrap_features": True}])
def test_bagging_members_get_their_own_feature_columns(options: dict[str, object]) -> None:
    features, labels = make_classification(400, 6, n_informative=4, random_state=0)
    bagging = BaggingClassifier(LogisticRegression(), n_estimators=8, random_state=0, **options)
    bagging.fit(features[:300], labels[:300])
    out = selective_predictor(bagging, criterion="total", threshold=1.0).predict(features[300:])
    np.testing.assert_allclose(out.decision.probabilities, bagging.predict_proba(features[300:]), atol=1e-12)


def test_cloned_predictor_with_a_selector_is_not_calibrated(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", selector=selector(coverage=0.8)).fit(X[CALIB])
    assert sp.is_calibrated
    assert not clone(sp).is_calibrated
    assert not sp.set_params(keep_representation=False).is_calibrated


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


def test_builtin_loss_maps_labels_like_the_default_loss() -> None:
    labels = np.where(Y == 1, 1, -1)
    estimator = LogisticRegression().fit(X[TRAIN], labels[TRAIN])
    default = selective_predictor(estimator, criterion="total", coverage=0.8).fit(X[CALIB])
    explicit = selective_predictor(estimator, criterion="total", coverage=0.8, loss=zero_one_loss_per_instance).fit(
        X[CALIB]
    )
    expected = 1.0 - estimator.score(X[TEST], labels[TEST])
    assert default.evaluate(labels[TEST], X[TEST])["risk@1"] == pytest.approx(expected)
    assert explicit.evaluate(labels[TEST], X[TEST])["risk@1"] == pytest.approx(expected)


def test_failed_set_params_leaves_the_estimator_unchanged(forest: RandomForestClassifier) -> None:
    sp = selective_predictor(forest, criterion="total", risk=0.2, delta=0.1).fit(X[CALIB], Y[CALIB])
    threshold = sp.threshold_
    with pytest.raises(TypeError):
        sp.set_params(coverage=0.5)
    assert sp.get_params(deep=False)["coverage"] is None
    assert sp.threshold_ == threshold
    assert isinstance(clone(sp), SklearnSelectivePredictor)


def test_data_frames_and_series_are_accepted() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=["a", "b"])
    estimator = RandomForestClassifier(10, min_samples_leaf=5, random_state=0).fit(frame[TRAIN], Y[TRAIN])
    sp = selective_predictor(estimator, criterion="total", coverage=0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.fit(frame[CALIB])
        assert "selected:risk" in sp.evaluate(pd.Series(Y[TEST]), frame[TEST])
    regressor = GaussianProcessRegressor(alpha=1.0).fit(XR[RTRAIN], YR[RTRAIN])
    rp = selective_predictor(regressor, criterion="total", coverage=0.8).fit(XR[RCALIB])
    assert rp.evaluate(pd.Series(YR[RTEST]), XR[RTEST])["risk@1"] == pytest.approx(
        rp.evaluate(list(YR[RTEST]), XR[RTEST])["risk@1"]
    )


def test_regression_with_a_zero_one_loss_supports_the_risk_rule() -> None:
    estimator = GaussianProcessRegressor(alpha=1.0).fit(XR[RTRAIN], YR[RTRAIN])

    def too_far(decision: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (np.abs(decision - y) > 60.0).astype(float)

    sp = selective_predictor(estimator, criterion="total", risk=0.3, delta=0.2, loss=too_far)
    sp.fit(XR[RCALIB], YR[RCALIB])
    out = sp.predict(XR[RTEST])
    _, std = estimator.predict(XR[RTEST], return_std=True)
    np.testing.assert_allclose(out.uncertainty, std**2)


def test_squared_error_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="do not match"):
        squared_error_per_instance(np.zeros((2, 3)), np.zeros((3, 2)))
    np.testing.assert_allclose(squared_error_per_instance(np.ones((3, 1)), np.zeros(3)), np.ones(3))
