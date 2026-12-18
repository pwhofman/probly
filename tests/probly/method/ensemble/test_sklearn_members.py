"""Tests for scikit-learn forests and bagging ensembles as ensembles of their members."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from probly.method.conformal import conformal_absolute_error, conformal_lac
from probly.method.ensemble import EnsembleCategoricalDistributionPredictor, EnsemblePredictor, ensemble
from probly.predictor import CategoricalDistributionPredictor, RepresentationPredictor, predict, predict_raw
from probly.quantification import quantify
from probly.representation.distribution import CategoricalDistributionSample
from probly.representation.distribution.numpy_categorical import NumpyCategoricalDistribution
from probly.representation.sample.numpy import NumpySample
from probly.representer import DummyRepresenter, IterableSampler, representer

X, Y = make_classification(300, 6, n_informative=4, n_classes=3, random_state=0)
XR, YR = make_regression(300, 6, noise=10.0, random_state=0)
TRAIN, CALIB, TEST = slice(0, 150), slice(150, 250), slice(250, 300)

CLASSIFIERS = {
    "random_forest": lambda: RandomForestClassifier(12, min_samples_leaf=5, random_state=0),
    "extra_trees": lambda: ExtraTreesClassifier(12, min_samples_leaf=5, random_state=0),
    "bagging": lambda: BaggingClassifier(n_estimators=12, random_state=0),
}
REGRESSORS = {
    "random_forest": lambda: RandomForestRegressor(12, random_state=0),
    "extra_trees": lambda: ExtraTreesRegressor(12, random_state=0),
    "bagging": lambda: BaggingRegressor(n_estimators=12, random_state=0),
}


@pytest.mark.parametrize("name", list(CLASSIFIERS))
class TestClassifierEnsembles:
    def test_is_an_ensemble_and_not_a_single_distribution(self, name: str) -> None:
        model = CLASSIFIERS[name]().fit(X[TRAIN], Y[TRAIN])

        assert isinstance(model, EnsembleCategoricalDistributionPredictor)
        assert not isinstance(model, CategoricalDistributionPredictor)
        assert not isinstance(model, RepresentationPredictor)

    def test_predict_returns_one_distribution_per_member(self, name: str) -> None:
        model = CLASSIFIERS[name]().fit(X[TRAIN], Y[TRAIN])

        for predictions in (predict(model, X[TEST]), predict_raw(model, X[TEST])):
            assert isinstance(predictions, list)
            assert len(predictions) == len(model.estimators_)
            assert all(isinstance(p, NumpyCategoricalDistribution) for p in predictions)
            assert all(p.probabilities.shape == (50, 3) for p in predictions)

    def test_representer_gives_the_sample_of_the_members(self, name: str) -> None:
        model = CLASSIFIERS[name]().fit(X[TRAIN], Y[TRAIN])

        rep = representer(model)
        sample = rep.represent(X[TEST])

        assert type(rep) is IterableSampler
        assert isinstance(sample, CategoricalDistributionSample)
        assert sample.sample_size == len(model.estimators_)
        np.testing.assert_allclose(sample.sample_mean().probabilities, model.predict_proba(X[TEST]), atol=1e-12)

    def test_quantify_decomposes_into_aleatoric_and_epistemic(self, name: str) -> None:
        model = CLASSIFIERS[name]().fit(X[TRAIN], Y[TRAIN])

        decomposition = quantify(representer(model).represent(X[TEST]))

        assert np.asarray(decomposition.total).shape == (50,)
        assert np.asarray(decomposition.epistemic).max() > 0.0
        np.testing.assert_allclose(
            np.asarray(decomposition.aleatoric) + np.asarray(decomposition.epistemic),
            np.asarray(decomposition.total),
            atol=1e-10,
        )

    def test_conformal_prediction_uses_the_mean_of_the_members(self, name: str) -> None:
        model = CLASSIFIERS[name]().fit(X[TRAIN], Y[TRAIN])

        conformal = conformal_lac(model).calibrate(0.1, Y[CALIB], X[CALIB])
        sets = np.asarray(predict(conformal, X[TEST]).array)

        scores = 1.0 - model.predict_proba(X[CALIB])[np.arange(100), Y[CALIB]]
        quantile = np.sort(scores)[int(np.ceil(101 * 0.9)) - 1]
        assert float(conformal.conformal_quantile) == pytest.approx(quantile)
        np.testing.assert_array_equal(sets, 1.0 - model.predict_proba(X[TEST]) <= quantile + 1e-12)


@pytest.mark.parametrize("name", list(REGRESSORS))
class TestRegressorEnsembles:
    def test_predict_returns_one_point_prediction_per_member(self, name: str) -> None:
        model = REGRESSORS[name]().fit(XR[TRAIN], YR[TRAIN])

        predictions = predict(model, XR[TEST])

        assert isinstance(model, EnsemblePredictor)
        assert not isinstance(model, EnsembleCategoricalDistributionPredictor)
        assert isinstance(predictions, list)
        assert len(predictions) == len(model.estimators_)
        np.testing.assert_allclose(np.mean(predictions, axis=0), model.predict(XR[TEST]))

    def test_representer_gives_the_sample_of_the_members(self, name: str) -> None:
        model = REGRESSORS[name]().fit(XR[TRAIN], YR[TRAIN])

        rep = representer(model)
        sample = rep.represent(XR[TEST])

        assert type(rep) is IterableSampler
        assert isinstance(sample, NumpySample)
        assert not isinstance(sample, CategoricalDistributionSample)
        assert sample.sample_size == len(model.estimators_)
        np.testing.assert_allclose(sample.sample_mean(), model.predict(XR[TEST]))
        assert np.asarray(sample.sample_var()).min() > 0.0

    def test_conformal_prediction_uses_the_mean_of_the_members(self, name: str) -> None:
        model = REGRESSORS[name]().fit(XR[TRAIN], YR[TRAIN])

        conformal = conformal_absolute_error(model).calibrate(0.1, YR[CALIB], XR[CALIB])
        intervals = np.asarray(predict(conformal, XR[TEST]).array)

        quantile = np.sort(np.abs(YR[CALIB] - model.predict(XR[CALIB])))[int(np.ceil(101 * 0.9)) - 1]
        assert float(conformal.conformal_quantile) == pytest.approx(quantile)
        np.testing.assert_allclose(intervals[..., 0], model.predict(XR[TEST]) - quantile)
        np.testing.assert_allclose(intervals[..., 1], model.predict(XR[TEST]) + quantile)


def test_classes_are_in_the_order_of_the_ensemble() -> None:
    names = np.array(["dog", "ant", "cat"])
    model = RandomForestClassifier(12, min_samples_leaf=5, random_state=0).fit(X[TRAIN], names[Y[TRAIN]])

    sample = representer(model).represent(X[TEST])

    assert list(model.classes_) == ["ant", "cat", "dog"]
    np.testing.assert_allclose(sample.sample_mean().probabilities, model.predict_proba(X[TEST]), atol=1e-12)


@pytest.mark.parametrize(
    "options",
    [{"max_features": 0.5}, {"max_features": 0.5, "bootstrap_features": True}],
    ids=["subset", "repeated"],
)
def test_bagging_members_get_their_own_feature_columns(options: dict[str, object]) -> None:
    classifier = BaggingClassifier(LogisticRegression(), n_estimators=8, random_state=0, **options)
    classifier.fit(X[TRAIN], Y[TRAIN])
    regressor = BaggingRegressor(LinearRegression(), n_estimators=8, random_state=0, **options)
    regressor.fit(XR[TRAIN], YR[TRAIN])

    probabilities = representer(classifier).represent(X[TEST]).sample_mean().probabilities
    points = representer(regressor).represent(XR[TEST]).sample_mean()

    assert any(len(set(columns)) < len(columns) for columns in classifier.estimators_features_) == (
        "bootstrap_features" in options
    )
    np.testing.assert_allclose(probabilities, classifier.predict_proba(X[TEST]), atol=1e-12)
    np.testing.assert_allclose(points, regressor.predict(XR[TEST]))


def test_data_frame_is_converted_once() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    model = RandomForestClassifier(5, min_samples_leaf=5, random_state=0).fit(frame.iloc[TRAIN], Y[TRAIN])
    bagging = BaggingClassifier(n_estimators=5, max_features=0.5, random_state=0).fit(frame.iloc[TRAIN], Y[TRAIN])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sample = representer(model).represent(frame.iloc[TEST])
        bagged = representer(bagging).represent(frame.iloc[TEST])

    np.testing.assert_allclose(sample.sample_mean().probabilities, model.predict_proba(frame.iloc[TEST]), atol=1e-12)
    np.testing.assert_allclose(bagged.sample_mean().probabilities, bagging.predict_proba(frame.iloc[TEST]), atol=1e-12)


def test_multi_output_classifier_is_rejected() -> None:
    model = RandomForestClassifier(5, random_state=0).fit(X[TRAIN], np.stack([Y[TRAIN], Y[TRAIN]], axis=1))

    with pytest.raises(NotImplementedError, match="Multi-output"):
        representer(model).represent(X[TEST])


def test_members_that_have_not_seen_all_classes_get_zero_probability_there() -> None:
    labels = np.zeros(40, dtype=int)
    labels[:2] = 1
    model = BaggingClassifier(KNeighborsClassifier(1), n_estimators=20, max_samples=3, random_state=0)
    model.fit(X[:40], labels)
    assert any(len(member.classes_) < 2 for member in model.estimators_)

    sample = representer(model).represent(X[TEST])
    np.testing.assert_allclose(sample.sample_mean().probabilities, model.predict_proba(X[TEST]))


def test_members_without_probabilities_vote() -> None:
    labels = np.asarray(["a", "b", "c"])[np.arange(60) % 3]
    model = BaggingClassifier(SVC(), n_estimators=5, random_state=0).fit(X[:60], labels)
    sample = representer(model).represent(X[TEST])
    np.testing.assert_allclose(sample.sample_mean().probabilities, model.predict_proba(X[TEST]))


def test_bagging_with_feature_subsets_takes_sparse_inputs() -> None:
    sparse = pytest.importorskip("scipy.sparse")
    labels = np.arange(60) % 3
    model = BaggingClassifier(LogisticRegression(), max_features=0.5, random_state=0).fit(X[:60], labels)
    sample = representer(model).represent(sparse.csr_matrix(X[TEST]))
    np.testing.assert_allclose(sample.sample_mean().probabilities, model.predict_proba(X[TEST]))


@pytest.mark.parametrize("model", [RandomForestClassifier(5), RandomForestRegressor(5), BaggingClassifier()])
def test_unfitted_ensemble_raises_not_fitted_error(model: object) -> None:
    with pytest.raises(NotFittedError):
        representer(model).represent(X[TEST])


def test_boosting_stays_a_single_distribution() -> None:
    model = GradientBoostingClassifier(n_estimators=5, random_state=0).fit(X[TRAIN], Y[TRAIN])

    assert not isinstance(model, EnsemblePredictor)
    assert isinstance(representer(model), DummyRepresenter)
    np.testing.assert_allclose(predict(model, X[TEST]).probabilities, model.predict_proba(X[TEST]))


@pytest.mark.parametrize("first_import", ["probly", "sklearn.ensemble"])
@pytest.mark.parametrize("first_call", ["representer", "predict"])
def test_registration_does_not_depend_on_import_or_call_order(first_import: str, first_call: str) -> None:
    script = textwrap.dedent(
        """\
        import importlib
        import sys

        importlib.import_module(sys.argv[1])
        import numpy as np
        from probly.predictor import predict
        from probly.representer import IterableSampler, representer
        from sklearn.ensemble import BaggingRegressor, RandomForestClassifier

        x = np.random.default_rng(0).normal(size=(40, 3))
        forest = RandomForestClassifier(4, random_state=0).fit(x, x[:, 0] > 0)
        bagging = BaggingRegressor(n_estimators=4, random_state=0).fit(x, x[:, 0])
        for model in (forest, bagging):
            if sys.argv[2] == "predict":
                assert len(predict(model, x)) == 4
            assert type(representer(model)) is IterableSampler, type(representer(model))
            assert representer(model).represent(x).sample_size == 4
            assert len(predict(model, x)) == 4
        """
    )
    result = subprocess.run(  # noqa: S603 - fixed script and argument choices
        [sys.executable, "-c", script, first_import, first_call],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_an_ensemble_of_forests_counts_each_forest_as_one_member() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4))
    y = (x[:, 0] > 0).astype(int)
    members = ensemble(RandomForestClassifier(n_estimators=4, min_samples_leaf=3), num_members=3)
    for member in members:
        member.fit(x, y)
    predictions = predict(members, x[:5])
    assert len(predictions) == 3
    for member, prediction in zip(members, predictions, strict=True):
        np.testing.assert_allclose(prediction.probabilities, member.predict_proba(x[:5]))
    sample = representer(members).represent(x[:5])
    np.testing.assert_allclose(
        sample.sample_mean().probabilities, np.mean([member.predict_proba(x[:5]) for member in members], axis=0)
    )
