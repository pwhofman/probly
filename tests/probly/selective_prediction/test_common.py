"""Backend-agnostic tests for the selective predictor."""

from __future__ import annotations

import math
import pickle
from typing import Any
import warnings

import numpy as np
import pytest

from probly.evaluation.selective_prediction import evaluate_selective_prediction
from probly.metrics import log_loss_per_instance, zero_one_loss_per_instance
from probly.predictor import predict
from probly.quantification import EpistemicUncertainty, mutual_information
from probly.selective_prediction import (
    CoverageSelector,
    SelectivePrediction,
    SelectivePredictor,
    ThresholdSelector,
    selective_predictor,
    selector,
)

from ._helpers import MembersRepresenter, SingleRepresenter, member_probabilities, sample_labels

PROBS = member_probabilities()
LABELS = sample_labels(PROBS)
CALIB, TEST = slice(0, 100), slice(100, 200)


def test_requires_criterion_and_exactly_one_rule() -> None:
    with pytest.raises(TypeError, match="criterion"):
        selective_predictor(MembersRepresenter(), coverage=0.8)
    with pytest.raises(TypeError):
        selective_predictor(MembersRepresenter(), criterion="total")
    with pytest.raises(TypeError):
        selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8, threshold=0.1)
    with pytest.raises(TypeError, match="not both"):
        selective_predictor(MembersRepresenter(), criterion="total", selector=selector(coverage=0.8), coverage=0.8)
    with pytest.raises(TypeError, match="Selector"):
        selective_predictor(MembersRepresenter(), criterion="total", selector=0.8)


def test_rejects_invalid_criterion_decider_and_loss() -> None:
    with pytest.raises(ValueError, match="'total', 'aleatoric' or 'epistemic'"):
        selective_predictor(MembersRepresenter(), criterion="entropy", coverage=0.8)
    with pytest.raises(TypeError, match="notion"):
        selective_predictor(MembersRepresenter(), criterion=int, coverage=0.8)
    with pytest.raises(TypeError, match="criterion"):
        selective_predictor(MembersRepresenter(), criterion=3, coverage=0.8)
    with pytest.raises(TypeError, match="decider"):
        selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8, decider=1)
    with pytest.raises(TypeError, match="loss"):
        selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8, loss=1)


def test_ready_representer_takes_no_representer_options() -> None:
    with pytest.raises(TypeError, match="num_samples"):
        selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8, num_samples=3)


def test_misspelled_rule_is_reported_as_representer_keyword() -> None:
    with pytest.raises(TypeError) as info:
        selective_predictor(MembersRepresenter(), criterion="total", covrage=0.8)
    assert any("covrage" in note for note in info.value.__notes__)


def test_unsupported_model_points_to_cast() -> None:
    with pytest.raises(NotImplementedError) as info:
        selective_predictor(object(), criterion="total", coverage=0.8)
    assert any("cast" in note for note in info.value.__notes__)


def test_predict_requires_calibration() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8)
    assert not sp.is_calibrated
    assert sp.threshold_ is None
    with pytest.raises(ValueError, match="calibrate"):
        sp.predict(PROBS[TEST])


def test_calibrate_requires_inputs_and_labels_for_risk() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8)
    with pytest.raises(TypeError, match="input"):
        sp.calibrate(LABELS[CALIB])
    risk = selective_predictor(MembersRepresenter(), criterion="total", risk=0.2, delta=0.1)
    with pytest.raises(TypeError, match="labels"):
        risk.calibrate(None, PROBS[CALIB])


def test_total_under_zero_one_loss_is_error_probability() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    out = sp.predict(PROBS[TEST])
    assert isinstance(sp, SelectivePredictor)
    assert isinstance(out, SelectivePrediction)
    expected = 1.0 - PROBS[TEST].mean(1).max(-1)
    np.testing.assert_allclose(out.uncertainty, expected)
    np.testing.assert_array_equal(out.accepted, expected <= 0.3)
    np.testing.assert_allclose(out.decision.probabilities, PROBS[TEST].mean(1))
    assert out.coverage == pytest.approx((expected <= 0.3).mean())
    assert out.representation is not None


def test_criterion_names_follow_the_loss() -> None:
    zero_one = selective_predictor(MembersRepresenter(), criterion="total", threshold=1.0).predict(PROBS[TEST])
    log = selective_predictor(
        MembersRepresenter(), criterion="total", threshold=10.0, loss=log_loss_per_instance
    ).predict(PROBS[TEST])
    mean = PROBS[TEST].mean(1)
    np.testing.assert_allclose(log.uncertainty, -(mean * np.log(mean)).sum(-1))
    assert not np.allclose(zero_one.uncertainty, log.uncertainty)


def test_criterion_as_class_measure_and_function() -> None:
    x = PROBS[TEST]
    by_name = selective_predictor(MembersRepresenter(), criterion="epistemic", threshold=1.0).predict(x)
    by_class = selective_predictor(MembersRepresenter(), criterion=EpistemicUncertainty, threshold=1.0).predict(x)
    np.testing.assert_allclose(by_name.uncertainty, by_class.uncertainty)
    by_measure = selective_predictor(MembersRepresenter(), criterion=mutual_information, threshold=1.0).predict(x)
    assert by_measure.uncertainty.shape == (100,)
    by_function = selective_predictor(
        MembersRepresenter(), criterion=lambda rep: 1.0 - rep.sample_mean().probabilities.max(-1), threshold=0.3
    ).predict(x)
    np.testing.assert_allclose(by_function.uncertainty, 1.0 - x.mean(1).max(-1))


def test_missing_notion_lists_available_ones() -> None:
    sp = selective_predictor(SingleRepresenter(), criterion="epistemic", threshold=0.1)
    with pytest.raises(KeyError, match="only 'total'"):
        sp.predict(PROBS[TEST, 0])


def test_criterion_must_be_one_value_per_instance() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion=lambda rep: rep.sample_mean().probabilities, threshold=1)
    with pytest.raises(ValueError, match="one value per instance"):
        sp.predict(PROBS[TEST])
    scalar = selective_predictor(MembersRepresenter(), criterion=lambda _: 1.0, threshold=1)
    with pytest.raises(TypeError, match="one value per instance"):
        scalar.predict(PROBS[TEST])


def test_coverage_rule_end_to_end() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", coverage=0.7)
    assert sp.calibrate(None, PROBS[CALIB]) is sp
    assert sp.is_calibrated
    assert rep.calls == 1
    scores = 1.0 - PROBS[CALIB].mean(1).max(-1)
    assert sp.threshold_ == pytest.approx(np.sort(scores)[math.ceil(101 * 0.7) - 1])
    out = sp.predict(PROBS[TEST])
    assert 0.55 <= out.coverage <= 0.85
    np.testing.assert_array_equal(predict(sp, PROBS[TEST]).accepted, out.accepted)


def test_risk_rule_end_to_end() -> None:
    probs = member_probabilities(n=3000, seed=3)
    labels = sample_labels(probs, seed=4)
    sp = selective_predictor(MembersRepresenter(), criterion="total", risk=0.1, delta=0.1)
    sp.calibrate(labels[:1500], probs[:1500])
    result = sp.evaluate(labels[1500:], probs[1500:])
    assert 0.0 < result["selected:coverage"] < 1.0
    assert result["selected:risk"] <= 0.1 + 0.03
    assert result["selected:risk"] < result["risk@1"]


def test_threshold_rule_calibrate_is_a_no_op() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", threshold=0.25)
    assert sp.is_calibrated
    assert sp.calibrate(None) is sp
    assert rep.calls == 0
    assert sp.threshold_ == 0.25


def test_selector_instance_is_copied() -> None:
    rule = CoverageSelector(0.5)
    first = selective_predictor(MembersRepresenter(), criterion="total", selector=rule)
    second = selective_predictor(MembersRepresenter(), criterion="total", selector=rule)
    first.calibrate(None, PROBS[CALIB])
    assert first.is_calibrated
    assert isinstance(first.selector_, CoverageSelector)
    assert not rule.is_calibrated
    assert not second.is_calibrated


def test_evaluate_matches_the_metrics_and_predict() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", coverage=0.7).calibrate(None, PROBS[CALIB])
    rep.calls = 0
    result = sp.evaluate(LABELS[TEST], PROBS[TEST], metrics=["aurc", "risk@0.8"])
    assert rep.calls == 1
    out = sp.predict(PROBS[TEST])
    losses = (PROBS[TEST].mean(1).argmax(-1) != LABELS[TEST]).astype(float)
    reference = evaluate_selective_prediction(out.uncertainty, losses, ["aurc", "risk@0.8"])
    for name, value in reference.items():
        assert result[name] == pytest.approx(value)
    assert result["selected:coverage"] == pytest.approx(out.coverage)
    assert result["selected:risk"] == pytest.approx(losses[out.accepted].mean())


def test_evaluate_without_calibration_has_no_selected_metrics() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", coverage=0.7)
    result = sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert "aurc" in result
    assert not any(name.startswith("selected:") for name in result)


def test_evaluate_reports_nan_risk_if_nothing_is_accepted() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=-1.0)
    result = sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert result["selected:coverage"] == 0.0
    assert math.isnan(result["selected:risk"])


def test_custom_decider_and_loss_are_used() -> None:
    seen = {}

    def decider(representation: Any) -> np.ndarray:  # noqa: ANN401
        seen["decider"] = True
        return representation.sample_mean().probabilities.argmax(-1)

    def loss(decision: np.ndarray, y: np.ndarray) -> np.ndarray:
        seen["loss"] = True
        return (decision != y).astype(float)

    sp = selective_predictor(
        MembersRepresenter(), criterion=mutual_information, coverage=0.7, decider=decider, loss=loss
    ).calibrate(None, PROBS[CALIB])
    out = sp.predict(PROBS[TEST])
    np.testing.assert_array_equal(out.decision, PROBS[TEST].mean(1).argmax(-1))
    sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert seen == {"decider": True, "loss": True}


def test_keep_representation_false_drops_it() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3, keep_representation=False)
    assert sp.predict(PROBS[TEST]).representation is None


def test_fixed_threshold_on_fallback_scale_warns_once() -> None:
    def odd_loss(decision: object, y: object) -> np.ndarray:
        return zero_one_loss_per_instance(decision, y)

    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.5, loss=odd_loss)
    with pytest.warns(UserWarning, match="default decomposition"):
        sp.predict(PROBS[TEST])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.predict(PROBS[TEST])


def test_empty_batch_has_nan_coverage() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    out = sp.predict(PROBS[:0])
    assert out.accepted.shape == (0,)
    assert math.isnan(out.coverage)


def test_pickle_round_trip_keeps_the_threshold() -> None:
    sp = selective_predictor(SingleRepresenter(), criterion="total", coverage=0.7).calibrate(None, PROBS[CALIB, 0])
    restored = pickle.loads(pickle.dumps(sp))  # noqa: S301
    assert restored.threshold_ == sp.threshold_
    np.testing.assert_array_equal(restored.predict(PROBS[TEST, 0]).accepted, sp.predict(PROBS[TEST, 0]).accepted)


def test_repr_names_criterion_and_rule() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    assert isinstance(sp.selector_, ThresholdSelector)
    assert "criterion='total'" in repr(sp)
    assert "threshold=0.3" in repr(sp)


def test_nan_probabilities_are_rejected() -> None:
    probs = PROBS[TEST, 0].copy()
    probs[0] = np.nan
    out = selective_predictor(SingleRepresenter(), criterion="total", threshold=0.9).predict(probs)
    assert np.isnan(out.uncertainty[0])
    assert not out.accepted[0]
    assert out.accepted[1:].any()


def test_picklable_representer_is_kept() -> None:
    rep = SingleRepresenter()
    rep.marker = "kept"
    sp = selective_predictor(rep, criterion="total", threshold=0.3)
    assert pickle.loads(pickle.dumps(sp)).representer_.marker == "kept"  # noqa: S301


def test_sgr_selector_in_a_selective_predictor() -> None:
    probs = member_probabilities(n=3000, seed=3)
    labels = sample_labels(probs, seed=4)
    sp = selective_predictor(
        MembersRepresenter(), criterion="total", selector=selector(risk=0.1, delta=0.1, method="sgr")
    ).calibrate(labels[:1500], probs[:1500])
    result = sp.evaluate(labels[1500:], probs[1500:])
    assert 0.0 < result["selected:coverage"] < 1.0
    assert result["selected:risk"] <= 0.13
