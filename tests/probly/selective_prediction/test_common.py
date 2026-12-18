"""Backend-agnostic tests for the selective predictor."""

from __future__ import annotations

import math
from typing import Any
import warnings

import numpy as np
import pytest

from probly.evaluation.selective_prediction import evaluate_selective_prediction
from probly.metrics import log_loss_per_instance, zero_one_loss_per_instance
from probly.predictor import predict
from probly.quantification import EpistemicUncertainty, mutual_information
import probly.selective_prediction as package
from probly.selective_prediction import (
    CoverageSelector,
    RiskSelector,
    SelectivePrediction,
    SelectivePredictor,
    ThresholdSelector,
    selective_predictor,
    selector,
)
from probly.selective_prediction._common import GenericSelectivePredictor

from ._helpers import KeywordRepresenter, MembersRepresenter, SingleRepresenter, member_probabilities, sample_labels

PROBS = member_probabilities()
LABELS = sample_labels(PROBS)
CALIB, TEST = slice(0, 100), slice(100, 200)


# -- construction


def test_public_names() -> None:
    assert set(package.__all__) == {
        "CoverageSelector",
        "RiskSelector",
        "SelectivePrediction",
        "SelectivePredictor",
        "Selector",
        "ThresholdSelector",
        "selective_predictor",
        "selector",
        "selectors",
    }


def test_requires_criterion_and_exactly_one_rule() -> None:
    with pytest.raises(TypeError, match="criterion"):
        selective_predictor(MembersRepresenter(), coverage=0.8)
    with pytest.raises(TypeError):
        selective_predictor(MembersRepresenter(), criterion="total")
    with pytest.raises(TypeError):
        selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8, threshold=0.1)
    with pytest.raises(TypeError, match="together"):
        selective_predictor(MembersRepresenter(), criterion="total", risk=0.1)
    with pytest.raises(TypeError, match="method"):
        selective_predictor(MembersRepresenter(), criterion="total", coverage=0.8, method="sgr")
    with pytest.raises(TypeError, match="not both"):
        selective_predictor(MembersRepresenter(), criterion="total", selector=selector(coverage=0.8), coverage=0.8)
    with pytest.raises(TypeError, match="Selector"):
        selective_predictor(MembersRepresenter(), criterion="total", selector=0.8)


def test_criterion_is_a_name_or_a_function() -> None:
    with pytest.raises(ValueError, match="'total', 'aleatoric' or 'epistemic'"):
        selective_predictor(MembersRepresenter(), criterion="entropy", coverage=0.8)
    with pytest.raises(ValueError, match="'total', 'aleatoric' or 'epistemic'"):
        selective_predictor(MembersRepresenter(), criterion="TU", coverage=0.8)
    with pytest.raises(TypeError, match="criterion"):
        selective_predictor(MembersRepresenter(), criterion=EpistemicUncertainty, coverage=0.8)
    with pytest.raises(TypeError, match="criterion"):
        selective_predictor(MembersRepresenter(), criterion=3, coverage=0.8)


def test_rejects_invalid_decider_and_loss() -> None:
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


def test_unsupported_model_points_to_cast_for_classifiers_and_regressors() -> None:
    with pytest.raises(NotImplementedError) as info:
        selective_predictor(object(), criterion="total", coverage=0.8)
    note = " ".join(info.value.__notes__)
    assert "cast" in note
    assert "logit_classifier" in note
    assert "regressor" in note


def test_selector_instance_is_copied() -> None:
    rule = CoverageSelector(0.5)
    first = selective_predictor(MembersRepresenter(), criterion="total", selector=rule)
    second = selective_predictor(MembersRepresenter(), criterion="total", selector=rule)
    first.calibrate(None, PROBS[CALIB])
    assert first.is_calibrated
    assert isinstance(first.selector_, CoverageSelector)
    assert not rule.is_calibrated
    assert not second.is_calibrated


def test_repr_names_criterion_and_rule() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    assert isinstance(sp.selector_, ThresholdSelector)
    assert "criterion='total'" in repr(sp)
    assert "threshold=0.3" in repr(sp)
    assert "mutual_information" in repr(
        selective_predictor(SingleRepresenter(), criterion=mutual_information, threshold=1)
    )


# -- the wrapper pattern


def test_generic_flavor_follows_the_protocol() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", threshold=0.3)
    assert type(sp) is GenericSelectivePredictor
    assert isinstance(sp, SelectivePredictor)
    assert not isinstance(rep, SelectivePredictor)
    assert sp.predictor is rep
    assert sp.representer_ is rep


def test_probly_predict_calls_the_selective_predictor() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    out = predict(sp, PROBS[TEST])
    assert isinstance(out, SelectivePrediction)
    np.testing.assert_array_equal(out.accepted, sp.predict(PROBS[TEST]).accepted)
    np.testing.assert_array_equal(predict(sp, PROBS[TEST], batch_size=30).accepted, out.accepted)


# -- output


def test_total_under_zero_one_loss_is_error_probability() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    out = sp.predict(PROBS[TEST])
    expected = 1.0 - PROBS[TEST].mean(1).max(-1)
    np.testing.assert_allclose(out.uncertainty, expected)
    np.testing.assert_array_equal(out.accepted, expected <= 0.3)
    np.testing.assert_allclose(out.decision.probabilities, PROBS[TEST].mean(1))
    assert out.coverage == pytest.approx((expected <= 0.3).mean())
    assert not hasattr(out, "representation")


def test_prediction_holds_the_class_index() -> None:
    out = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3).predict(PROBS[TEST])
    labels = PROBS[TEST].mean(1).argmax(-1)
    assert isinstance(out.prediction, np.ndarray)
    np.testing.assert_array_equal(out.prediction, labels)
    np.testing.assert_array_equal(out.prediction[out.accepted], labels[out.accepted])


def test_empty_batch_has_nan_coverage() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    out = sp.predict(PROBS[:0])
    assert out.accepted.shape == (0,)
    assert out.prediction.shape == (0,)
    assert math.isnan(out.coverage)


def test_nan_probabilities_are_rejected() -> None:
    probs = PROBS[TEST, 0].copy()
    probs[0] = np.nan
    out = selective_predictor(SingleRepresenter(), criterion="total", threshold=0.9).predict(probs)
    assert np.isnan(out.uncertainty[0])
    assert not out.accepted[0]
    assert out.accepted[1:].any()


# -- criterion


def test_criterion_names_follow_the_loss() -> None:
    zero_one = selective_predictor(MembersRepresenter(), criterion="total", threshold=1.0).predict(PROBS[TEST])
    log = selective_predictor(
        MembersRepresenter(), criterion="total", threshold=10.0, loss=log_loss_per_instance
    ).predict(PROBS[TEST])
    mean = PROBS[TEST].mean(1)
    np.testing.assert_allclose(log.uncertainty, -(mean * np.log(mean)).sum(-1))
    assert not np.allclose(zero_one.uncertainty, log.uncertainty)


def test_criterion_as_measure_and_function() -> None:
    x = PROBS[TEST]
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


def test_name_criterion_has_no_fallback_for_an_unmatched_loss() -> None:
    def odd_loss(decision: object, y: object) -> np.ndarray:
        return zero_one_loss_per_instance(decision, y)

    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.5, loss=odd_loss)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotImplementedError, match=r"no named uncertainty .* odd_loss.*criterion as a function"):
            sp.predict(PROBS[TEST])
    by_function = selective_predictor(
        MembersRepresenter(), criterion=mutual_information, threshold=0.5, loss=odd_loss
    ).predict(PROBS[TEST])
    assert by_function.uncertainty.shape == (100,)


def test_criterion_must_be_one_value_per_instance() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion=lambda rep: rep.sample_mean().probabilities, threshold=1)
    with pytest.raises(ValueError, match="one value per instance"):
        sp.predict(PROBS[TEST])
    scalar = selective_predictor(MembersRepresenter(), criterion=lambda _: 1.0, threshold=1)
    with pytest.raises(TypeError, match="one value per instance"):
        scalar.predict(PROBS[TEST])


# -- rules and calibration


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


def test_coverage_rule_end_to_end() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", coverage=0.7)
    assert sp.calibrate(None, PROBS[CALIB]) is sp
    assert sp.is_calibrated
    assert rep.calls == 1
    scores = 1.0 - PROBS[CALIB].mean(1).max(-1)
    assert sp.threshold_ == pytest.approx(np.sort(scores)[math.ceil(101 * 0.7) - 1])
    assert 0.55 <= sp.predict(PROBS[TEST]).coverage <= 0.85


@pytest.mark.parametrize("method", [None, "learn_then_test", "sgr"])
def test_risk_rule_end_to_end(method: str | None) -> None:
    probs = member_probabilities(n=3000, seed=3)
    labels = sample_labels(probs, seed=4)
    sp = selective_predictor(MembersRepresenter(), criterion="total", risk=0.1, delta=0.1, method=method)
    assert isinstance(sp.selector_, RiskSelector)
    assert sp.selector_.method == (method or "learn_then_test")
    sp.calibrate(labels[:1500], probs[:1500])
    result = sp.evaluate(labels[1500:], probs[1500:])
    assert 0.0 < result["coverage"] < 1.0
    assert result["selective_risk"] <= 0.1 + 0.03
    assert result["selective_risk"] < result["risk"]


def test_sgr_selector_instance_in_a_selective_predictor() -> None:
    probs = member_probabilities(n=3000, seed=3)
    labels = sample_labels(probs, seed=4)
    inline = selective_predictor(MembersRepresenter(), criterion="total", risk=0.1, delta=0.1, method="sgr")
    ready = selective_predictor(
        MembersRepresenter(), criterion="total", selector=selector(risk=0.1, delta=0.1, method="sgr")
    )
    inline.calibrate(labels[:1500], probs[:1500])
    ready.calibrate(labels[:1500], probs[:1500])
    assert inline.threshold_ == ready.threshold_


def test_threshold_rule_calibrate_is_a_no_op() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", threshold=0.25)
    assert sp.is_calibrated
    assert sp.calibrate(None) is sp
    assert sp.calibrate(LABELS[CALIB], PROBS[CALIB]) is sp
    assert rep.calls == 0
    assert sp.threshold_ == 0.25


def test_constant_criterion_warns_at_calibration() -> None:
    constant = np.tile(PROBS[:1], (50, 1, 1))
    sp = selective_predictor(MembersRepresenter(), criterion="aleatoric", coverage=0.8)
    with pytest.warns(UserWarning, match="'aleatoric' is .* for all 50 calibration instances.*all predictions or none"):
        sp.calibrate(None, constant)
    assert sp.is_calibrated
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selective_predictor(MembersRepresenter(), criterion="aleatoric", coverage=0.8).calibrate(None, PROBS[CALIB])


# -- batching


def test_batched_prediction_equals_the_unbatched_one() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="epistemic", threshold=0.05)
    whole = sp.predict(PROBS)
    rep.calls = 0
    batched = sp.predict(PROBS, batch_size=37)
    assert rep.calls == math.ceil(200 / 37)
    assert type(batched.decision) is type(whole.decision)
    np.testing.assert_array_equal(batched.prediction, whole.prediction)
    np.testing.assert_array_equal(batched.decision.probabilities, whole.decision.probabilities)
    np.testing.assert_array_equal(batched.uncertainty, whole.uncertainty)
    np.testing.assert_array_equal(batched.accepted, whole.accepted)
    larger = sp.predict(PROBS, batch_size=1000)
    np.testing.assert_array_equal(larger.uncertainty, whole.uncertainty)


def test_batched_calibration_and_evaluation_equal_the_unbatched_ones() -> None:
    whole = selective_predictor(MembersRepresenter(), criterion="total", risk=0.3, delta=0.2)
    batched = selective_predictor(MembersRepresenter(), criterion="total", risk=0.3, delta=0.2)
    whole.calibrate(LABELS[CALIB], PROBS[CALIB])
    batched.calibrate(LABELS[CALIB], PROBS[CALIB], batch_size=7)
    assert batched.threshold_ == whole.threshold_
    assert batched.evaluate(LABELS[TEST], PROBS[TEST], batch_size=7) == pytest.approx(
        whole.evaluate(LABELS[TEST], PROBS[TEST])
    )


def test_batching_cuts_keyword_arrays_and_passes_other_keywords_whole() -> None:
    rep = KeywordRepresenter()
    probs, weights = PROBS[:, 0], np.linspace(0.5, 2.0, 200)
    sp = selective_predictor(rep, criterion="total", threshold=0.3)
    whole = sp.predict(probs, weights=weights, mode="m")
    rep.seen.clear()
    batched = sp.predict(probs, weights=weights, mode="m", batch_size=64)
    assert rep.seen == [(64, 64, "m"), (64, 64, "m"), (64, 64, "m"), (8, 8, "m")]
    np.testing.assert_array_equal(batched.uncertainty, whole.uncertainty)
    by_keyword = sp.predict(x=probs, weights=weights, mode="m", batch_size=64)
    np.testing.assert_array_equal(by_keyword.uncertainty, whole.uncertainty)


def test_batch_size_must_be_a_positive_integer_and_the_input_an_array() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    for batch_size in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="batch_size"):
            sp.predict(PROBS, batch_size=batch_size)
    with pytest.raises(TypeError, match="batch_size"):
        sp.predict(PROBS.tolist(), batch_size=10)


# -- evaluation


def test_evaluate_matches_the_metrics_and_predict() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", coverage=0.7).calibrate(None, PROBS[CALIB])
    rep.calls = 0
    result = sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert rep.calls == 1
    assert list(result) == ["aurc", "augrc", "risk", "coverage", "selective_risk"]
    out = sp.predict(PROBS[TEST])
    losses = (out.prediction != LABELS[TEST]).astype(float)
    reference = evaluate_selective_prediction(out.uncertainty, losses, ["aurc", "augrc"])
    assert result["aurc"] == pytest.approx(reference["aurc"])
    assert result["augrc"] == pytest.approx(reference["augrc"])
    assert result["risk"] == pytest.approx(losses.mean())
    assert result["coverage"] == pytest.approx(out.coverage)
    assert result["selective_risk"] == pytest.approx(losses[out.accepted].mean())


def test_evaluate_passes_a_metric_list_through() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    result = sp.evaluate(LABELS[TEST], PROBS[TEST], metrics=["risk@0.8", "coverage@0.1"])
    losses = (PROBS[TEST].mean(1).argmax(-1) != LABELS[TEST]).astype(float)
    reference = evaluate_selective_prediction(1.0 - PROBS[TEST].mean(1).max(-1), losses, ["risk@0.8", "coverage@0.1"])
    assert "aurc" not in result
    for name, value in reference.items():
        assert result[name] == pytest.approx(value)
    assert set(result) == {*reference, "risk", "coverage", "selective_risk"}
    assert not any(name.startswith("selected:") for name in result)
    assert list(sp.evaluate(LABELS[TEST], PROBS[TEST], metrics="aurc")) == [
        "aurc",
        "risk",
        "coverage",
        "selective_risk",
    ]


def test_evaluate_of_a_prediction_does_not_run_the_model() -> None:
    rep = MembersRepresenter()
    sp = selective_predictor(rep, criterion="total", coverage=0.7).calibrate(None, PROBS[CALIB])
    out = sp.predict(PROBS[TEST])
    rep.calls = 0
    result = sp.evaluate(LABELS[TEST], prediction=out)
    assert rep.calls == 0
    losses = (out.prediction != LABELS[TEST]).astype(float)
    assert result["risk"] == pytest.approx(losses.mean())
    assert result["coverage"] == pytest.approx(out.coverage)
    assert result["selective_risk"] == pytest.approx(losses[out.accepted].mean())
    assert result == pytest.approx(sp.evaluate(LABELS[TEST], PROBS[TEST]))


def test_evaluate_takes_inputs_or_a_prediction_not_both_or_neither() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=0.3)
    out = sp.predict(PROBS[TEST])
    with pytest.raises(TypeError, match="both"):
        sp.evaluate(LABELS[TEST], PROBS[TEST], prediction=out)
    with pytest.raises(TypeError, match="neither"):
        sp.evaluate(LABELS[TEST])
    with pytest.raises(TypeError, match="SelectivePrediction"):
        sp.evaluate(LABELS[TEST], prediction=out.uncertainty)


def test_evaluate_without_calibration_has_no_rule_metrics() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", coverage=0.7)
    result = sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert list(result) == ["aurc", "augrc", "risk"]


def test_evaluate_reports_nan_risk_if_nothing_is_accepted() -> None:
    sp = selective_predictor(MembersRepresenter(), criterion="total", threshold=-1.0)
    result = sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert result["coverage"] == 0.0
    assert math.isnan(result["selective_risk"])
    assert not math.isnan(result["risk"])


# -- loss and decider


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
    assert out.prediction is out.decision
    result = sp.evaluate(LABELS[TEST], PROBS[TEST])
    assert seen == {"decider": True, "loss": True}
    assert result["risk"] == pytest.approx((out.decision != LABELS[TEST]).mean())
