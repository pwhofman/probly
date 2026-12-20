"""PyTorch tests for the selective predictor."""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from probly.method import dropout, ensemble  # noqa: E402
from probly.method.cast import cast  # noqa: E402
from probly.metrics import log_loss_per_instance  # noqa: E402
from probly.predictor import predict  # noqa: E402
from probly.representer import representer  # noqa: E402
from probly.selective_prediction import SelectivePredictor, selective_predictor, selector  # noqa: E402
from probly.selective_prediction._common import GenericSelectivePredictor  # noqa: E402
from probly.selective_prediction.torch import TorchSelectivePredictor  # noqa: E402


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(400, 2, generator=generator)
    y = (x[:, 0] + 0.5 * torch.randn(400, generator=generator) > 0).long()
    return x, y


def _network(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 2))


def _train(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.nn.Module:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(60):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return model


X, Y = _data()
TRAIN, CALIB, TEST = slice(0, 200), slice(200, 300), slice(300, 400)


@pytest.fixture(scope="module")
def trained() -> torch.nn.Module:
    return _train(_network(), X[TRAIN], Y[TRAIN])


@pytest.fixture
def classifier(trained: torch.nn.Module) -> torch.nn.Module:
    return cast(trained.eval(), predictor_type="logit_classifier")


# -- the wrapper pattern


def test_module_gives_the_torch_flavor(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="total", coverage=0.8)
    assert isinstance(sp, TorchSelectivePredictor)
    assert isinstance(sp, torch.nn.Module)
    assert isinstance(sp, SelectivePredictor)
    assert not isinstance(classifier, SelectivePredictor)
    assert sp.predictor is classifier
    assert "criterion='total'" in repr(sp)
    assert "coverage=0.8" in repr(sp)


def test_predictor_type_can_be_declared_inline(trained: torch.nn.Module) -> None:
    sp = selective_predictor(_network(1).eval(), predictor_type="logit_classifier", criterion="total", threshold=0.4)
    assert sp.predict(X[TEST]).uncertainty.shape == (100,)
    assert trained is not sp.predictor


def test_forward_forwards_to_the_wrapped_model(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="total", threshold=0.2)
    torch.testing.assert_close(sp(X[TEST]), classifier(X[TEST]))
    assert sp(X[TEST]).requires_grad


def test_probly_predict_calls_the_selective_predictor(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="total", threshold=0.2)
    out = predict(sp, X[TEST])
    assert isinstance(out.accepted, torch.Tensor)
    assert torch.equal(out.accepted, sp.predict(X[TEST]).accepted)


def test_list_of_modules_gives_the_generic_flavor(trained: torch.nn.Module) -> None:
    members = [cast(_network(seed).eval(), predictor_type="logit_classifier") for seed in range(3)]
    sp = selective_predictor(members, criterion="epistemic", coverage=0.7)
    assert type(sp) is GenericSelectivePredictor
    # No torch.no_grad() here: the scores carry gradients and are still usable.
    sp.calibrate(None, X[CALIB])
    assert "selective_risk" in sp.evaluate(Y[TEST], X[TEST])
    assert trained.training is False


# -- the threshold lives in the state dict


def test_state_dict_round_trip_of_the_threshold(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="total", coverage=0.8)
    assert torch.isnan(sp.state_dict()["fitted_threshold"])
    sp.calibrate(None, X[CALIB])
    state = sp.state_dict()
    assert state["fitted_threshold"].dtype == torch.float64
    assert float(state["fitted_threshold"]) == sp.threshold_
    assert any(name.startswith("predictor.") for name in state)

    fresh = selective_predictor(
        cast(_network(seed=7).eval(), predictor_type="logit_classifier"), criterion="total", coverage=0.8
    )
    assert not fresh.is_calibrated
    fresh.load_state_dict(state)
    assert fresh.is_calibrated
    assert fresh.threshold_ == sp.threshold_
    out, reference = fresh.predict(X[TEST]), sp.predict(X[TEST])
    torch.testing.assert_close(out.uncertainty, reference.uncertainty)
    assert torch.equal(out.accepted, reference.accepted)


def test_loading_an_uncalibrated_state_keeps_the_threshold(classifier: torch.nn.Module) -> None:
    uncalibrated = selective_predictor(classifier, criterion="total", coverage=0.8).state_dict()
    fixed = selective_predictor(classifier, criterion="total", threshold=0.25)
    assert float(fixed.state_dict()["fitted_threshold"]) == 0.25
    fixed.load_state_dict(uncalibrated)
    assert fixed.threshold_ == 0.25
    assert float(fixed.state_dict()["fitted_threshold"]) == 0.25


def test_infinite_thresholds_survive_the_state_dict(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="total", coverage=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the selector may warn that full coverage accepts everything
        sp.calibrate(None, X[CALIB])
    assert sp.threshold_ == float("inf")
    fresh = selective_predictor(classifier, criterion="total", coverage=1.0)
    fresh.load_state_dict(sp.state_dict())
    assert fresh.threshold_ == float("inf")
    assert fresh.predict(X[TEST]).coverage == 1.0


# -- end to end


def test_mc_dropout_end_to_end(trained: torch.nn.Module) -> None:
    model = dropout(trained, p=0.2, predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", coverage=0.8, num_samples=20)
    assert isinstance(sp, TorchSelectivePredictor)
    sp.calibrate(Y[CALIB], X[CALIB])
    out = sp.predict(X[TEST])
    assert isinstance(out.uncertainty, torch.Tensor)
    assert out.uncertainty.shape == (100,)
    assert out.accepted.dtype == torch.bool
    assert not out.uncertainty.requires_grad
    assert 0.6 <= out.coverage <= 1.0
    result = sp.evaluate(Y[TEST], X[TEST])
    assert result["selective_risk"] <= result["risk"] + 0.02


def test_evaluate_of_a_prediction_does_not_sample_again(trained: torch.nn.Module) -> None:
    model = dropout(trained, p=0.2, predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", coverage=0.8, num_samples=5).calibrate(None, X[CALIB])
    out = sp.predict(X[TEST])
    result = sp.evaluate(Y[TEST], prediction=out)
    errors = (out.prediction != Y[TEST]).double()
    assert result["risk"] == pytest.approx(float(errors.mean()))
    assert result["coverage"] == pytest.approx(out.coverage)
    assert result["selective_risk"] == pytest.approx(float(errors[out.accepted].mean()))
    assert sp.evaluate(Y[TEST], prediction=out) == pytest.approx(result)
    with pytest.raises(TypeError, match="both"):
        sp.evaluate(Y[TEST], X[TEST], prediction=out)
    with pytest.raises(TypeError, match="neither"):
        sp.evaluate(Y[TEST])


def test_sampling_method_needs_num_samples(trained: torch.nn.Module) -> None:
    model = dropout(trained, p=0.2, predictor_type="logit_classifier")
    with pytest.raises(TypeError) as info:
        selective_predictor(model, criterion="total", coverage=0.8)
    assert any("num_samples" in note for note in info.value.__notes__)


@pytest.mark.parametrize("criterion", ["total", "aleatoric", "epistemic"])
def test_ensemble_has_all_notions(criterion: str) -> None:
    members = ensemble(_network(), num_members=3, predictor_type="logit_classifier")
    sp = selective_predictor(members, criterion=criterion, coverage=0.7).calibrate(None, X[CALIB])
    assert isinstance(sp, TorchSelectivePredictor)
    out = sp.predict(X[TEST])
    assert out.uncertainty.shape == (100,)
    assert 0.5 <= out.coverage <= 0.9


def test_total_matches_the_mean_prediction(trained: torch.nn.Module) -> None:
    members = ensemble(trained, num_members=3, predictor_type="logit_classifier")
    for member in members:
        member.eval()
    out = selective_predictor(members, criterion="total", threshold=0.2).predict(X[TEST])
    with torch.no_grad():
        mean = torch.stack([torch.softmax(member(X[TEST]), -1) for member in members]).mean(0)
    torch.testing.assert_close(out.uncertainty, 1.0 - mean.max(-1).values, atol=1e-6, rtol=0)
    torch.testing.assert_close(out.decision.probabilities, mean, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(out.accepted.numpy(), (1.0 - mean.max(-1).values <= 0.2).numpy())


def test_prediction_holds_the_class_index(classifier: torch.nn.Module) -> None:
    out = selective_predictor(classifier, criterion="total", threshold=0.2).predict(X[TEST])
    with torch.no_grad():
        labels = classifier(X[TEST]).argmax(-1)
    assert isinstance(out.prediction, torch.Tensor)
    assert out.prediction.dtype == torch.long
    assert torch.equal(out.prediction, labels)
    assert torch.equal(out.prediction[out.accepted], labels[out.accepted])


def test_log_loss_gives_entropy(trained: torch.nn.Module, classifier: torch.nn.Module) -> None:
    out = selective_predictor(classifier, criterion="total", threshold=1.0, loss=log_loss_per_instance).predict(X[TEST])
    with torch.no_grad():
        probabilities = torch.softmax(trained(X[TEST]), -1)
    entropy = -(probabilities * probabilities.log()).sum(-1)
    torch.testing.assert_close(out.uncertainty, entropy, atol=1e-5, rtol=0)


def test_single_network_has_no_epistemic_part(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="epistemic", threshold=0.1)
    with pytest.raises(KeyError, match="only 'total'"):
        sp.predict(X[TEST])


def test_risk_rule_with_torch_labels(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="total", risk=0.3, delta=0.2).calibrate(Y[CALIB], X[CALIB])
    assert sp.is_calibrated
    assert isinstance(sp.threshold_, float)
    assert float(sp.fitted_threshold) == sp.threshold_


# -- gradients and modes


@pytest.mark.parametrize("training", [True, False])
def test_training_mode_and_grad_mode_are_left_as_they_are(trained: torch.nn.Module, training: bool) -> None:
    model = cast(trained.train(training), predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", coverage=0.8)
    sp.calibrate(Y[CALIB], X[CALIB])
    out = sp.predict(X[TEST])
    sp.evaluate(Y[TEST], X[TEST])
    assert trained.training is training
    assert sp.training is training
    assert torch.is_grad_enabled()
    assert not out.uncertainty.requires_grad
    assert not out.decision.probabilities.requires_grad
    trained.eval()


def test_no_grad_does_not_leak_after_an_error(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(classifier, criterion="epistemic", threshold=0.1)
    with pytest.raises(KeyError):
        sp.predict(X[TEST])
    assert torch.is_grad_enabled()


def test_no_grad_also_for_tensors_inside_a_dictionary(trained: torch.nn.Module) -> None:
    class DictModel(torch.nn.Module):
        def __init__(self, net: torch.nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            return self.net(batch["x"])

    model = cast(DictModel(trained).eval(), predictor_type="logit_classifier")
    out = selective_predictor(model, criterion="total", threshold=0.2).predict({"x": X[TEST]})
    assert not out.uncertainty.requires_grad


def test_ready_representer_around_a_module_gets_no_special_treatment(classifier: torch.nn.Module) -> None:
    sp = selective_predictor(representer(classifier), criterion="total", threshold=0.2)
    assert type(sp) is GenericSelectivePredictor
    out = sp.predict(X[TEST])
    assert out.uncertainty.requires_grad
    assert "selective_risk" in sp.evaluate(Y[TEST], X[TEST])


# -- batching


def test_batched_results_equal_the_unbatched_ones() -> None:
    members = ensemble(_network(), num_members=3, predictor_type="logit_classifier")
    for member in members:
        member.eval()
    whole = selective_predictor(members, criterion="epistemic", coverage=0.7).calibrate(None, X[CALIB])
    batched = selective_predictor(members, criterion="epistemic", coverage=0.7).calibrate(None, X[CALIB], batch_size=33)
    assert batched.threshold_ == pytest.approx(whole.threshold_, abs=1e-7)
    out, reference = whole.predict(X[TEST], batch_size=33), whole.predict(X[TEST])
    assert type(out.decision) is type(reference.decision)
    assert isinstance(out.uncertainty, torch.Tensor)
    assert out.uncertainty.shape == (100,)
    assert torch.equal(out.prediction, reference.prediction)
    torch.testing.assert_close(out.decision.probabilities, reference.decision.probabilities, atol=1e-6, rtol=0)
    torch.testing.assert_close(out.uncertainty, reference.uncertainty, atol=1e-6, rtol=0)
    assert whole.evaluate(Y[TEST], X[TEST], batch_size=33) == pytest.approx(whole.evaluate(Y[TEST], X[TEST]), abs=1e-6)


def test_batching_cuts_keyword_tensors_and_passes_other_inputs_whole(trained: torch.nn.Module) -> None:
    class KeywordModel(torch.nn.Module):
        def __init__(self, net: torch.nn.Module) -> None:
            super().__init__()
            self.net = net
            self.seen: list[tuple[int, int, int]] = []

        def forward(self, x: torch.Tensor, *, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            self.seen.append((len(x), len(shift), len(scale)))
            return self.net(x + shift) * scale.sum()

    model = cast(KeywordModel(trained).eval(), predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", threshold=0.2)
    shift, scale = torch.linspace(0, 1, 100)[:, None], torch.ones(3)
    reference = sp.predict(X[TEST], shift=shift, scale=scale)
    model.seen.clear()
    out = sp.predict(X[TEST], shift=shift, scale=scale, batch_size=40)
    assert model.seen == [(40, 40, 3), (40, 40, 3), (20, 20, 3)]
    torch.testing.assert_close(out.uncertainty, reference.uncertainty, atol=1e-6, rtol=0)


# -- precision


def test_low_precision_scores_calibrate(classifier: torch.nn.Module) -> None:
    scores = torch.linspace(0, 1, 11, dtype=torch.bfloat16)
    assert selector(coverage=0.5).calibrate(scores).is_calibrated

    def half_precision(representation: Any) -> torch.Tensor:  # noqa: ANN401
        return (1.0 - representation.probabilities.max(-1).values).to(torch.bfloat16)

    sp = selective_predictor(classifier, criterion=half_precision, coverage=0.5).calibrate(None, X[CALIB])
    out = sp.predict(X[TEST])
    assert out.uncertainty.dtype == torch.bfloat16
    assert sp.evaluate(Y[TEST], prediction=out)["coverage"] == pytest.approx(out.coverage)


def test_a_fixed_threshold_is_not_replaced_by_a_loaded_state() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 4))
    fitted = selective_predictor(model, criterion="total", coverage=0.5, predictor_type="logit_classifier")
    fitted.calibrate(None, torch.randn(20, 3))
    fixed = selective_predictor(model, criterion="total", threshold=0.9, predictor_type="logit_classifier")
    fixed.load_state_dict(fitted.state_dict())
    assert fixed.threshold_ == 0.9
    assert float(fixed.fitted_threshold) == 0.9
