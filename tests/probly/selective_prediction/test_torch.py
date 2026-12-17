"""PyTorch tests for the selective predictor."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from probly.method import dropout, ensemble  # noqa: E402
from probly.method.cast import cast  # noqa: E402
from probly.metrics import log_loss_per_instance  # noqa: E402
from probly.predictor import predict  # noqa: E402
from probly.selective_prediction import selective_predictor  # noqa: E402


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


def test_mc_dropout_end_to_end(trained: torch.nn.Module) -> None:
    model = dropout(trained, p=0.2, predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", coverage=0.8, num_samples=20)
    sp.calibrate(Y[CALIB], X[CALIB])
    out = sp.predict(X[TEST])
    assert isinstance(out.uncertainty, torch.Tensor)
    assert out.uncertainty.shape == (100,)
    assert out.accepted.dtype == torch.bool
    assert not out.uncertainty.requires_grad
    assert 0.6 <= out.coverage <= 1.0
    result = sp.evaluate(Y[TEST], X[TEST])
    assert result["selected:risk"] <= result["risk@1"] + 0.02
    assert isinstance(predict(sp, X[TEST]).accepted, torch.Tensor)


def test_sampling_method_needs_num_samples(trained: torch.nn.Module) -> None:
    model = dropout(trained, p=0.2, predictor_type="logit_classifier")
    with pytest.raises(TypeError) as info:
        selective_predictor(model, criterion="total", coverage=0.8)
    assert any("num_samples" in note for note in info.value.__notes__)


@pytest.mark.parametrize("criterion", ["total", "aleatoric", "epistemic"])
def test_ensemble_has_all_notions(criterion: str) -> None:
    members = ensemble(_network(), num_members=3, predictor_type="logit_classifier")
    sp = selective_predictor(members, criterion=criterion, coverage=0.7).calibrate(None, X[CALIB])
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


def test_log_loss_gives_entropy(trained: torch.nn.Module) -> None:
    model = cast(trained.eval(), predictor_type="logit_classifier")
    out = selective_predictor(model, criterion="total", threshold=1.0, loss=log_loss_per_instance).predict(X[TEST])
    with torch.no_grad():
        probabilities = torch.softmax(trained(X[TEST]), -1)
    entropy = -(probabilities * probabilities.log()).sum(-1)
    torch.testing.assert_close(out.uncertainty, entropy, atol=1e-5, rtol=0)


def test_single_network_has_no_epistemic_part(trained: torch.nn.Module) -> None:
    model = cast(trained.eval(), predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="epistemic", threshold=0.1)
    with pytest.raises(KeyError, match="only 'total'"):
        sp.predict(X[TEST])


def test_training_mode_is_left_as_it_is(trained: torch.nn.Module) -> None:
    model = cast(trained.eval(), predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", threshold=0.2)
    sp.predict(X[TEST])
    assert not trained.training
    assert torch.is_grad_enabled()


def test_risk_rule_with_torch_labels(trained: torch.nn.Module) -> None:
    model = cast(trained.eval(), predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", risk=0.3, delta=0.2).calibrate(Y[CALIB], X[CALIB])
    assert sp.is_calibrated
    assert isinstance(sp.threshold_, float)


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


def test_pickle_round_trip_of_a_cast_model(trained: torch.nn.Module) -> None:
    model = cast(trained.eval(), predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", coverage=0.8).calibrate(None, X[CALIB])
    restored = pickle.loads(pickle.dumps(sp))  # noqa: S301
    assert restored.threshold_ == sp.threshold_
    torch.testing.assert_close(restored.predict(X[TEST]).uncertainty, sp.predict(X[TEST]).uncertainty)


def test_pickle_round_trip_of_a_dropout_model(trained: torch.nn.Module) -> None:
    model = dropout(trained, p=0.2, predictor_type="logit_classifier")
    sp = selective_predictor(model, criterion="total", coverage=0.8, num_samples=5).calibrate(None, X[CALIB])
    restored = pickle.loads(pickle.dumps(sp))  # noqa: S301
    assert restored.threshold_ == sp.threshold_
    assert restored.predict(X[TEST]).uncertainty.shape == (100,)


def test_low_precision_scores_calibrate() -> None:
    scores = torch.linspace(0, 1, 11, dtype=torch.bfloat16)
    assert selective_predictor  # the selectors accept any floating point tensor
    from probly.selective_prediction import selector  # noqa: PLC0415

    assert selector(coverage=0.5).calibrate(scores).is_calibrated
