"""JAX and Flax tests for the selective predictor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")

from flax import nnx  # noqa: E402

from probly.method import ensemble  # noqa: E402
from probly.predictor import predict  # noqa: E402
from probly.representation.distribution.jax_categorical import (  # noqa: E402
    JaxCategoricalDistributionSample,
    JaxProbabilityCategoricalDistribution,
)
from probly.representer import Representer  # noqa: E402
from probly.selective_prediction import SelectivePredictor, selective_predictor  # noqa: E402
from probly.selective_prediction._common import GenericSelectivePredictor  # noqa: E402

from ._helpers import member_probabilities, sample_labels  # noqa: E402


class _JaxMembersRepresenter(Representer[Any, Any, Any, Any]):
    def __init__(self) -> None:
        super().__init__(lambda x: x)

    def represent(self, x: jax.Array) -> JaxCategoricalDistributionSample:
        return JaxCategoricalDistributionSample(array=JaxProbabilityCategoricalDistribution(x), sample_axis=1)


PROBS = member_probabilities()
LABELS = sample_labels(PROBS)


@pytest.mark.parametrize("criterion", ["total", "aleatoric", "epistemic"])
def test_jax_representation_end_to_end(criterion: str) -> None:
    probs = jnp.asarray(PROBS)
    sp = selective_predictor(_JaxMembersRepresenter(), criterion=criterion, coverage=0.7)
    sp.calibrate(None, probs[:100])
    out = sp.predict(probs[100:])
    assert isinstance(out.uncertainty, jax.Array)
    assert isinstance(out.accepted, jax.Array)
    assert isinstance(out.prediction, jax.Array)
    assert out.uncertainty.shape == (100,)
    assert 0.5 <= out.coverage <= 0.9
    result = sp.evaluate(jnp.asarray(LABELS[100:]), probs[100:])
    assert 0.0 <= result["selective_risk"] <= 1.0
    assert sp.evaluate(jnp.asarray(LABELS[100:]), prediction=out) == pytest.approx(result)


def test_jax_total_matches_numpy() -> None:
    out = selective_predictor(_JaxMembersRepresenter(), criterion="total", threshold=0.3).predict(jnp.asarray(PROBS))
    expected = 1.0 - PROBS.mean(1).max(-1)
    np.testing.assert_allclose(np.asarray(out.uncertainty), expected, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(out.prediction), PROBS.mean(1).argmax(-1))


def test_jax_batched_results_equal_the_unbatched_ones() -> None:
    probs = jnp.asarray(PROBS)
    sp = selective_predictor(_JaxMembersRepresenter(), criterion="epistemic", threshold=0.05)
    out, reference = sp.predict(probs, batch_size=37), sp.predict(probs)
    assert type(out.decision) is type(reference.decision)
    assert isinstance(out.uncertainty, jax.Array)
    assert isinstance(out.prediction, jax.Array)
    assert out.decision.shape == (200,)
    np.testing.assert_array_equal(np.asarray(out.prediction), np.asarray(reference.prediction))
    np.testing.assert_allclose(np.asarray(out.decision.probabilities), np.asarray(reference.decision.probabilities))
    np.testing.assert_allclose(np.asarray(out.uncertainty), np.asarray(reference.uncertainty), atol=1e-7)
    np.testing.assert_array_equal(np.asarray(out.accepted), np.asarray(reference.accepted))


def test_flax_ensemble_end_to_end(flax_model_small_2d_2d: nnx.Module) -> None:
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(120, 2)), dtype=jnp.float32)
    y = jnp.asarray(rng.integers(0, 2, 120))
    members = ensemble(flax_model_small_2d_2d, num_members=3, predictor_type="logit_classifier")
    sp = selective_predictor(members, criterion="epistemic", coverage=0.7)
    assert type(sp) is GenericSelectivePredictor
    assert isinstance(sp, SelectivePredictor)
    sp.calibrate(None, x[:60])
    out = sp.predict(x[60:])
    assert isinstance(out.prediction, jax.Array)
    assert out.prediction.shape == (60,)
    assert set(np.unique(np.asarray(out.prediction))) <= {0, 1}
    assert 0.4 <= out.coverage <= 1.0
    batched = predict(sp, x[60:], batch_size=25)
    np.testing.assert_array_equal(np.asarray(batched.prediction), np.asarray(out.prediction))
    np.testing.assert_allclose(np.asarray(batched.uncertainty), np.asarray(out.uncertainty), atol=1e-6)
    result = sp.evaluate(y[60:], prediction=out)
    assert result["coverage"] == pytest.approx(out.coverage)
    assert result["risk"] == pytest.approx(float((out.prediction != y[60:]).mean()))
