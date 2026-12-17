"""JAX tests for the selective predictor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from probly.representation.distribution.jax_categorical import (  # noqa: E402
    JaxCategoricalDistributionSample,
    JaxProbabilityCategoricalDistribution,
)
from probly.representer import Representer  # noqa: E402
from probly.selective_prediction import selective_predictor  # noqa: E402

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
    assert out.uncertainty.shape == (100,)
    assert 0.5 <= out.coverage <= 0.9
    result = sp.evaluate(jnp.asarray(LABELS[100:]), probs[100:])
    assert 0.0 <= result["selected:risk"] <= 1.0


def test_jax_total_matches_numpy() -> None:
    out = selective_predictor(_JaxMembersRepresenter(), criterion="total", threshold=0.3).predict(jnp.asarray(PROBS))
    expected = 1.0 - PROBS.mean(1).max(-1)
    np.testing.assert_allclose(np.asarray(out.uncertainty), expected, atol=1e-6)
