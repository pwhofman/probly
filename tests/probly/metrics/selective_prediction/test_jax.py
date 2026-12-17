"""JAX backend tests for the selective prediction metrics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from probly.metrics.selective_prediction import augrc, aurc, risk_coverage_curve  # noqa: E402

from ._suite import ALL_CHECKS  # noqa: E402


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda check: check.__name__)
def test_jax_selective_prediction_metrics(check: Callable[[Any], None]) -> None:
    check(jnp.asarray)


def test_jax_curve_and_areas_are_jittable() -> None:
    criterion = jnp.asarray([0.3, 0.1, 0.3, 0.2])
    losses = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    for metric in (aurc, augrc):
        assert float(jax.jit(metric)(criterion, losses)) == pytest.approx(float(metric(criterion, losses)))
    coverage, _, _ = jax.jit(risk_coverage_curve)(criterion, losses)
    assert coverage.shape == (4,)
