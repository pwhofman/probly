"""JAX backend tests for the selectors."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from probly.selective_prediction.selectors import selector  # noqa: E402


def test_jax_selector_returns_jax_mask() -> None:
    scores = jnp.linspace(0, 1, 11)
    rule = selector(coverage=0.5).calibrate(scores)
    accepted = rule.select(scores)
    assert isinstance(accepted, jax.Array)
    assert int(accepted.sum()) == 6
