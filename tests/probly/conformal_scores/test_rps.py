"""Tests for the RPS nonconformity score across backends and adapters.

Covers the reference values and set expansions of Haas et al. (2026), the
properties the paper proves for the score, torch and jax dispatch parity with
the numpy implementation, label shape validation, zero-dim and single-class
rejection, the categorical-distribution and sample adapters, and the
unsupported-type fallback path.
"""

from __future__ import annotations

import numpy as np
import pytest

from probly.conformal_scores import rps_score

# Predictive distributions of Tables 1 and 2 in Haas et al. (2026).
P_UNIMODAL = np.array([0.06, 0.24, 0.32, 0.20, 0.18])
P_MULTIMODAL = np.array([0.09, 0.12, 0.40, 0.04, 0.35])

# Scores of all five candidate labels, computed in R with scoringRules 1.1.3 as
# ``rps_probs(1:5, matrix(p, 5, 5, byrow = TRUE)) / 4`` for each vector ``p`` above.
# rps_probs returns the unnormalized sum, hence the division by K - 1 = 4 of Eq. (7).
RPS_UNIMODAL = np.array([0.3876, 0.1676, 0.0676, 0.1276, 0.2876])
RPS_MULTIMODAL = np.array([0.4317, 0.2267, 0.0817, 0.1367, 0.2117])

# Step-wise set expansions with their ordinal risk as printed in the "RPS-based"
# columns of Tables 1 and 2. Labels are 1-based there.
TABLE_1 = [({3}, 0.92), ({3, 4}, 0.54), ({2, 3, 4}, 0.24), ({2, 3, 4, 5}, 0.06), ({1, 2, 3, 4, 5}, 0.00)]
TABLE_2 = [({3}, 1.04), ({3, 4}, 0.65), ({3, 4, 5}, 0.30), ({2, 3, 4, 5}, 0.09), ({1, 2, 3, 4, 5}, 0.00)]


def _torch():
    """Return torch module or skip the calling test."""
    return pytest.importorskip("torch")


def _jax_modules():
    """Return jax + jax.numpy or skip the calling test."""
    pytest.importorskip("jax")
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    return jax, jnp


def _rps_by_definition(probs: np.ndarray, label: int) -> float:
    """Evaluate Eq. (7) of Haas et al. (2026) one threshold at a time."""
    n_classes = len(probs)
    total = 0.0
    for k in range(n_classes - 1):
        total += (float(np.sum(probs[: k + 1])) - float(label <= k)) ** 2
    return total / (n_classes - 1)


def _ordinal_risk(probs: np.ndarray, members: np.ndarray) -> float:
    """Expected distance of the label to the set, Eq. (8) of Haas et al. (2026)."""
    included = np.flatnonzero(members)
    return float(sum(p * np.min(np.abs(y - included)) for y, p in enumerate(probs)))


def _random_probs(n_classes: int, n_rows: int = 25) -> np.ndarray:
    return np.random.default_rng(n_classes).dirichlet(np.ones(n_classes), size=n_rows)


class TestRPSReference:
    """RPS values against the paper and an independent implementation."""

    @pytest.mark.parametrize(("probs", "expected"), [(P_UNIMODAL, RPS_UNIMODAL), (P_MULTIMODAL, RPS_MULTIMODAL)])
    def test_matches_scoringrules(self, probs: np.ndarray, expected: np.ndarray) -> None:
        np.testing.assert_allclose(rps_score(probs), expected, rtol=1e-12)
        np.testing.assert_allclose(rps_score(np.tile(probs, (5, 1)), np.arange(5)), expected, rtol=1e-12)

    @pytest.mark.parametrize(("probs", "table"), [(P_UNIMODAL, TABLE_1), (P_MULTIMODAL, TABLE_2)])
    def test_reproduces_set_expansion_tables(self, probs: np.ndarray, table: list[tuple[set[int], float]]) -> None:
        scores = rps_score(probs)
        for threshold, (labels, risk) in zip(np.sort(scores), table, strict=True):
            members = scores <= threshold
            assert set((np.flatnonzero(members) + 1).tolist()) == labels
            # The tables print the risk with two decimals.
            assert _ordinal_risk(probs, members) == pytest.approx(risk, abs=5e-3)

    @pytest.mark.parametrize("n_classes", [2, 3, 7, 20])
    def test_matches_definition(self, n_classes: int) -> None:
        probs = _random_probs(n_classes)
        expected = np.array([[_rps_by_definition(row, label) for label in range(n_classes)] for row in probs])
        np.testing.assert_allclose(rps_score(probs), expected, rtol=1e-12, atol=1e-15)

        labels = np.arange(len(probs)) % n_classes
        np.testing.assert_allclose(
            rps_score(probs, labels), expected[np.arange(len(probs)), labels], rtol=1e-12, atol=1e-15
        )


class TestRPSProperties:
    """Properties of the score stated in Haas et al. (2026)."""

    @pytest.mark.parametrize("n_classes", [2, 3, 7, 20])
    def test_recurrence_between_adjacent_labels(self, n_classes: int) -> None:
        # Section 3.6: s(x, y_{l+1}) = s(x, y_l) + (2 F(l) - 1) / (K - 1).
        probs = _random_probs(n_classes)
        cdf = np.cumsum(probs, axis=-1)[..., :-1]
        np.testing.assert_allclose(np.diff(rps_score(probs), axis=-1), (2 * cdf - 1) / (n_classes - 1), atol=1e-14)

    @pytest.mark.parametrize("n_classes", [3, 7, 20])
    def test_sublevel_sets_are_contiguous_and_contain_the_median(self, n_classes: int) -> None:
        # Theorem 3.1: every set {y : s(x, y) <= q} is an interval of labels around the median.
        probs = _random_probs(n_classes)
        scores = rps_score(probs)
        medians = np.argmax(np.cumsum(probs, axis=-1) >= 0.5, axis=-1)
        for row, median in zip(scores, medians, strict=True):
            for threshold in row:
                included = np.flatnonzero(row <= threshold)
                assert np.array_equal(included, np.arange(included[0], included[-1] + 1))
                assert included[0] <= median <= included[-1]

    def test_two_classes_reduce_to_brier_score(self) -> None:
        probs = _random_probs(2)
        np.testing.assert_allclose(rps_score(probs), (1.0 - probs) ** 2, atol=1e-15)

    def test_scores_are_normalized_to_unit_interval(self) -> None:
        point_mass = np.array([0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(rps_score(point_mass), [1.0, 2 / 3, 1 / 3, 0.0])
        scores = rps_score(_random_probs(7))
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_supports_multi_axis_batch_shapes(self) -> None:
        probs = _random_probs(4, n_rows=6).reshape(2, 3, 4)
        labels = np.array([[0, 1, 2], [3, 2, 1]])
        flat = rps_score(probs.reshape(-1, 4), labels.reshape(-1))
        np.testing.assert_allclose(rps_score(probs, labels), flat.reshape(labels.shape))
        assert rps_score(probs).shape == probs.shape


class TestRPSValidation:
    """Input validation of the numpy implementation."""

    def test_label_shape_validation(self) -> None:
        with pytest.raises(ValueError, match="y_cal must match"):
            rps_score(np.array([[0.5, 0.5]]), np.array([[0]]))

    def test_rejects_zero_dim(self) -> None:
        with pytest.raises(ValueError, match="at least one dimension"):
            rps_score(np.array(0.5))

    def test_rejects_single_class(self) -> None:
        with pytest.raises(ValueError, match="at least two classes"):
            rps_score(np.array([[1.0]]))


class TestRPSBackends:
    """RPS dispatch correctness across backends."""

    def test_torch_matches_numpy(self) -> None:
        torch = _torch()

        probs_np = _random_probs(5)
        labels_np = np.arange(len(probs_np)) % 5
        result = rps_score(torch.tensor(probs_np), torch.tensor(labels_np))
        assert isinstance(result, torch.Tensor)
        np.testing.assert_allclose(result.numpy(), rps_score(probs_np, labels_np), atol=1e-6)

    def test_torch_no_labels_returns_full(self) -> None:
        torch = _torch()

        scores = rps_score(torch.tensor(np.stack([P_UNIMODAL, P_MULTIMODAL])))
        assert scores.shape == (2, 5)
        np.testing.assert_allclose(scores.numpy(), np.stack([RPS_UNIMODAL, RPS_MULTIMODAL]), atol=1e-6)

    def test_torch_label_shape_validation(self) -> None:
        torch = _torch()

        with pytest.raises(ValueError, match="y_cal must match"):
            rps_score(torch.tensor([[0.5, 0.5]]), torch.tensor([[0]]))

    def test_torch_rejects_zero_dim(self) -> None:
        torch = _torch()

        with pytest.raises(ValueError, match="at least one dimension"):
            rps_score(torch.tensor(0.5))

    def test_torch_rejects_single_class(self) -> None:
        torch = _torch()

        with pytest.raises(ValueError, match="at least two classes"):
            rps_score(torch.tensor([[1.0]]))

    def test_torch_sample_input(self) -> None:
        torch = _torch()
        from probly.representation.sample.torch import TorchSample  # noqa: PLC0415

        tensor = torch.tensor([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
        sample_scores = rps_score(TorchSample(tensor, sample_dim=0))
        assert torch.allclose(sample_scores, rps_score(tensor))

    def test_torch_categorical_distribution_input(self) -> None:
        torch = _torch()
        from probly.representation.distribution.torch_categorical import (  # noqa: PLC0415
            TorchProbabilityCategoricalDistribution,
        )

        probs = torch.tensor([[0.1, 0.2, 0.7]])
        labels = torch.tensor([0])
        result = rps_score(TorchProbabilityCategoricalDistribution(probs), labels)
        assert torch.allclose(result, rps_score(probs, labels))

    def test_jax_matches_numpy(self) -> None:
        jax, jnp = _jax_modules()

        probs_np = _random_probs(5)
        labels_np = np.arange(len(probs_np)) % 5
        expected = rps_score(probs_np, labels_np)
        result = rps_score(jnp.asarray(probs_np), jnp.asarray(labels_np))
        assert isinstance(result, jax.Array)
        np.testing.assert_allclose(np.asarray(result), expected, atol=1e-6)
        jitted = jax.jit(rps_score)(jnp.asarray(probs_np), jnp.asarray(labels_np))
        np.testing.assert_allclose(np.asarray(jitted), expected, atol=1e-6)

    def test_jax_no_labels_returns_full(self) -> None:
        _, jnp = _jax_modules()

        scores = rps_score(jnp.asarray(np.stack([P_UNIMODAL, P_MULTIMODAL])))
        assert scores.shape == (2, 5)
        np.testing.assert_allclose(np.asarray(scores), np.stack([RPS_UNIMODAL, RPS_MULTIMODAL]), atol=1e-6)

    def test_jax_label_shape_validation(self) -> None:
        _, jnp = _jax_modules()

        with pytest.raises(ValueError, match="y_cal must match"):
            rps_score(jnp.asarray([[0.5, 0.5]]), jnp.asarray([[0]]))

    def test_jax_rejects_zero_dim(self) -> None:
        _, jnp = _jax_modules()

        with pytest.raises(ValueError, match="at least one dimension"):
            rps_score(jnp.asarray(0.5))

    def test_jax_rejects_single_class(self) -> None:
        _, jnp = _jax_modules()

        with pytest.raises(ValueError, match="at least two classes"):
            rps_score(jnp.asarray([[1.0]]))


class TestRPSFallback:
    """The RPS dispatch raises for unknown types."""

    def test_unsupported_type_raises(self) -> None:
        with pytest.raises(NotImplementedError, match="not implemented"):
            rps_score(object())
