"""Tests for evidential regression models."""

from __future__ import annotations

from typing import Any, cast

import pytest

from probly.method.evidential.regression import evidential_regression
from probly.predictor import Predictor


def test_base_without_a_linear_layer_raises(dummy_predictor: Predictor) -> None:
    """A base in which no linear layer is found for the Normal-Inverse-Gamma head is rejected."""
    with pytest.raises(ValueError, match="found no linear layer"):
        evidential_regression(cast("Any", dummy_predictor))
