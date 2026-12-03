"""Test for dropconnect models."""

from __future__ import annotations

import pytest

from probly.method.dropconnect import dropconnect
from probly.predictor import Predictor


def test_invalid_p_value(dummy_predictor: Predictor) -> None:
    """Tests the behavior of the dropconnect function when provided with an invalid probability value.

    This function validates that the dropconnect function raises a ValueError when
    the probability parameter `p` is outside the valid range [0, 1].

    Raises:
        ValueError: If the probability `p` is not between 0 and 1.
    """
    p = 2
    with pytest.raises(ValueError, match=f"The probability p must be between 0 and 1, but got {p} instead."):
        dropconnect(dummy_predictor, p=p)


def test_base_without_a_layer_to_modify_raises(dummy_predictor: Predictor) -> None:
    """A base in which dropconnect finds no layer to replace is rejected."""
    with pytest.raises(ValueError, match="dropconnect found no layer"):
        dropconnect(dummy_predictor)
