"""Shared normal-inverse-gamma head transformation implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from probly.traverse_nn import nn_compose
from pytraverse import CLONE, TRAVERSE_REVERSED, GlobalVariable, flexdispatch_traverser, traverse_with_state

if TYPE_CHECKING:
    from flextype.isinstance import LazyType

    from probly.predictor import Predictor
    from pytraverse.composition import RegisteredLooseTraverser

REPLACED_LAST_LINEAR = GlobalVariable[bool](
    "REPLACED_LAST_LINEAR",
    "Whether the last linear layer has been replaced with a NormalInverseGammaLinear layer.",
    default=False,
)

normal_inverse_gamma_head_traverser = flexdispatch_traverser[object](name="normal_inverse_gamma_head_traverser")


def register(cls: LazyType, traverser: RegisteredLooseTraverser) -> None:
    """Register a class to be replaced by a normal inverse gamma layer."""
    normal_inverse_gamma_head_traverser.register(
        cls=cls, traverser=traverser, skip_if=lambda s: s[REPLACED_LAST_LINEAR]
    )


def normal_inverse_gamma_head[T: Predictor](base: T) -> T:
    """Replace the final linear layer with a Normal-Inverse-Gamma head based on :cite:`aminiDeepEvidential2020`.

    Args:
        base: The base model to be transformed.

    Returns:
        The transformed predictor.

    Raises:
        ValueError: If ``base`` has no linear layer to replace.
    """
    transformed, state = traverse_with_state(
        base, nn_compose(normal_inverse_gamma_head_traverser), init={TRAVERSE_REVERSED: True, CLONE: True}
    )
    if not state[REPLACED_LAST_LINEAR]:
        msg = f"normal_inverse_gamma_head found no linear layer to replace in the base predictor of type {type(base)}."
        raise ValueError(msg)
    return transformed
