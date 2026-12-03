"""Shared DropConnect implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from probly.predictor import RandomPredictor
from probly.transformation.transformation import predictor_transformation
from probly.traverse_nn import MODIFIED, is_first_layer, nn_compose
from pytraverse import CLONE, GlobalVariable, flexdispatch_traverser, traverse_with_state

if TYPE_CHECKING:
    from flax.nnx.rnglib import Rngs, RngStream
    from flextype.isinstance import LazyType

    from probly.predictor import Predictor
    from pytraverse.composition import RegisteredLooseTraverser


@runtime_checkable
class DropConnectPredictor[**In, Out](RandomPredictor[In, Out], Protocol):
    """A predictor that applies DropConnect."""


P = GlobalVariable[float]("P", "The probability of dropconnect.")

type RNG = int | Rngs | RngStream

RNGS = GlobalVariable[RNG]("RNGS", "rngs for flax layer initialization")
RNG_COLLECTION = GlobalVariable[str]("RNG_COLLECTION", "rng_collection for flax layer initialization")

dropconnect_traverser = flexdispatch_traverser[object](name="dropconnect_traverser")


def register(cls: LazyType, traverser: RegisteredLooseTraverser) -> None:
    """Register a class to be replaced by DropConnect layers."""
    dropconnect_traverser.register(
        cls=cls,
        traverser=traverser,
        skip_if=is_first_layer,
        vars={"p": P, "rng_collection": RNG_COLLECTION, "rngs": RNGS},
    )


@predictor_transformation(permitted_predictor_types=None, preserve_predictor_type=True)
@DropConnectPredictor.register_factory
def dropconnect[T: Predictor](
    base: T, p: float = 0.25, rng_collection: str = "dropconnect", rngs: Rngs | RngStream | int = 1
) -> T:
    """Create a DropConnect predictor from a base predictor based on :cite:`mobinyDropConnectEffective2021`.

    Args:
        base: The base model to be used for dropout.
        p: The probability of dropping out a neuron. Default is 0.25.
        rng_collection: Optional str for flax layer initialization. Default is "dropconnect".
        rngs: Optional rngs for flax layer initialization (types: rnglib.Rngs | rnglib.RngStream | int), default: 1.

    Returns:
        The DropConnect predictor.

    Raises:
        ValueError: If ``p`` is outside ``[0, 1]`` or ``base`` has no layer to replace.
    """
    if p < 0 or p > 1:
        msg = f"The probability p must be between 0 and 1, but got {p} instead."
        raise ValueError(msg)
    transformed, state = traverse_with_state(
        base,
        nn_compose(dropconnect_traverser),
        init={P: p, CLONE: True, RNG_COLLECTION: rng_collection, RNGS: rngs},
    )
    if not state[MODIFIED]:
        msg = f"dropconnect found no layer to replace in the base predictor of type {type(base)}."
        raise ValueError(msg)
    return transformed
