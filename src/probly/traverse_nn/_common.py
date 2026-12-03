"""Generic traverser helpers for neural networks."""

from __future__ import annotations

import pytraverse as t

LAYER_COUNT = t.GlobalVariable[int](
    "LAYER_COUNT",
    "The number of layers, i.e. modules with parameters, traversed so far.",
    default=0,
)
FLATTEN_SEQUENTIAL = t.StackVariable[bool](
    "FLATTEN_SEQUENTIAL",
    "Whether to flatten sequential modules after making changes.",
    default=True,
)


@t.computed
def is_first_layer(state: t.State) -> bool:
    """Whether the current layer is the first layer."""
    return state[LAYER_COUNT] == 0


MODIFIED = t.GlobalVariable[bool](
    "MODIFIED",
    "Whether a custom traverser has modified a layer.",
    default=False,
)


def _mark_modified[T](traverser: t.Traverser[T]) -> t.Traverser[T]:
    """Wrap a traverser such that it sets ``MODIFIED`` when it returns a different object than it visited."""

    def _traverser(obj: T, state: t.State[T], traverse: t.TraverserCallback[T]) -> t.TraverserResult[T]:
        new_obj, state = traverser(obj, state, traverse)
        if new_obj is not obj:
            state[MODIFIED] = True
        return new_obj, state

    return _traverser


layer_count_traverser = t.singledispatch_traverser[object](name="layer_count_traverser")

nn_traverser = t.flexdispatch_traverser[object](name="nn_traverser")


def compose(
    *traversers: t.Traverser,
    nn_traverser: t.Traverser = nn_traverser,
    name: str | None = None,
) -> t.Traverser:
    """Compose a custom traverser with neural network traversal functionality.

    This function creates a sequential traverser that combines neural network traversal,
    a custom traverser, and layer counting capabilities in a specific order.

    ``MODIFIED`` is set when the custom traversers return a different object than they visited. A custom
    traverser that modifies an object in place has to set ``MODIFIED`` itself.

    Args:
        traversers: Custom traverser functions to be composed (sequentially) with the NN traverser.
        nn_traverser: The neural network traverser to use. Defaults to the module's
            nn_traverser.
        name: Optional name for the composed traverser.

    Returns:
        A composed sequential traverser that applies NN traversal, custom traversal, and layer counting in sequence.

    """
    return t.sequential(nn_traverser, _mark_modified(t.sequential(*traversers)), layer_count_traverser, name=name)
