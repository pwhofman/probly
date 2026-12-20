"""JAX support for the selective predictor."""

from __future__ import annotations

from typing import Any

import jax
from jax.core import Tracer
from ndlike.jax_functions import jax_concatenate
from ndlike.jax_like import JaxLikeImplementation

from ._common import _concatenate


@_concatenate.register(jax.Array | Tracer | JaxLikeImplementation)
def _jax_concatenate(first: Any, *rest: Any) -> Any:  # noqa: ANN401
    """Join arrays or array representations along the instance axis."""
    return jax_concatenate((first, *rest))
