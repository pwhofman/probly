"""PyTorch support for selectors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ._common import _to_numpy_scores

if TYPE_CHECKING:
    import numpy as np


@_to_numpy_scores.register(torch.Tensor)
def _torch_to_numpy_scores(values: torch.Tensor) -> np.ndarray:
    """Copy a tensor on any device, with or without gradients, into a float64 NumPy array."""
    return values.detach().to("cpu", torch.float64).numpy()
