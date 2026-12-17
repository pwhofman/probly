"""PyTorch support for selectors."""

from __future__ import annotations

import numpy as np
import torch

from ._common import to_numpy_scores


@to_numpy_scores.register(torch.Tensor)
def torch_to_numpy_scores(values: torch.Tensor) -> np.ndarray:
    """Copy a tensor on any device, with or without gradients, into a float64 NumPy array."""
    return values.detach().cpu().numpy().astype(np.float64)
