"""PyTorch support for the selective predictor."""

from __future__ import annotations

import torch

from ._common import inference_context


@inference_context.register(torch.Tensor)
def torch_inference_context(inputs: torch.Tensor) -> torch.no_grad:  # noqa: ARG001
    """Run the model without tracking gradients."""
    return torch.no_grad()
