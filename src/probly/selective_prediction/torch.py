"""PyTorch support for selective predictors."""

from __future__ import annotations

from typing import Any

from ndlike.torch_like import TorchLikeImplementation
import torch
from torch import nn

from ._common import _concatenate, _inference_context


@_concatenate.register(torch.Tensor | TorchLikeImplementation)
def _torch_concatenate(first: Any, *rest: Any) -> Any:  # noqa: ANN401
    """Join tensors or tensor representations along the instance axis."""
    return torch.cat((first, *rest))


@_inference_context.register(nn.Module | torch.Tensor | TorchLikeImplementation)
def _torch_inference_context(_: object) -> torch.no_grad:
    """Do not track gradients, which selective prediction has no use for."""
    return torch.no_grad()
