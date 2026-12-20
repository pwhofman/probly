"""The PyTorch flavor of the selective predictor."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Self, override

from ndlike.torch_like import TorchLikeImplementation
import torch
from torch import nn

from ._common import (
    SelectivePrediction,
    _concatenate,
    _name,
    _SelectivePredictorBase,
    _to_numpy,
    selective_predictor_generator,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np


@_to_numpy.register(torch.Tensor)
def _torch_to_numpy(values: torch.Tensor) -> np.ndarray:
    """Copy a tensor on any device, with or without gradients, into a float64 NumPy array."""
    return values.detach().to("cpu", torch.float64).numpy()


@_concatenate.register(torch.Tensor | TorchLikeImplementation)
def _torch_concatenate(first: Any, *rest: Any) -> Any:  # noqa: ANN401
    """Join tensors or tensor representations along the instance axis."""
    return torch.cat((first, *rest))


def _torch_adopt_loaded_threshold(module: TorchSelectivePredictor, _incompatible_keys: object) -> None:
    """After ``load_state_dict``: take over a loaded threshold, or keep the current one if none was saved."""
    loaded = float(module.fitted_threshold)
    # A fixed threshold is an argument, not fitted state: a saved one does not replace it.
    if not math.isnan(loaded) and module.threshold is None:
        module.selector_.threshold = loaded
    module._store_threshold()  # noqa: SLF001


@selective_predictor_generator.register(nn.Module)
class TorchSelectivePredictor[**In, D](_SelectivePredictorBase[In, D], nn.Module):
    """Selective predictor around a PyTorch module, built by ``selective_predictor``.

    It is a module itself: the wrapped model is its submodule ``predictor``, ``forward`` forwards to it, and
    ``to(device)`` moves it. The threshold is kept in the buffer ``fitted_threshold`` (NaN before calibration),
    so ``state_dict()`` saves it and ``load_state_dict()`` restores it into a predictor built with the same
    arguments.

    ``predict``, ``calibrate`` and ``evaluate`` run the model under ``torch.no_grad()`` and leave its training
    or evaluation mode as it is: call ``eval()`` first, unless the method samples in training mode on purpose.

    See :func:`~probly.selective_prediction.selective_predictor` for the arguments.
    """

    predictor: nn.Module
    fitted_threshold: torch.Tensor

    def __init__(self, predictor: nn.Module, **options: Any) -> None:  # noqa: ANN401
        """Initialize the selective predictor, see :func:`~probly.selective_prediction.selective_predictor`."""
        super().__init__(predictor, **options)
        # A new module starts in training mode; this one takes over the mode of the model it wraps.
        self.training = predictor.training
        self.register_buffer("fitted_threshold", torch.tensor(math.nan, dtype=torch.float64))
        self._store_threshold()
        self.register_load_state_dict_post_hook(_torch_adopt_loaded_threshold)

    def _store_threshold(self) -> None:
        """Write the threshold of the selector into the buffer."""
        threshold = self.selector_.threshold
        self.fitted_threshold.fill_(math.nan if threshold is None else threshold)

    @override
    def extra_repr(self) -> str:
        return f"criterion={_name(self.criterion)!r}, {self.selector_!r}"

    def forward(self, *args: In.args, **kwargs: In.kwargs) -> Any:  # noqa: ANN401
        """Forward to the wrapped model."""
        return self.predictor(*args, **kwargs)

    @override
    def predict(
        self,
        *args: Any,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> SelectivePrediction[D]:
        with torch.no_grad():
            return super().predict(*args, batch_size=batch_size, **kwargs)

    @override
    def calibrate(
        self,
        y_calib: object,
        *calib_args: Any,
        batch_size: int | None = None,
        **calib_kwargs: Any,
    ) -> Self:
        with torch.no_grad():
            super().calibrate(y_calib, *calib_args, batch_size=batch_size, **calib_kwargs)
        self._store_threshold()
        return self

    @override
    def evaluate(
        self,
        y: object,
        *args: Any,
        metrics: str | Iterable[str] | None = None,
        batch_size: int | None = None,
        prediction: SelectivePrediction[D] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        with torch.no_grad():
            return super().evaluate(y, *args, metrics=metrics, batch_size=batch_size, prediction=prediction, **kwargs)
