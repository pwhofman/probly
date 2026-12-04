"""Model backends: one object per loaded model that generates answers and scores tokens.

``load_backend("qwen0.5b")`` reads the model's entry in ``configs/registry/models.yaml`` and returns the
backend named there. Scripts talk to the backend instead of loading the model themselves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from common.backends.base import (
    Generation,
    GenerationParams,
    ModelBackend,
    UnsupportedSignalError,
    generation_params,
)
from common.models import get_model

if TYPE_CHECKING:
    from common.models import ModelSpec

__all__ = [
    "Generation",
    "GenerationParams",
    "ModelBackend",
    "UnsupportedSignalError",
    "generation_params",
    "ignored_params",
    "load_backend",
]


def ignored_params(backend: str) -> frozenset[str]:
    """``GenerationParams`` fields a backend cannot apply (recorded in the cache meta)."""
    if backend == "hf":
        from common.backends.hf import HFBackend  # noqa: PLC0415

        return HFBackend.ignored_params
    msg = f"backend {backend!r} is not implemented yet"
    raise ValueError(msg)


def load_backend(model: str | ModelSpec, *, device: str = "cpu", precision: str | None = None) -> ModelBackend:
    """Load the backend for a model of the registry.

    Args:
        model: Short name from ``configs/registry/models.yaml`` or its ``ModelSpec``.
        device: ``cpu``, ``mps`` or ``cuda``.
        precision: ``float32``, ``float16`` or ``bfloat16``; ``None`` uses the model's default.

    Raises:
        ValueError: If the model names a backend that is not implemented yet.
    """
    spec = get_model(model) if isinstance(model, str) else model
    if spec.backend == "hf":
        from common.backends.hf import HFBackend  # noqa: PLC0415  (loads torch and transformers)

        return HFBackend.load(spec, device=device, precision=precision or spec.precision)
    msg = f"backend {spec.backend!r} of {spec.name} is not implemented yet"
    raise ValueError(msg)
