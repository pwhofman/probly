"""Model registry: reads ``configs/models.yaml``.

One place that knows every model the experiments can load: its Hugging Face id, family, size
label, default precision and chat-template options. Scripts look models up here by their short
name (``qwen0.5b``) instead of keeping their own lists.

    from common.models import get_model, hf_ids

    spec = get_model("qwen0.5b")
    spec.hf_id  # "Qwen/Qwen2.5-0.5B-Instruct"
    hf_ids()    # {"qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct", ...}, benchmarked models only
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import yaml

MODELS_FILE = Path(__file__).resolve().parent.parent / "configs" / "models.yaml"

STATUSES = ("benchmarked", "candidate")
PRECISIONS = ("float32", "float16", "bfloat16")
BACKENDS = ("hf",)


@dataclass(frozen=True)
class ModelSpec:
    """One entry of ``configs/models.yaml``."""

    name: str
    hf_id: str
    family: str
    size: str
    status: str
    license: str
    gated: bool
    precision: str
    backend: str
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)


_REQUIRED = ("hf_id", "family", "size", "license")
# Used when neither the entry nor the file's defaults set a key.
_BUILTIN_DEFAULTS: dict[str, Any] = {
    "status": "candidate",
    "gated": False,
    "precision": "float32",
    "backend": "hf",
    "chat_template_kwargs": {},
}
_KEYS = {f for f in ModelSpec.__dataclass_fields__ if f != "name"}


def _spec(name: str, entry: dict[str, Any], defaults: dict[str, Any]) -> ModelSpec:
    unknown = set(entry) - _KEYS
    if unknown:
        msg = f"models.yaml: unknown keys for {name}: {sorted(unknown)}"
        raise ValueError(msg)
    values = {**_BUILTIN_DEFAULTS, **defaults, **entry}
    missing = [k for k in _REQUIRED if k not in values]
    if missing:
        msg = f"models.yaml: {name} is missing {missing}"
        raise ValueError(msg)
    for key, allowed in (("status", STATUSES), ("precision", PRECISIONS), ("backend", BACKENDS)):
        if values[key] not in allowed:
            msg = f"models.yaml: {name}.{key} is {values[key]!r}, expected one of {allowed}"
            raise ValueError(msg)
    return ModelSpec(name=name, **values)


def parse_models(text: str) -> dict[str, ModelSpec]:
    """Parse the YAML text of a model registry (used for the file and in tests)."""
    raw = yaml.safe_load(text) or {}
    defaults = raw.get("defaults", {})
    unknown = set(defaults) - _KEYS
    if unknown:
        msg = f"models.yaml: unknown keys in defaults: {sorted(unknown)}"
        raise ValueError(msg)
    return {name: _spec(name, entry or {}, defaults) for name, entry in (raw.get("models") or {}).items()}


@cache
def load_models(path: Path = MODELS_FILE) -> dict[str, ModelSpec]:
    """All models of the registry, by short name, in file order."""
    return parse_models(path.read_text(encoding="utf-8"))


def get_model(name: str) -> ModelSpec:
    """The registry entry of one model; a clear error for an unknown name."""
    models = load_models()
    if name not in models:
        msg = f"unknown model {name!r}; known: {', '.join(models)} (see configs/models.yaml)"
        raise KeyError(msg)
    return models[name]


def model_names(status: str | None = None) -> list[str]:
    """Short names, optionally only those with the given status."""
    return [name for name, spec in load_models().items() if status is None or spec.status == status]


def hf_ids(status: str | None = "benchmarked") -> dict[str, str]:
    """Short name -> Hugging Face id (benchmarked models by default)."""
    return {name: get_model(name).hf_id for name in model_names(status)}
