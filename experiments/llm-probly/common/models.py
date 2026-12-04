"""Model registry: reads ``configs/registry/models.yaml``.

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

from common.capabilities import Signal, signals_for

# In a subfolder: every configs/*.yaml is a run config (common/config.py).
MODELS_FILE = Path(__file__).resolve().parent.parent / "configs" / "registry" / "models.yaml"

STATUSES = ("benchmarked", "candidate")
PRECISIONS = ("float32", "float16", "bfloat16")
BACKENDS = ("hf", "openai_compat")  # openai_compat: in the registry now, backend class later


@dataclass(frozen=True)
class ModelSpec:
    """One entry of ``configs/registry/models.yaml``."""

    name: str
    family: str
    size: str
    status: str
    license: str
    gated: bool
    precision: str
    backend: str
    hf_id: str | None = None  # hf backend: Hugging Face repository id
    model_id: str | None = None  # openai_compat backend: the model name the server expects
    endpoint: str | None = None  # openai_compat backend: base URL, e.g. http://localhost:11434/v1
    trust_remote_code: bool = False
    stop_strings: tuple[str, ...] = ()  # extra stop strings of the family (besides EOS and newline)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)  # overrides of GenerationParams
    signals: frozenset[Signal] | None = None  # None: the backend's default (BACKEND_SIGNALS)


_REQUIRED = ("family", "size", "license")
# The id each backend needs to find the model.
_BACKEND_ID = {"hf": "hf_id", "openai_compat": "model_id"}
# Used when neither the entry nor the file's defaults set a key.
_BUILTIN_DEFAULTS: dict[str, Any] = {
    "status": "candidate",
    "gated": False,
    "precision": "float32",
    "backend": "hf",
    "trust_remote_code": False,
    "stop_strings": (),
    "chat_template_kwargs": {},
    "generation": {},
    "signals": None,
}

# What a backend provides when the model entry does not list its signals. openai_compat stays on
# the safe side: servers differ in whether they return token log-probs.
BACKEND_SIGNALS: dict[str, frozenset[Signal]] = {
    "hf": signals_for("white_box") - {Signal.HIDDEN_STATES},  # hidden states: declared, not extracted yet
    "openai_compat": signals_for("text_only"),
}
_KEYS = {f for f in ModelSpec.__dataclass_fields__ if f != "name"}


def _spec(name: str, entry: dict[str, Any], defaults: dict[str, Any]) -> ModelSpec:
    unknown = set(entry) - _KEYS
    if unknown:
        msg = f"models.yaml: unknown keys for {name}: {sorted(unknown)}"
        raise ValueError(msg)
    values: dict[str, Any] = {**_BUILTIN_DEFAULTS, **defaults, **entry}
    missing = [k for k in _REQUIRED if k not in values]
    if missing:
        msg = f"models.yaml: {name} is missing {missing}"
        raise ValueError(msg)
    for key, allowed in (("status", STATUSES), ("precision", PRECISIONS), ("backend", BACKENDS)):
        if values[key] not in allowed:
            msg = f"models.yaml: {name}.{key} is {values[key]!r}, expected one of {allowed}"
            raise ValueError(msg)
    id_key = _BACKEND_ID[values["backend"]]
    if not values.get(id_key):
        msg = f"models.yaml: {name} uses backend {values['backend']} and needs {id_key}"
        raise ValueError(msg)
    values["stop_strings"] = tuple(values["stop_strings"])
    if values["signals"] is not None:
        try:
            values["signals"] = frozenset(Signal(s) for s in values["signals"])
        except ValueError as err:
            msg = f"models.yaml: {name}.signals: {err}; known: {[s.value for s in Signal]}"
            raise ValueError(msg) from err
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
        msg = f"unknown model {name!r}; known: {', '.join(models)} (see configs/registry/models.yaml)"
        raise KeyError(msg)
    return models[name]


def model_names(status: str | None = None) -> list[str]:
    """Short names, optionally only those with the given status."""
    return [name for name, spec in load_models().items() if status is None or spec.status == status]


def model_signals(spec: ModelSpec) -> frozenset[Signal]:
    """Signals a model provides: its ``signals`` list, or else its backend's default."""
    return spec.signals if spec.signals is not None else BACKEND_SIGNALS[spec.backend]


def hf_ids(status: str | None = "benchmarked") -> dict[str, str]:
    """Short name -> Hugging Face id of the hf-backend models (benchmarked ones by default)."""
    specs = [get_model(name) for name in model_names(status)]
    return {s.name: s.hf_id for s in specs if s.backend == "hf" and s.hf_id}
