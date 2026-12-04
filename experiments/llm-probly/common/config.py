"""Run configs: defaults for every key and expansion of value lists into a sweep.

A config is a flat YAML mapping, e.g. ``configs/qwen0.5b_triviaqa_200.yaml``.
Only ``model``, ``dataset`` and ``n`` are required; every other key has a
default in :data:`DEFAULTS`. Any key except ``methods`` may hold a list of
values; the config then describes one run per combination (the Cartesian
product), for example::

    model: [qwen0.5b, qwen1.5b]
    dataset: triviaqa
    n: 200
    semantic_backend: [nli, embedding]   # 2 x 2 = 4 runs

``methods`` keeps its meaning: a list there selects methods for every run and
is never expanded. Results folders are keyed by the semantic setup
(``results_run_name``), so a sweep over ``nli_model`` or ``embedding_model``
works; a sweep whose runs would still share a folder (for example two
``embedding_threshold`` values with the NLI backend, which ignores the
threshold) is rejected. ``python -m cli plan --config <yaml>`` prints the runs a config
describes without running anything.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from common.backends.base import GenerationParams, generation_params
from common.data import DATASETS, DEFAULT_SEED, generation_tag
from common.models import get_model
from common.nli_matrix import BACKENDS, DEFAULT_NLI_MODEL, NliSettings, results_run_name
from probly.representer.embedder.huggingface import DEFAULT_EMBEDDING_MODEL
from probly.representer.semantic_clustering.huggingface import DEFAULT_EMBEDDING_THRESHOLD

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

PRECISIONS = ("float32", "float16", "bfloat16")
DEVICES = ("cpu", "mps", "cuda")
REQUIRED = ("model", "dataset", "n")

DEFAULTS: dict[str, Any] = {
    "precision": "float32",
    "device": "cpu",
    "methods": "all",
    "semantic_backend": "nli",
    "nli_model": DEFAULT_NLI_MODEL,
    "nli_use_question": False,
    "embedding_model": DEFAULT_EMBEDDING_MODEL,
    "embedding_threshold": DEFAULT_EMBEDDING_THRESHOLD,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": None,
    "max_new_tokens": None,
    "num_samples": None,
    "seed": DEFAULT_SEED,
    "max_hours": 2.0,
    "max_runs": 20,
}
"""Default of every optional key; the values reproduce the runs made before config v2.

``max_hours`` and ``max_runs`` limit a whole sweep: ``cli run`` stops before any
work when the estimated time or the number of runs is above them.
"""

NOT_EXPANDED = frozenset({"methods"})
"""Keys whose list value is one setting, not a sweep."""

GENERATION_KEYS = ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "num_samples")
"""Generation settings a config may set; ``None`` keeps the model's default (models.yaml, then the project's)."""

SWEEP_LIMITS = frozenset({"max_hours", "max_runs"})
"""Keys that limit the whole sweep; they take a single value."""

KNOWN_KEYS = frozenset(REQUIRED) | frozenset(DEFAULTS)


def read_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file without filling defaults.

    Args:
        path: Path of the YAML file.

    Returns:
        The mapping as written in the file.

    Raises:
        TypeError: If the file does not hold a mapping.
    """
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        msg = f"{path}: a config must be a YAML mapping, got {type(raw).__name__}"
        raise TypeError(msg)
    return raw


def expand(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Fill the defaults and expand list values into one config per run.

    Args:
        raw: A config mapping as read by :func:`read_config`.

    Returns:
        One checked config per run, in the order of the Cartesian product
        (the last swept key changes fastest).

    Raises:
        ValueError: For missing or unknown keys, an empty value list, or a run
            that two combinations would write to the same results folder.
    """
    missing = [key for key in REQUIRED if key not in raw]
    if missing:
        msg = f"missing keys {missing}"
        raise ValueError(msg)
    unknown = sorted(set(raw) - KNOWN_KEYS)
    if unknown:
        msg = f"unknown keys {unknown}; known: {sorted(KNOWN_KEYS)}"
        raise ValueError(msg)

    lists = sorted(key for key in SWEEP_LIMITS if isinstance(raw.get(key), list))
    if lists:
        msg = f"{lists} limit the whole sweep and take a single value"
        raise ValueError(msg)
    full = {key: raw[key] for key in REQUIRED} | {key: raw.get(key, default) for key, default in DEFAULTS.items()}
    options: dict[str, list[Any]] = {}
    for key, value in full.items():
        if isinstance(value, list) and key not in NOT_EXPANDED:
            if not value:
                msg = f"{key}: empty list of values"
                raise ValueError(msg)
            options[key] = value
        else:
            options[key] = [value]

    runs = [check(dict(zip(options, values, strict=True))) for values in itertools.product(*options.values())]
    seen: dict[str, dict[str, Any]] = {}
    for run in runs:
        name = run_name(run)
        if name in seen:
            msg = (
                f"two runs would write to results/{name}/: {swept_values(seen[name], raw)} and {swept_values(run, raw)}"
            )
            raise ValueError(msg)
        seen[name] = run
    return runs


def check(config: dict[str, Any]) -> dict[str, Any]:
    """Check the values of one run's config.

    Args:
        config: A config with every key of :data:`KNOWN_KEYS` and single values.

    Returns:
        The same config.

    Raises:
        ValueError: For a value outside its allowed set.
        TypeError: For a value of the wrong type.
    """
    if config["dataset"] not in DATASETS:  # the datasets registered in common/data.py
        msg = f"unknown dataset {config['dataset']!r}; known: {sorted(DATASETS)}"
        raise ValueError(msg)
    n = config["n"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        msg = f"n must be a positive integer, got {n!r}"
        raise TypeError(msg)
    for key, allowed in (("precision", PRECISIONS), ("device", DEVICES), ("semantic_backend", BACKENDS)):
        if config[key] not in allowed:
            msg = f"{key} must be one of {allowed}, got {config[key]!r}"
            raise ValueError(msg)
    if not isinstance(config["embedding_model"], str) or not config["embedding_model"]:
        msg = f"embedding_model must be a model name, got {config['embedding_model']!r}"
        raise TypeError(msg)
    if not isinstance(config["nli_use_question"], bool):
        msg = f"nli_use_question must be true or false, got {config['nli_use_question']!r}"
        raise TypeError(msg)
    methods = config["methods"]
    if methods != "all" and not (isinstance(methods, list) and all(isinstance(m, str) for m in methods)):
        msg = f'methods must be "all" or a list of method names, got {methods!r}'
        raise TypeError(msg)
    _check_generation(config)
    for key in SWEEP_LIMITS:
        limit = config[key]
        if isinstance(limit, bool) or not isinstance(limit, int | float) or limit <= 0:
            msg = f"{key} must be a positive number, got {limit!r}"
            raise ValueError(msg)
    threshold = config["embedding_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not 0 < threshold <= 1:
        msg = f"embedding_threshold must be a number in (0, 1], got {threshold!r}"
        raise ValueError(msg)
    return config


def _check_generation(config: Mapping[str, Any]) -> None:
    """Check the generation settings of one run's config (``None`` = the model's default)."""
    rules: dict[str, tuple[type, Callable[[float], bool], str]] = {
        "temperature": (float, lambda v: v > 0, "a number > 0"),
        "top_p": (float, lambda v: 0 < v <= 1, "a number in (0, 1]"),
        "top_k": (int, lambda v: v >= 0, "an integer >= 0 (0 = off)"),
        "repetition_penalty": (float, lambda v: v > 0, "a number > 0"),
        "max_new_tokens": (int, lambda v: v >= 1, "an integer >= 1"),
        "num_samples": (int, lambda v: v >= 1, "an integer >= 1"),
        "seed": (int, lambda v: v >= 0, "an integer >= 0"),
    }
    for key, (kind, valid, wanted) in rules.items():
        value = config[key]
        if value is None and key != "seed":
            continue
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        if not is_number or (kind is int and not isinstance(value, int)) or not valid(value):
            msg = f"{key} must be {wanted} (or left out), got {value!r}"
            raise ValueError(msg)


def generation_overrides(config: Mapping[str, Any]) -> dict[str, Any]:
    """The generation settings the config sets itself (the others keep the model's defaults)."""
    return {key: config[key] for key in GENERATION_KEYS if config.get(key) is not None}


def generation_settings(config: Mapping[str, Any]) -> tuple[GenerationParams, GenerationParams]:
    """The run's generation settings and the model's defaults (models.yaml, then the project defaults).

    Args:
        config: One run's config.

    Returns:
        ``(settings of the run, defaults of the model)``; a model missing from the registry
        uses the project defaults.
    """
    try:
        defaults = generation_params(get_model(config["model"]))
    except KeyError:
        defaults = GenerationParams()
    return defaults.with_overrides(**generation_overrides(config)), defaults


def gen_tag(config: Mapping[str, Any]) -> str:
    """Tag of the generation settings that differ from the model's defaults, ``""`` if none (``generation_tag``)."""
    seed = config.get("seed", DEFAULT_SEED)
    if not generation_overrides(config) and seed == DEFAULT_SEED:
        return ""
    params, defaults = generation_settings(config)
    return generation_tag(params.as_dict(), defaults.as_dict(), seed)


def nli_settings(config: Mapping[str, Any]) -> NliSettings:
    """The semantic setup a run's config asks for.

    Args:
        config: One run's config.

    Returns:
        The settings the runner uses for this config.
    """
    return NliSettings(
        model=config["nli_model"],
        use_question=config["nli_use_question"],
        backend=config["semantic_backend"],
        embedding_model=config["embedding_model"],
        threshold=config["embedding_threshold"],
    )


def run_name(config: Mapping[str, Any]) -> str:
    """Results folder of a run below ``results/``, keyed by the semantic setup.

    The default NLI setup keeps ``<model>/<dataset>_<n>`` and the default embedding
    setup ``..._embedding``; any other setup gets its own suffix, e.g.
    ``qwen0.5b/triviaqa_200_deberta-base`` (``common.nli_matrix.results_run_name``).
    Non-default generation settings add the generation tag last, e.g.
    ``qwen0.5b/triviaqa_200_gen-t0.5`` (the cache file gets the same tag).

    Args:
        config: One run's config.

    Returns:
        The run name.
    """
    name = results_run_name(f"{config['model']}/{config['dataset']}_{config['n']}", nli_settings(config))
    tag = gen_tag(config)
    return f"{name}_gen-{tag}" if tag else name


def swept_keys(raw: dict[str, Any]) -> list[str]:
    """Keys that a raw config sweeps over (a list value outside :data:`NOT_EXPANDED`).

    Args:
        raw: A config mapping as read by :func:`read_config`.

    Returns:
        The swept keys in file order.
    """
    return [key for key, value in raw.items() if isinstance(value, list) and key not in NOT_EXPANDED]


def swept_values(config: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """The values of the swept keys in one run, to tell the runs of a sweep apart.

    Args:
        config: One run's config.
        raw: The raw config it was expanded from.

    Returns:
        Mapping from swept key to this run's value.
    """
    return {key: config[key] for key in swept_keys(raw)}
