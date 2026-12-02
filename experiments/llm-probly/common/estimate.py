"""Time estimate of a run or a sweep before anything is computed.

The estimate uses only timings that earlier runs stored:

- generation: ``seconds_per_question_last_run`` in ``data/<model>/*.meta.json``
  (same model; the closest dataset, device and precision first),
- NLI: ``seconds_per_question`` in ``data/*/*.nli.<tag>.npz`` (same NLI setup;
  the same model first),
- methods: ``seconds_per_question`` in ``results/<model>/*/<method>.json`` (the
  same model first, otherwise the slowest other model). A method that never ran
  and does not call the model is counted as 0, because it only reads the cache.

Work that is already done (an existing cache, cached NLI matrices, an existing
result file) costs nothing. Runs of a sweep that share a generation or NLI cache
pay for it once. Loading the model is not included. A part without any stored
timing is ``None`` (unknown), and so is the total.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from common import data, io
from common.config import run_name
from common.data import cache_path, load_jsonl
from common.nli_matrix import NliSettings, cached_nli_seconds, count_cached_questions, nli_cache_path

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from common.registry import MethodSpec


@dataclass(frozen=True)
class RunEstimate:
    """Estimated seconds of one run, split by step.

    Attributes:
        run: Results folder of the run below ``results/``.
        generation: Seconds for generating the cache (0 if it exists or an earlier run of the sweep makes it).
        nli: Seconds for the missing NLI matrices (0 if no method uses NLI or all are cached).
        methods: Seconds for the method results that do not exist yet.
        notes: Where each timing comes from, or why it is unknown.
    """

    run: str
    generation: float | None
    nli: float | None
    methods: float | None
    notes: tuple[str, ...]

    @property
    def total(self) -> float | None:
        """Sum of the three parts, or None if any part is unknown."""
        parts = (self.generation, self.nli, self.methods)
        return None if any(part is None for part in parts) else sum(p for p in parts if p is not None)


def shown(path: Path) -> str:
    """Path relative to ``experiments/llm-probly`` when it is inside, for shorter notes."""
    root = data.DATA_DIR.parent
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def nli_settings_of(config: Mapping[str, Any]) -> NliSettings:
    """The NLI setup a run's config asks for.

    Args:
        config: One run's config.

    Returns:
        The settings the runner would use for this config.
    """
    return NliSettings(
        model=config["nli_model"],
        use_question=config["nli_use_question"],
        backend=config["semantic_backend"],
        threshold=config["embedding_threshold"],
    )


def generation_rate(config: Mapping[str, Any]) -> tuple[float | None, str]:
    """Stored generation seconds per question for the config's model.

    Args:
        config: One run's config.

    Returns:
        Seconds per question (None if no cache of this model has a timing) and where it comes from.
    """
    best: tuple[tuple[bool, bool, bool, int], float, Path] | None = None
    for path in sorted((data.DATA_DIR / config["model"]).glob("*.meta.json")):
        meta = json.loads(path.read_text())
        seconds = meta.get("seconds_per_question_last_run")
        if not seconds:
            continue
        settings, environment = meta.get("settings", {}), meta.get("environment", {})
        rank = (
            settings.get("dataset") == config["dataset"],
            environment.get("device") == config["device"],
            settings.get("precision") == config["precision"],
            int(settings.get("n", 0)),
        )
        if best is None or rank > best[0]:
            best = (rank, float(seconds), path)
    if best is None:
        return None, f"generation: no timing for {config['model']} (no .meta.json with a timing in data/)"
    return best[1], f"generation: {best[1]:.2f} s/question from {shown(best[2])}"


def nli_rate(settings: NliSettings, model: str) -> tuple[float | None, str]:
    """Stored NLI seconds per question for an NLI setup.

    Args:
        settings: The NLI setup.
        model: Short model name; its own caches are preferred.

    Returns:
        Seconds per question (None if no cache of this setup has a timing) and where it comes from.
    """
    pattern = f"*.nli.{settings.tag}.npz"
    for paths in (sorted((data.DATA_DIR / model).glob(pattern)), sorted(data.DATA_DIR.glob(f"*/{pattern}"))):
        for path in paths:
            seconds = cached_nli_seconds(path)
            if seconds > 0:
                return seconds, f"NLI: {seconds:.2f} s/question from {shown(path)}"
    return None, f"NLI: no timing for {settings.tag} (no NLI cache with this setup in data/)"


def method_rate(name: str, model: str) -> tuple[float | None, str]:
    """Stored seconds per question of one method.

    Args:
        name: Method name.
        model: Short model name; its own results are preferred, otherwise the slowest other model is used.

    Returns:
        Seconds per question (None if the method has no result anywhere) and where it comes from.
    """
    own: list[float] = []
    other: list[float] = []
    for path in sorted(io.RESULTS_ROOT.glob(f"*/*/{name}.json")):
        seconds = json.loads(path.read_text()).get("seconds_per_question")
        if isinstance(seconds, int | float):
            (own if path.parent.parent.name == model else other).append(float(seconds))
    if own:
        return max(own), f"{name}: {max(own):.3f} s/question ({model})"
    if other:
        return max(other), f"{name}: {max(other):.3f} s/question (slowest other model, {model} has no result)"
    return None, f"{name}: no timing (never run)"


def estimate_runs(
    runs: Sequence[tuple[Mapping[str, Any], Mapping[str, MethodSpec]]], *, force: bool = False
) -> list[RunEstimate]:
    """Estimate every run of a sweep, in order.

    Args:
        runs: Pairs of (run config, methods that run will compute).
        force: Whether existing method results are recomputed (``--force``).

    Returns:
        One estimate per run; a cache shared by several runs is paid by the first of them.
    """
    made: set[Path] = set()
    estimates = []
    for config, methods in runs:
        n = config["n"]
        notes: list[str] = []
        data_file = cache_path(config["model"], n, config["dataset"])
        exists = data_file.exists() or data_file in made

        generation: float | None = 0.0
        if not exists:
            rate, note = generation_rate(config)
            generation = None if rate is None else rate * n
            notes.append(note)
            made.add(data_file)

        nli: float | None = 0.0
        if any(spec.uses_nli for spec in methods.values()):
            settings = nli_settings_of(config)
            nli_file = nli_cache_path(data_file, settings)
            cached = count_cached_questions(nli_file, settings, load_jsonl(data_file)) if data_file.exists() else 0
            missing = 0 if nli_file in made else n - cached
            if missing > 0:
                rate, note = nli_rate(settings, config["model"])
                nli = None if rate is None else rate * missing
                notes.append(note)
                made.add(nli_file)

        method_seconds: float | None = 0.0
        folder = io.RESULTS_ROOT / run_name(config)
        for name in methods:
            if not force and (folder / f"{name}.json").exists():
                continue
            rate, note = method_rate(name, config["model"])
            if rate is None and not methods[name].needs_model:  # reads only the cache (NLI is counted above)
                rate, note = 0.0, f"{name}: no timing, assumed fast (reads only the cache)"
            notes.append(note)
            method_seconds = None if rate is None or method_seconds is None else method_seconds + rate * n

        estimates.append(RunEstimate(run_name(config), generation, nli, method_seconds, tuple(notes)))
    return estimates


def format_seconds(seconds: float | None) -> str:
    """Seconds as a short text, e.g. ``"1 h 05 min"``, ``"12 min"``, ``"40 s"``, or ``"unknown"``.

    Args:
        seconds: Seconds, or None.

    Returns:
        The text.
    """
    if seconds is None:
        return "unknown"
    if seconds < 60:  # noqa: PLR2004 - one minute
        return f"{seconds:.0f} s"
    minutes = round(seconds / 60)
    if minutes < 60:  # noqa: PLR2004 - one hour
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def check_limit(estimates: Sequence[RunEstimate], max_hours: float, max_runs: int) -> str | None:
    """Why a sweep must not start, or None if it is within the limits.

    Args:
        estimates: The estimates of all runs.
        max_hours: Upper limit of the estimated total time.
        max_runs: Upper limit of the number of runs.

    Returns:
        A message naming the broken limit, or None.
    """
    if len(estimates) > max_runs:
        return f"{len(estimates)} runs, more than max_runs={max_runs}"
    unknown = [e.run for e in estimates if e.total is None]
    if unknown:
        return f"no stored timing for {', '.join(unknown)}, so the time limit cannot be checked"
    total = sum(e.total or 0.0 for e in estimates)
    if total > max_hours * 3600:
        return f"estimated {format_seconds(total)}, more than max_hours={max_hours:g}"
    return None
