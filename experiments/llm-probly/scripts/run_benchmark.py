"""Run the whole benchmark chain for one config (one run, or every run of a sweep).

Run from ``experiments/llm-probly``::

    uv run python -m scripts.run_benchmark --config configs/qwen0.5b_triviaqa_5.yaml

Steps, in order. Each step is skipped if its output file already exists
(use ``--force`` to recompute the method results):

1. generate  -> data/<model>/<dataset>_<n>.jsonl + .meta.json  (scripts/generate.py)
2. label     -> adds "correct" to that file           (scripts/label.py)
3. methods   -> results/<model>/<dataset>/<method>.json, one per method in common/registry.py
   SE / DSE read and update the NLI cache data/<model>/<dataset>_<n>.nli.<tag>.npz,
   so a second run does no NLI work; changed answers or another NLI setup are recomputed.
4. evaluate  -> AUROC, AURC, bootstrap interval per method (common/summary.py)
5. table     -> results/<model>/<dataset>/summary.md (with family, access and cost from the registry)

A config with value lists describes several runs (``common/config.py``); they run one after the
other and share the caches they have in common. Before any work the runner prints a time estimate
(``common/estimate.py``) and stops if it is above ``max_hours`` or the sweep has more than
``max_runs`` runs; ``--no-limit`` starts anyway. ``python -m cli plan`` shows the same without running.

``--semantic-backend embedding`` runs the NLI-based methods (``uses_nli`` in the registry)
with sentence embeddings instead of NLI: it sets ``backend="embedding"`` in the NLI settings, so the
matrices go to their own cache (``.nli.embedding-<model>@<threshold>.npz``) and the results to
``results/<model>/<dataset>_<n>_embedding/``; the NLI cache and results stay untouched.

See CONTRACT.md for the plugin interface. ``python -m cli run`` calls this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import TYPE_CHECKING

from common.config import (
    expand,
    gen_tag,
    generation_overrides,
    generation_settings,
    read_config,
    run_name as config_run_name,
)
from common.data import DEFAULT_SEED, cache_path, load_jsonl
from common.estimate import check_limit, estimate_runs, format_seconds
from common.io import RESULTS_ROOT, save_scores
from common.nli_matrix import (
    BACKENDS,
    count_cached_questions,
    nli_cache_path,
    set_nli_cache_file,
    set_nli_settings,
)
from common.registry import REGISTRY, MethodSpec, check_registry, score_function
from common.summary import summary_table, to_markdown
import pandas as pd

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

ROOT = Path(__file__).resolve().parent.parent  # experiments/llm-probly


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the runner's options to a parser (used here and by ``cli.py``)."""
    parser.add_argument("--config", required=True, help="path to a YAML file in configs/")
    parser.add_argument("--methods", help="comma-separated method names; overrides the config")
    parser.add_argument(
        "--skip-model-methods", action="store_true", help="skip methods with needs_model=True in the registry"
    )
    parser.add_argument("--force", action="store_true", help="recompute method results even if they exist")
    parser.add_argument("--max-hours", type=float, help="estimated-time limit (overrides max_hours)")
    parser.add_argument("--max-runs", type=int, help="run-count limit (overrides max_runs)")
    parser.add_argument("--no-limit", action="store_true", help="start even if the estimate is over a limit or unknown")
    parser.add_argument(
        "--semantic-backend",
        choices=BACKENDS,
        help="how the semantic methods compare answers (overrides the config's semantic_backend); "
        "'embedding' writes to <run>_embedding/",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    return parser.parse_args(argv)


def load_config(path: str) -> dict:
    """Read a config that describes one run, with defaults for every optional key (``common/config.py``).

    Raises:
        ValueError: If the config describes more than one run (a sweep), or a key is wrong.
    """
    runs = expand(read_config(path))
    if len(runs) > 1:
        msg = f"{path} describes {len(runs)} runs; load_config reads one run (load_runs expands a sweep)"
        raise ValueError(msg)
    return runs[0]


def shown(path: Path) -> str:
    """Path relative to experiments/llm-probly when it is inside, for shorter log lines."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run_script(module: str, *args: str) -> None:
    """Run one of the existing scripts, e.g. scripts.generate, as its own process."""
    command = [sys.executable, "-m", module, *args]
    print("   $", " ".join(command[1:]))
    subprocess.run(command, cwd=ROOT, check=True)  # noqa: S603 - fixed module names; check=True stops on failure


# ----- steps 1 and 2: data -------------------------------------------------


def generation_flags(config: dict) -> list[str]:
    """Command-line flags of scripts.generate for the config's generation settings and seed."""
    flags = ["--seed", str(config.get("seed", DEFAULT_SEED))]
    for key, value in generation_overrides(config).items():
        flags += [f"--{key.replace('_', '-')}", str(value)]
    return flags


def prepare_data(config: dict) -> list[dict]:
    """Make sure the cache file exists and is labelled, then return its rows.

    A config with non-default generation settings uses its own cache file
    (``<dataset>_<n>_gen-<tag>.jsonl``), so it never reuses the default answers.
    """
    model, dataset, n = config["model"], config["dataset"], config["n"]
    tag = gen_tag(config)
    path = cache_path(model, n, dataset, gen_tag=tag)

    if path.exists():
        print(f"1. generate: skip, {shown(path)} exists")
    else:
        print("1. generate")
        run_script(
            "scripts.generate",
            *("--model", model, "--dataset", dataset, "--n", str(n)),
            *("--precision", config["precision"], "--device", config["device"]),
            *generation_flags(config),
        )

    rows = load_jsonl(path)
    if all("correct" in row for row in rows):
        print("2. label:    skip, already labelled")
    else:
        print("2. label")
        tag_flags = ("--gen-tag", tag) if tag else ()
        run_script(
            "scripts.label",
            "--model",
            model,
            "--dataset",
            dataset,
            "--n",
            str(n),
            "--seed",
            str(config.get("seed", DEFAULT_SEED)),
            *tag_flags,
        )
        rows = load_jsonl(path)
    return rows


def check_cache_generation(config: dict, meta_settings: dict, name: str) -> None:
    """Stop if the cache was generated with other generation settings than the config resolves to.

    Caches older than v3 do not record their generation settings; they are not checked here
    (``cli support`` marks them for rescoring).

    Raises:
        ValueError: If the recorded settings differ.
    """
    recorded = meta_settings.get("generation_params")
    if recorded is None:
        return
    wanted = generation_settings(config)[0].as_dict()
    changed = {key: (recorded.get(key), value) for key, value in wanted.items() if recorded.get(key) != value}
    if changed:
        msg = (
            f"{name} was generated with other settings (cache, config): {changed}. "
            "Delete the cache or change the config."
        )
        raise ValueError(msg)


def cache_precision(config: dict) -> str:
    """Read the precision the cache was made with and check it matches the config.

    We found that precision changes the answers (bfloat16 -> float32 changed
    9 of 50 answers on 0.5B), so a cache made with another precision than the
    config asks for must not be used silently.
    """
    meta_path = cache_path(
        config["model"], config["n"], config["dataset"], suffix=".meta.json", gen_tag=gen_tag(config)
    )
    if not meta_path.exists():
        print(f"   note: no {meta_path.name} (cache made before cache v2), precision unknown")
        return "unknown"
    meta_settings = json.loads(meta_path.read_text())["settings"]
    check_cache_generation(config, meta_settings, meta_path.name)
    used = meta_settings["precision"]
    if used != config["precision"]:
        msg = (
            f"{meta_path.name} says the cache was made with {used}, but the config asks for "
            f"{config['precision']}. Change the config, or delete the cache to regenerate it."
        )
        raise ValueError(
            msg,
        )
    return used


# ----- step 3: methods -----------------------------------------------------


def find_methods() -> dict[str, MethodSpec]:
    """Return every registered method, after checking the registry against methods/."""
    problems = check_registry()
    if problems:
        msg = "common/registry.py and methods/ disagree:\n  " + "\n  ".join(problems)
        raise ValueError(msg)
    return dict(REGISTRY)


def choose_methods(methods: dict[str, MethodSpec], config: dict, args: argparse.Namespace) -> dict[str, MethodSpec]:
    """Keep only the methods this run should use."""
    wanted = args.methods.split(",") if args.methods else config["methods"]
    if wanted == "all":  # opt-in methods (many extra generations) run only when named
        methods = {name: spec for name, spec in methods.items() if not spec.opt_in}
    else:
        unknown = [name for name in wanted if name not in methods]
        if unknown:
            msg = f"unknown methods {unknown}; available: {sorted(methods)}"
            raise ValueError(msg)
        methods = {name: methods[name] for name in wanted}
    if args.skip_model_methods:
        methods = {name: spec for name, spec in methods.items() if not spec.needs_model}
    return methods


def load_llm(config: dict) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load the LLM once for all plugins that need it."""
    # Imported here, not at the top: torch and transformers are slow to import
    # and not needed when no plugin uses the model.
    from scripts.generate import MODELS, PRECISIONS as TORCH_DTYPES  # noqa: PLC0415

    from probly.representer.sampler.huggingface import load_model  # noqa: PLC0415

    # Same precision as the cache, so methods see the model that wrote the answers.
    model, tok = load_model(MODELS[config["model"]], model_kwargs={"dtype": TORCH_DTYPES[config["precision"]]})
    model = model.to(config["device"])
    model.eval()
    return model, tok


def run_methods(methods: dict[str, MethodSpec], rows: list[dict], config: dict, run: str, force: bool) -> None:
    """Call score() for every method and save its record."""
    ids = [row["id"] for row in rows]
    todo = {name: s for name, s in methods.items() if force or not (RESULTS_ROOT / run / f"{name}.json").exists()}
    for name in methods:
        if name not in todo:
            print(f"3. {name}: skip, result exists")
    if not todo:
        return

    model = tok = None
    if any(spec.needs_model for spec in todo.values()):
        print("   loading the model ...")
        model, tok = load_llm(config)

    for name, spec in todo.items():
        print(f"3. {name}")
        start = time.time()
        score = score_function(name)
        record = score(rows, model, tok) if spec.needs_model else score(rows)
        path = save_scores(record, run=run, expected_ids=ids)  # validates against the contract
        print(f"   saved {shown(path)} ({time.time() - start:.1f} s)")


# ----- steps 4 and 5: evaluate and table -------------------------------------


def add_registry_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Add family, access and cost from the registry after the method column.

    Every method with a result file gets its family, also when this run skipped
    it (e.g. ``--skip-model-methods``). Result files of unregistered week-1
    methods get empty cells.
    """
    specs = [REGISTRY.get(m) for m in table["method"]]
    table = table.copy()
    table.insert(1, "family", pd.Series([s.family if s else "" for s in specs], index=table.index))
    table.insert(2, "access", pd.Series([s.access if s else "" for s in specs], index=table.index))
    # cost as text, so the Markdown table shows "11" and not "11.000"
    table.insert(3, "cost", pd.Series([f"{s.cost:g}" if s else "" for s in specs], index=table.index))
    return table


def make_table(rows: list[dict], methods: dict[str, MethodSpec], run: str, precision: str) -> None:
    """Evaluate every method of this run and write the summary table."""
    print("4. evaluate")
    table = add_registry_columns(summary_table(rows, run=run, methods=tuple(methods), results_root=RESULTS_ROOT))

    out = RESULTS_ROOT / run / "summary.md"
    header = f"Run `{run}`, {len(rows)} questions, precision {precision}\n\n"
    out.write_text(header + to_markdown(table))
    print(f"5. table:    {shown(out)}\n")
    print(f"precision: {precision}")
    print(table.to_string(index=False))


def load_runs(args: argparse.Namespace) -> list[tuple[dict, dict[str, MethodSpec]]]:
    """Expand the config into its runs and choose each run's methods.

    ``--semantic-backend`` replaces the config's ``semantic_backend`` before the expansion.

    Args:
        args: The parsed options (``config``, ``methods``, ``skip_model_methods``, ``semantic_backend``).

    Returns:
        Pairs of (run config, methods of that run), in the order the runs are done.
    """
    raw = read_config(args.config)
    if getattr(args, "semantic_backend", None):  # the command line wins over the config
        raw["semantic_backend"] = args.semantic_backend
    registry = find_methods()
    runs = []
    for config in expand(raw):
        methods = choose_methods(registry, config, args)
        if config["semantic_backend"] != "nli":  # only the methods that compare answers change with the backend
            methods = {name: spec for name, spec in methods.items() if spec.uses_nli}
        runs.append((config, methods))
    return runs


def limit_problem(runs: list[tuple[dict, dict[str, MethodSpec]]], args: argparse.Namespace) -> str | None:
    """Print the time estimate of all runs and return why they must not start (None if they may).

    The limits come from the config (``max_hours``, ``max_runs``); ``--max-hours`` and
    ``--max-runs`` override them.

    Args:
        runs: The runs from :func:`load_runs`.
        args: The parsed options.

    Returns:
        The broken limit, or None.
    """
    estimates = estimate_runs(runs, force=getattr(args, "force", False))
    first = runs[0][0]
    max_hours = getattr(args, "max_hours", None) or first["max_hours"]
    max_runs = getattr(args, "max_runs", None) or first["max_runs"]
    total = None if any(e.total is None for e in estimates) else sum(e.total or 0.0 for e in estimates)
    print(f"estimate: {len(runs)} run(s), {format_seconds(total)} (limits: {max_hours:g} h, {max_runs} runs)")
    for estimate in estimates:
        if estimate.total is None:
            print(f"   {estimate.run}: " + "; ".join(n for n in estimate.notes if "no timing" in n))
    return check_limit(estimates, max_hours, max_runs)


def run_one(config: dict, methods: dict[str, MethodSpec], args: argparse.Namespace) -> None:
    """Run all steps for one run of the config."""
    run_name = config_run_name(config)  # results/<run>/
    print(f"run: {run_name}")

    rows = prepare_data(config)
    precision = cache_precision(config)
    nli = set_nli_settings(
        config["nli_model"],
        use_question=config["nli_use_question"],
        backend=config["semantic_backend"],
        threshold=config["embedding_threshold"],
        embedding_model=config["embedding_model"],
    )
    nli_file = nli_cache_path(cache_path(config["model"], config["n"], config["dataset"], gen_tag=gen_tag(config)), nli)
    cached = count_cached_questions(nli_file, nli, rows)
    print(f"NLI for the semantic methods: {nli.tag}, cache {shown(nli_file)} ({cached}/{len(rows)} questions cached)")
    set_nli_cache_file(nli_file)
    try:
        run_methods(methods, rows, config, run_name, args.force)
    finally:
        set_nli_cache_file(None)
    make_table(rows, methods, run_name, precision)


def run(args: argparse.Namespace) -> None:
    """Run every run of the config, after checking the time and run limits."""
    runs = load_runs(args)
    problem = limit_problem(runs, args)
    if problem and not getattr(args, "no_limit", False):
        msg = (
            f"not started: {problem}. Raise the limit in the config or with --max-hours/--max-runs, or pass --no-limit."
        )
        raise SystemExit(msg)
    for i, (config, methods) in enumerate(runs, start=1):
        if len(runs) > 1:
            print(f"\n=== run {i}/{len(runs)} ===")
        run_one(config, methods, args)


def main() -> None:
    """Command line entry point."""
    run(parse_args())


if __name__ == "__main__":
    main()
