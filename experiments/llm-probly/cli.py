"""One command line entry point for the LLM-probly benchmark.

Run from ``experiments/llm-probly``::

    uv run python -m cli run --config configs/qwen0.5b_triviaqa_200.yaml   # whole chain for one config
    uv run python -m cli plan --config configs/qwen0.5b_triviaqa_200.yaml  # the runs a config describes
    uv run python -m cli methods                                            # the method registry
    uv run python -m cli methods --access text_only --max-cost 11           # what an API-only user can run
    uv run python -m cli generate --model qwen0.5b --n 1000                 # one step on its own
    uv run python -m cli label --model qwen0.5b --n 1000
    uv run python -m cli compare --dataset triviaqa --n 200                 # methods x models table
    uv run python -m cli plot --dataset triviaqa --n 200
    uv run python -m cli check-prefix --model qwen0.5b --small 200 --large 1000
    uv run python -m cli diff --run qwen0.5b/triviaqa_1000 likelihood_mean msp   # is A better than B?
    uv run python -m cli report                                                   # results/report.md + .html

``uv run python -m cli <command> --help`` shows the options of each command.
The step commands forward their options unchanged to the scripts in
``scripts/``, so they behave exactly like ``python -m scripts.<name>``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from common.registry import ACCESS_LEVELS, FAMILIES, REGISTRY, candidates

# command -> module whose main() reads sys.argv; imported only when used, because
# generate and label import torch and transformers.
STEP_COMMANDS = {
    "generate": "scripts.generate",
    "label": "scripts.label",
    "compare": "scripts.compare_models",
    "plot": "scripts.plot_results",
    "check-prefix": "scripts.check_prefix",
    "diff": "scripts.diff_methods",
    "report": "scripts.report",
}


def methods_command(args: argparse.Namespace) -> None:
    """Print the registered methods, cheapest first, optionally filtered."""
    specs = candidates(access=args.access, max_cost=args.max_cost, family=args.family)
    if args.json:
        print(json.dumps([spec.to_dict() for spec in specs], indent=2))
        return
    header = f"{'method':<28}{'family':<11}{'access':<11}{'cost':>6}  {'model':<6}{'nli':<5}note"
    print(header)
    print("-" * len(header))
    for spec in specs:
        model = "yes" if spec.needs_model else ""
        nli = "yes" if spec.uses_nli else ""
        print(f"{spec.name:<28}{spec.family:<11}{spec.access:<11}{spec.cost:>6g}  {model:<6}{nli:<5}{spec.note}")


def plan_command(args: argparse.Namespace) -> None:
    """Print the runs a config describes (one per combination of its value lists) without running them."""
    from common.config import expand, read_config, run_name, swept_keys  # noqa: PLC0415 - imports torch
    from common.data import cache_path  # noqa: PLC0415
    from scripts.generate import MODELS  # noqa: PLC0415

    raw = read_config(args.config)
    try:
        runs = expand(raw)
    except (TypeError, ValueError) as error:
        msg = f"{args.config}: {error}"
        raise SystemExit(msg) from error
    unknown_models = sorted({run["model"] for run in runs} - set(MODELS))
    if unknown_models:
        msg = f"{args.config}: unknown models {unknown_models}; known: {sorted(MODELS)}"
        raise SystemExit(msg)
    unknown = sorted({m for run in runs if run["methods"] != "all" for m in run["methods"]} - set(REGISTRY))
    if unknown:
        msg = f"{args.config}: unknown methods {unknown}; see `python -m cli methods`"
        raise SystemExit(msg)

    swept = swept_keys(raw)
    caches = {(run["model"], run["dataset"], run["n"]) for run in runs}
    new = sorted(key for key in caches if not cache_path(key[0], key[2], key[1]).exists())
    print(f"{args.config}: {len(runs)} run(s)" + (f", sweep over {', '.join(swept)}" if swept else ""))
    print(f"generation caches: {len(caches)} needed, {len(caches) - len(new)} exist, {len(new)} to generate\n")

    columns = ["#", "results folder", *swept, "cache"]
    rows = [
        [
            str(i),
            f"results/{run_name(run)}/",
            *(str(run[key]) for key in swept),
            "new" if (run["model"], run["dataset"], run["n"]) in new else "exists",
        ]
        for i, run in enumerate(runs, start=1)
    ]
    widths = [max(len(row[j]) for row in [columns, *rows]) for j in range(len(columns))]
    for row in [columns, ["-" * w for w in widths], *rows]:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())

    first = runs[0]
    print("\nsettings of every run:" if not swept else "\nsettings shared by all runs:")
    for key, value in first.items():
        if key not in swept:
            print(f"  {key}: {value}")


def build_parser() -> argparse.ArgumentParser:
    """Parser with one subcommand per action."""
    from scripts import run_benchmark  # noqa: PLC0415 - keeps `cli methods` free of pandas/yaml

    parser = argparse.ArgumentParser(
        prog="python -m cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="generate -> label -> methods -> evaluate -> table for one config")
    run_benchmark.add_arguments(run)
    run.set_defaults(handler=run_benchmark.run)

    plan = sub.add_parser("plan", help="list the runs a config describes, without running anything")
    plan.add_argument("--config", required=True, help="path to a YAML file in configs/")
    plan.set_defaults(handler=plan_command)

    methods = sub.add_parser("methods", help="list the method registry (family, access, cost)")
    methods.add_argument("--access", default="white_box", choices=ACCESS_LEVELS, help="model access you have")
    methods.add_argument("--max-cost", type=float, default=float("inf"), help="generation passes per question")
    methods.add_argument("--family", choices=FAMILIES)
    methods.add_argument("--json", action="store_true", help="print JSON instead of a table")
    methods.set_defaults(handler=methods_command)

    for name, module in STEP_COMMANDS.items():
        sub.add_parser(name, help=f"same as python -m {module}", add_help=False)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatch to the chosen command."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in STEP_COMMANDS:
        module = importlib.import_module(STEP_COMMANDS[argv[0]])
        sys.argv = [f"python -m cli {argv[0]}", *argv[1:]]  # the step scripts parse sys.argv
        module.main()
        return
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
