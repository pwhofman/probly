"""Compare several methods of one run: metrics and a pairwise paired-bootstrap table.

Run from ``experiments/llm-probly``::

    uv run python -m cli compare-methods --run qwen0.5b/triviaqa_200 --methods msp,semantic_entropy,p_true_zeroshot
    uv run python -m cli compare-methods --run qwen1.5b/triviaqa_200_embedding          # every method of the run
    uv run python -m cli compare-methods --run qwen3b/triviaqa_200 --metric prr --out results/cmp.md

The first table has AUROC with its bootstrap interval, PRR, AURC, ECE (probability
methods only) and the number of failed questions. The second table compares every
pair on the same resampled questions: the cell in row A and column B is the
improvement of A over B with its 95 % interval, marked ``*`` when the interval
excludes 0. Failed questions are ranked most uncertain (``ranking_uncertainty``).
Any results folder works, also ``<run>_embedding`` and other semantic setups.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

from common.data import cache_path, folder_gen_tag, load_jsonl
from common.evaluate import bootstrap_auroc, ece, evaluate, paired_bootstrap, ranking_uncertainty
from common.io import RESULTS_ROOT, load_scores
from common.registry import REGISTRY
from common.summary import to_markdown
import numpy as np
import pandas as pd
from scripts.diff_methods import parse_run


def load_run(run: str, methods: list[str] | None, results_root: Path = RESULTS_ROOT) -> tuple[list[bool], dict]:
    """Read the labels and the method records of one run.

    Args:
        run: Results folder below ``results/``, e.g. ``qwen0.5b/triviaqa_200``.
        methods: Method names, or None for every method file of the run.
        results_root: The results folder.

    Returns:
        The correctness per question and the records by method name.

    Raises:
        ValueError: If a named method has no result file, or fewer than two methods are found.
    """
    model, dataset, n = parse_run(run)
    rows = load_jsonl(cache_path(model, n, dataset, gen_tag=folder_gen_tag(run)))
    ids = [row["id"] for row in rows]
    folder = results_root / run
    names = methods or sorted(p.stem for p in folder.glob("*.json") if not p.stem.endswith("_details"))
    missing = [name for name in names if not (folder / f"{name}.json").exists()]
    if missing:
        msg = f"no result file for {missing} in {folder}"
        raise ValueError(msg)
    records = {}
    for name in names:
        try:
            records[name] = load_scores(folder / f"{name}.json", expected_ids=ids)
        except ValueError as error:
            if methods:  # a method the user named must be valid
                raise
            print(f"skip {name}: {error}")
    if len(records) < 2:
        msg = f"need at least two methods to compare, found {sorted(records)}"
        raise ValueError(msg)
    return [bool(row["correct"]) for row in rows], records


def metrics_table(correct: list[bool], records: dict, n_boot: int = 1000) -> pd.DataFrame:
    """One row per method: AUROC with interval, PRR, AURC, ECE and failed questions, best AUROC first.

    Args:
        correct: Correctness per question.
        records: Method records by name.
        n_boot: Bootstrap resamples for the AUROC interval.

    Returns:
        The table.
    """
    table = []
    for name, record in records.items():
        ranked = ranking_uncertainty(record["uncertainty"], record["failed"])
        scores = evaluate(ranked, correct)
        low, high = bootstrap_auroc(ranked, correct, n_boot=n_boot)
        spec = REGISTRY.get(name)
        is_probability = record.get("probability", spec.probability if spec else False)
        table.append(
            {
                "method": name,
                "auroc": scores["auroc"],
                "ci_low": low,
                "ci_high": high,
                "prr": scores["prr"],
                "aurc": scores["aurc"],
                "ece": ece(record["uncertainty"], correct) if is_probability else float("nan"),
                "n_failed": int(np.sum(np.asarray(record["failed"], dtype=bool) | ~np.isfinite(record["uncertainty"]))),
            }
        )
    return pd.DataFrame(table).sort_values("auroc", ascending=False, ignore_index=True)


def pairwise_table(
    correct: list[bool], records: dict, order: list[str], metric: str = "auroc", n_boot: int = 1000
) -> pd.DataFrame:
    """Paired-bootstrap improvement of the row method over the column method for every pair.

    Args:
        correct: Correctness per question.
        records: Method records by name.
        order: Methods in the order of rows and columns.
        metric: ``auroc``, ``prr`` or ``aurc``.
        n_boot: Bootstrap resamples per pair.

    Returns:
        A square table of strings like ``+0.031 [+0.004, +0.058]*`` (``*``: interval excludes 0).
    """
    ranked = {name: ranking_uncertainty(r["uncertainty"], r["failed"]) for name, r in records.items()}
    cells = pd.DataFrame("", index=pd.Index(order, name="row vs column"), columns=pd.Index(order), dtype=object)
    for a, b in combinations(order, 2):
        result = paired_bootstrap(ranked[a], ranked[b], correct, metric=metric, n_boot=n_boot)
        mark = "" if result.verdict == "tie" else "*"
        cells.loc[a, b] = f"{result.diff:+.3f} [{result.ci_low:+.3f}, {result.ci_high:+.3f}]{mark}"
        cells.loc[b, a] = f"{-result.diff:+.3f} [{-result.ci_high:+.3f}, {-result.ci_low:+.3f}]{mark}"
    for name in order:
        cells.loc[name, name] = "-"
    return cells


def report(run: str, metrics: pd.DataFrame, pairs: pd.DataFrame, metric: str) -> str:
    """Both tables as Markdown, with a short legend."""
    shown = metrics.copy()
    shown["auroc"] = [
        f"{a:.3f} [{lo:.3f}, {hi:.3f}]"
        for a, lo, hi in zip(*map(shown.get, ("auroc", "ci_low", "ci_high")), strict=True)
    ]
    shown = shown.drop(columns=["ci_low", "ci_high"]).rename(columns={"auroc": "auroc [95 % CI]"})
    shown["ece"] = [f"{v:.3f}" if np.isfinite(v) else "" for v in shown["ece"]]
    return (
        f"## Methods on `{run}`\n\n{to_markdown(shown)}\n"
        f"## Pairwise {metric.upper()}: improvement of the row over the column\n\n"
        "Paired bootstrap on the same resampled questions, 95 % interval; `*` = the interval excludes 0.\n\n"
        f"{to_markdown(pairs.reset_index())}"
    )


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="results folder, e.g. qwen0.5b/triviaqa_200 or ..._embedding")
    parser.add_argument("--methods", help="comma-separated method names (default: every method of the run)")
    parser.add_argument("--metric", default="auroc", choices=["auroc", "prr", "aurc"], help="for the pairwise table")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", help="also write the Markdown to this file")
    args = parser.parse_args(argv)

    correct, records = load_run(args.run, args.methods.split(",") if args.methods else None)
    metrics = metrics_table(correct, records, n_boot=args.n_boot)
    pairs = pairwise_table(correct, records, list(metrics["method"]), metric=args.metric, n_boot=args.n_boot)
    text = report(args.run, metrics, pairs, args.metric)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
