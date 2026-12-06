"""Step 4 of the selector: choose one method per model and explain why.

The rule, applied on the calibration part only:

1. Keep the candidates the user can run: access level and cost budget.
2. Find the method with the highest AUROC (the "best").
3. For every other method, compute the AUROC difference to the best on each
   bootstrap resample (paired: both methods are scored on the same questions).
   A method is "tied with the best" if the 95 % interval of that difference
   contains 0, i.e. the data cannot tell it apart from the best.
4. Among the best and the tied methods, choose the cheapest. Equal cost: higher AUROC.

The paired test replaces "the two AUROC intervals overlap": separate intervals
overlap even when one method is clearly better (on qwen3b, msp's interval touches
p_true_zeroshot's despite a 0.145 AUROC gap), so overlap would pick msp there.

Run from ``experiments/llm-probly``::

    uv run python -m selector.select                 # all models, print the choice
    uv run python -m selector.select --save          # also calibrate and write profiles/<model>.json
    uv run python -m selector.select --access text_only --max-cost 5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import json
from typing import TYPE_CHECKING, Literal, get_args

from common.evaluate import auroc
from common.io import RESULTS_ROOT
from common.registry import ACCESS_LEVELS, REGISTRY, combined_cost
import numpy as np
import pandas as pd

from selector.calibrate import calibrate_profile, calibrate_scores
from selector.profile import (
    BUDGET_TIERS,
    STACK,
    MethodChoice,
    Metrics,
    Profile,
    TierChoice,
    save_profile,
    stack_uncertainty,
)
from selector.rank import DEFAULT_ALPHA, DEFAULT_N_BOOT, bootstrap_indices, rank_methods
from selector.split import DEFAULT_CALIBRATION_SIZE, DEFAULT_SEED, Split, make_split, subset
from selector.table import load_score_table

if TYPE_CHECKING:
    from selector.combine import StackReport
    from selector.table import ScoreTable

# Family, access level and cost of every method come from the method registry (common/registry.py).
DEFAULT_REGISTRY: dict[str, dict] = {name: spec.to_dict() for name, spec in REGISTRY.items()}

# What each access level allows, from the registry's order (text_only < logprobs < white_box):
# a white-box model can run everything, an API without logprobs only text methods.
# Methods that failed on more than this share of all questions in the run are not candidates:
# a failed question gets a placeholder score (uncertainty 1.0, see CONTRACT.md), not a real one.
# Failing does not depend on correctness, so using all questions leaks no labels.
DEFAULT_MAX_FAILED = 0.05

# How cost enters the choice (see select_method):
# aware: cheapest method tied with the best; budget: the same, only methods within max_cost;
# ignore: the method with the highest calibration AUROC.
CostMode = Literal["aware", "budget", "ignore"]
COST_MODES: tuple[str, ...] = get_args(CostMode)

# Quality guard: a method can only be chosen if the lower end of its AUROC interval is above
# this value, i.e. it is better than random (dummy_random). Without it, the wide intervals of
# 100 calibration questions let a weak cheap method count as tied with the best.
DEFAULT_MIN_AUROC_LOW = 0.5


class NoMethodBeatsRandomError(ValueError):
    """No candidate passes the quality guard: no method is better than random for this model.

    A ``ValueError``, so existing callers keep working; the CLIs catch it, print one line
    and go on with the next model.
    """


ALLOWED_ACCESS = {level: set(ACCESS_LEVELS[: i + 1]) for i, level in enumerate(ACCESS_LEVELS)}


@dataclass
class Selection:
    """The selector's choice for one model, with everything needed to explain it.

    Attributes:
        model: Short model name.
        chosen: The selected method.
        best: The method with the highest calibration AUROC among the candidates.
        tied: Methods whose AUROC difference to the best has a 95 % interval containing 0.
        differences: Per compared method: AUROC difference to the best and its interval
            (``diff``, ``low``, ``high``; negative = worse than the best).
        ranking: Step 3's table for the candidates (AUROC, PRR and intervals).
        excluded: Methods that were not candidates, with the reason.
        reason: One sentence for the demo and the profile.
        cost_mode: How cost entered the choice, one of ``COST_MODES``.
        below_guard: Methods whose AUROC interval does not stay above ``min_auroc_low``;
            they are ranked and compared but never chosen.
    """

    model: str
    chosen: str
    best: str
    tied: list[str]
    differences: dict[str, dict[str, float]]
    ranking: pd.DataFrame
    excluded: dict[str, str] = field(default_factory=dict)
    reason: str = ""
    cost_mode: str = "aware"
    below_guard: list[str] = field(default_factory=list)


def filter_candidates(
    methods: list[str],
    registry: dict[str, dict],
    access: str = "white_box",
    max_cost: float | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Split the methods into candidates and excluded ones (with the reason).

    Args:
        methods: Methods that have scores for this model.
        registry: Family, access level and cost per method.
        access: What the user has: ``white_box``, ``logprobs`` or ``text_only``.
        max_cost: Highest cost per question the user accepts; ``None`` = no limit.

    Returns:
        The candidate names and a dict of excluded names with their reason.
    """
    if access not in ALLOWED_ACCESS:
        msg = f"access must be one of {list(ALLOWED_ACCESS)}, got {access!r}"
        raise ValueError(msg)
    candidates, excluded = [], {}
    for method in methods:
        entry = registry.get(method)
        if entry is None:
            excluded[method] = "not in the registry (no access level / cost)"
        elif entry["access"] not in ALLOWED_ACCESS[access]:
            excluded[method] = f"needs {entry['access']} access"
        elif max_cost is not None and entry["cost"] > max_cost:
            excluded[method] = f"cost {entry['cost']:g} > budget {max_cost:g}"
        else:
            candidates.append(method)
    return candidates, excluded


def paired_differences(
    table: ScoreTable,
    best: str,
    others: list[str],
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, float]]:
    """AUROC of each other method minus the best's, with a paired bootstrap interval.

    Args:
        table: Scores and labels (the calibration part).
        best: The method to compare against.
        others: Methods to compare.
        n_boot: Number of bootstrap resamples (the same ones as in step 3).
        alpha: 1 - confidence level of the intervals.
        seed: Random seed for the resamples.

    Returns:
        Per method: ``diff`` (point estimate), ``low`` and ``high`` (interval bounds).
    """
    correct = table.correct.to_numpy(dtype=bool)
    resamples = bootstrap_indices(correct, n_boot, seed)
    u_best = table.scores[best].to_numpy(dtype=float)
    boot_best = np.array([auroc(u_best[idx], correct[idx]) for idx in resamples])
    result = {}
    for method in others:
        u = table.scores[method].to_numpy(dtype=float)
        boot = np.array([auroc(u[idx], correct[idx]) for idx in resamples]) - boot_best
        low, high = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        result[method] = {
            "diff": auroc(u, correct) - auroc(u_best, correct),
            "low": float(low),
            "high": float(high),
        }
    return result


def select_method(
    table: ScoreTable,
    registry: dict[str, dict] | None = None,
    access: str = "white_box",
    max_cost: float | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    max_failed: float = DEFAULT_MAX_FAILED,
    cost_mode: str = "aware",
    min_auroc_low: float = DEFAULT_MIN_AUROC_LOW,
) -> Selection:
    """Choose the cheapest method that is statistically tied with the best one.

    ``cost_mode`` changes the last step: ``aware`` (default) takes the cheapest of the
    best and its ties; ``budget`` does the same but requires ``max_cost``; ``ignore``
    takes the best. In every mode, only methods whose AUROC interval lies above
    ``min_auroc_low`` can be chosen.

    Args:
        table: Scores and labels of the calibration part (steps 1 and 2).
        registry: Family, access level and cost per method. Defaults to ``DEFAULT_REGISTRY``
            (from ``common/registry.py``).
        access: What the user has: ``white_box``, ``logprobs`` or ``text_only``.
        max_cost: Highest accepted cost per question; ``None`` = no limit.
        n_boot: Number of bootstrap resamples.
        seed: Random seed for the resamples.
        max_failed: Methods with a larger share of failed questions are excluded.
        cost_mode: ``aware``, ``budget`` or ``ignore`` (see above).
        min_auroc_low: Quality guard; a method is chosen only if its ``auroc_low`` is above it.

    Returns:
        The selection with its reason.

    Raises:
        ValueError: If ``cost_mode`` is unknown, ``budget`` has no ``max_cost``, no method is
            left after filtering, or no method passes the quality guard
            (``NoMethodBeatsRandomError``, a ``ValueError``).
    """
    if cost_mode not in COST_MODES:
        msg = f"cost_mode must be one of {COST_MODES}, got {cost_mode!r}"
        raise ValueError(msg)
    if cost_mode == "budget" and max_cost is None:
        msg = "cost_mode 'budget' needs max_cost"
        raise ValueError(msg)
    registry = DEFAULT_REGISTRY if registry is None else registry
    candidates, excluded = filter_candidates(table.methods, registry, access, max_cost)
    if "failed_fraction" in table.info.columns:
        for method in list(candidates):
            failed = float(table.info.loc[method, "failed_fraction"]) if method in table.info.index else 0.0
            if failed > max_failed:
                candidates.remove(method)
                excluded[method] = f"failed on {failed:.0%} of the questions (placeholder scores)"
    if not candidates:
        msg = f"{table.model}: no candidate method left (access {access}, budget {max_cost}); excluded: {excluded}"
        raise ValueError(msg)

    ranking = rank_methods(replace(table, scores=table.scores[candidates]), n_boot=n_boot, seed=seed)
    best = str(ranking.index[0])
    others = [m for m in ranking.index if m != best]
    differences = paired_differences(table, best, others, n_boot=n_boot, seed=seed)
    tied = [m for m in others if differences[m]["high"] >= 0]
    below_guard = [str(m) for m in ranking.index if ranking.loc[m, "auroc_low"] <= min_auroc_low]

    # Pool: the best and its ties that pass the quality guard ("ignore": the best only).
    pool = [m for m in ([best] if cost_mode == "ignore" else [best, *tied]) if m not in below_guard]
    if not pool:
        msg = (
            f"{table.model}: no method is better than random (AUROC interval above {min_auroc_low}); "
            f"best is {best} with interval low {ranking.loc[best, 'auroc_low']:.3f}"
        )
        raise NoMethodBeatsRandomError(msg)
    # Cheapest in the pool; equal cost -> higher AUROC; equal AUROC -> name (stable).
    chosen = min(pool, key=lambda m: (registry[m]["cost"], -ranking.loc[m, "auroc"], m))

    selection = Selection(
        model=table.model,
        chosen=chosen,
        best=best,
        tied=tied,
        differences=differences,
        ranking=ranking,
        excluded=excluded,
        cost_mode=cost_mode,
        below_guard=below_guard,
    )
    selection.reason = explain(selection, registry)
    return selection


def explain(selection: Selection, registry: dict[str, dict]) -> str:
    """One sentence on why the chosen method was selected."""
    chosen, best = selection.chosen, selection.best
    a = selection.ranking.loc[chosen, "auroc"]
    if selection.cost_mode == "ignore":
        return f"{chosen} has the highest AUROC ({a:.3f}); cost is ignored."
    if chosen == best:
        if not selection.tied:
            return f"{chosen} has the highest AUROC ({a:.3f}) and every other method is significantly worse."
        cheaper = [m for m in selection.tied if registry[m]["cost"] < registry[best]["cost"]]
        if not cheaper:
            return f"{chosen} has the highest AUROC ({a:.3f}); the tied methods are not cheaper."
        return f"{chosen} has the highest AUROC ({a:.3f})."
    d = selection.differences[chosen]
    ratio = registry[best]["cost"] / registry[chosen]["cost"]
    return (
        f"{chosen} (AUROC {a:.3f}) is not significantly worse than the best, {best} "
        f"(difference {d['diff']:+.3f}, 95 % interval [{d['low']:+.3f}, {d['high']:+.3f}]), "
        f"and costs {ratio:.3g}x less."
    )


def to_metrics(row: pd.Series) -> Metrics:
    """Turn one row of step 3's ranking into the profile's Metrics."""
    return Metrics(**{key: round(float(row[key]), 4) for key in Metrics.__dataclass_fields__})


def support_of(model: str, run: str, methods: list[str]) -> tuple[int, int]:
    """Support level and ceiling of a method (one name) or a stack (its members) on a run.

    A stack is only as supported as its weakest member, so it gets the lowest level and the
    lowest ceiling of its members (``common.support.pair_support``).

    Args:
        model: Short model name.
        run: Results folder, e.g. ``triviaqa_200``.
        methods: The method, or the members of a stack.

    Returns:
        ``(level, ceiling)``, both in 0-3.
    """
    from common.support import pair_support  # noqa: PLC0415 - reads results and validation records

    pairs = [pair_support(model, run, method) for method in methods]
    return min(p.level for p in pairs), min(p.ceiling for p in pairs)


def build_profile(
    selection: Selection,
    table: ScoreTable,
    split: Split,
    registry: dict[str, dict] | None = None,
    dataset: str = "triviaqa",
    model_id: str | None = None,
    n_boot: int = DEFAULT_N_BOOT,
) -> Profile:
    """Turn a selection into the per-model profile, with the chosen method's metrics on both parts.

    The calibration map is filled afterwards by ``selector.calibrate.calibrate_profile``.

    Args:
        selection: Result of ``select_method``.
        table: The full table of the model (both parts), for the run size.
        split: The split the selection was made on.
        registry: The registry the selection used.
        dataset: Dataset name.
        model_id: Hugging Face id of the model. Read from the chosen method's result file when ``None``.
        n_boot: Bootstrap resamples for the held-out intervals.

    Returns:
        A profile ready for ``save_profile``.
    """
    registry = DEFAULT_REGISTRY if registry is None else registry
    entry = registry[selection.chosen]
    held_out = subset(table, split.held_out)
    held_out_ranking = rank_methods(
        replace(held_out, scores=held_out.scores[[selection.chosen]]), n_boot=n_boot, seed=split.seed
    )
    if model_id is None:
        result_file = RESULTS_ROOT / table.model / table.run / f"{selection.chosen}.json"
        model_id = json.loads(result_file.read_text())["model"]
    level, ceiling = support_of(table.model, table.run, [selection.chosen])
    return Profile(
        model=table.model,
        model_id=model_id,
        dataset=dataset,
        n_questions=len(table.correct),
        split_seed=split.seed,
        calibration_size=len(split.calibration),
        method=MethodChoice(
            name=selection.chosen,
            family=entry["family"],
            access=entry["access"],
            cost=float(entry["cost"]),
            probability=bool(table.info.loc[selection.chosen, "probability"]),
            support_level=level,
            support_ceiling=ceiling,
        ),
        reason=selection.reason,
        calibration_metrics=to_metrics(selection.ranking.loc[selection.chosen]),
        held_out_metrics=to_metrics(held_out_ranking.loc[selection.chosen]),
        candidates={str(m): to_metrics(row) for m, row in selection.ranking.iterrows()},
    )


def consider_stack(
    selection: Selection,
    calibration: ScoreTable,
    held_out: ScoreTable,
    max_cost: float | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> tuple[StackReport | None, str]:
    """Decide whether the stack of all candidates replaces the chosen single method.

    The stack is chosen only if its held-out AUROC improvement over the best single method
    has a 95 % interval above 0, and its combined cost (shared samples and NLI counted once,
    ``common.registry.combined_cost``) fits the budget.

    The members are the candidates above the quality guard (``dummy_random`` and the
    methods not better than random are left out), so the stack is cleaner and cheaper.

    Args:
        selection: The single-method selection on the calibration part.
        calibration: The calibration part (the stack is fitted here).
        held_out: The held-out part (the comparison is made here).
        max_cost: Budget per question; ``None`` = no limit.
        n_boot: Bootstrap resamples for the held-out interval.
        seed: Random seed.

    Returns:
        The stack report if the stack is chosen, else ``None``; and one sentence on why.
    """
    from selector.combine import compare_stack  # noqa: PLC0415 - selector.combine imports this module

    # Members: the candidates that pass the quality guard; dummy_random never adds signal.
    members = [str(m) for m in selection.ranking.index if m not in selection.below_guard and m != "dummy_random"]
    if len(members) < 2:
        return None, "stack not considered: fewer than two candidate methods"
    cost = combined_cost(members).total
    if max_cost is not None and cost > max_cost:
        return None, f"stack not considered: its cost {cost:g} is above the budget {max_cost:g}"
    report = compare_stack(
        replace(calibration, scores=calibration.scores[members]),
        replace(held_out, scores=held_out.scores[members]),
        n_boot=n_boot,
        seed=seed,
    )
    d = report.held_out_difference
    summary = (
        f"stack of {len(members)} methods vs {report.best}: held-out AUROC "
        f"{report.held_out_stack_auroc:.3f} vs {report.held_out_best_auroc:.3f} "
        f"(difference {d['diff']:+.3f}, 95 % interval [{d['low']:+.3f}, {d['high']:+.3f}]), cost {cost:g}"
    )
    if d["low"] > 0:
        return report, f"{summary}: significantly better, so the stack is chosen."
    return None, f"{summary}: not significantly better, so {selection.chosen} stays."


def build_stack_profile(
    report: StackReport,
    selection: Selection,
    table: ScoreTable,
    split: Split,
    reason: str,
    registry: dict[str, dict] | None = None,
    dataset: str = "triviaqa",
    model_id: str | None = None,
    n_boot: int = DEFAULT_N_BOOT,
) -> Profile:
    """Profile for a chosen stack: the member scores combined by ``profile.stack_uncertainty``.

    The stack's output ``1 - P(correct)`` is already a probability, so the profile has no
    extra calibration map. Its calibration metrics are in-sample (the stack was fitted on
    that part); the held-out metrics are the honest ones.

    Args:
        report: The stack report from ``consider_stack``.
        selection: The single-method selection (for the candidate metrics).
        table: The full table of the model (both parts).
        split: The split the selection was made on.
        reason: The sentence from ``consider_stack``.
        registry: The registry the selection used.
        dataset: Dataset name.
        model_id: Hugging Face id of the model. Read from a member's result file when ``None``.
        n_boot: Bootstrap resamples for the metric intervals.

    Returns:
        A profile ready for ``save_profile``.
    """
    registry = DEFAULT_REGISTRY if registry is None else registry
    members = report.methods
    metrics = {}
    for part, ids in (("calibration", split.calibration), ("held_out", split.held_out)):
        part_table = subset(table, ids)
        u = stack_uncertainty(report.parameters, {m: part_table.scores[m].to_numpy(dtype=float) for m in members})
        with_stack = replace(part_table, scores=pd.DataFrame({STACK: u}, index=part_table.scores.index))
        metrics[part] = to_metrics(rank_methods(with_stack, n_boot=n_boot, seed=split.seed).loc[STACK])
    if model_id is None:
        result_file = RESULTS_ROOT / table.model / table.run / f"{members[0]}.json"
        model_id = json.loads(result_file.read_text())["model"]
    levels = [registry[m]["access"] for m in members]
    support_level, support_ceiling = support_of(table.model, table.run, members)
    return Profile(
        model=table.model,
        model_id=model_id,
        dataset=dataset,
        n_questions=len(table.correct),
        split_seed=split.seed,
        calibration_size=len(split.calibration),
        method=MethodChoice(
            name=STACK,
            family="hybrid",
            access=max(levels, key=ACCESS_LEVELS.index),
            cost=float(combined_cost(members).total),
            parameters=report.parameters,
            probability=True,
            support_level=support_level,
            support_ceiling=support_ceiling,
        ),
        reason=reason,
        calibration_metrics=metrics["calibration"],
        held_out_metrics=metrics["held_out"],
        candidates={str(m): to_metrics(row) for m, row in selection.ranking.iterrows()},
    )


def fill_tiers(
    table: ScoreTable,
    split: Split,
    cost_mode: str = "aware",
    min_auroc_low: float = DEFAULT_MIN_AUROC_LOW,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, dict[str, TierChoice | None]]:
    """Run the selection for every access level and budget tier (profile schema 2).

    Each choice is made on the calibration part, with the same rule as the main choice,
    and gets its own calibration map, so the API can serve a lower budget or a weaker
    access level from the profile alone. ``None`` marks a tier where no method fits.

    Args:
        table: The full table of the model (both parts).
        split: The split to choose and calibrate on.
        cost_mode: Cost mode; ``budget`` is used as ``aware`` in the unlimited tier.
        min_auroc_low: Quality guard.
        n_boot: Bootstrap resamples per selection.

    Returns:
        ``{access: {tier key: TierChoice or None}}`` for every access level and tier.
    """
    calibration, held_out = subset(table, split.calibration), subset(table, split.held_out)
    tiers: dict[str, dict[str, TierChoice | None]] = {}
    for access in ACCESS_LEVELS:
        tiers[access] = {}
        for key, budget in BUDGET_TIERS.items():
            unlimited = budget == float("inf")
            mode = "aware" if cost_mode == "budget" and unlimited else cost_mode
            try:
                selection = select_method(
                    calibration,
                    access=access,
                    max_cost=None if unlimited else budget,
                    n_boot=n_boot,
                    seed=split.seed,
                    cost_mode=mode,
                    min_auroc_low=min_auroc_low,
                )
            except ValueError:
                tiers[access][key] = None
                continue
            method = selection.chosen
            probability = bool(table.info.loc[method, "probability"])
            fitted, _ = calibrate_scores(
                calibration.scores[method],
                calibration.correct,
                held_out.scores[method],
                held_out.correct,
                probability=probability,
            )
            level, ceiling = support_of(table.model, table.run, [method])
            tiers[access][key] = TierChoice(
                method=method,
                cost=float(DEFAULT_REGISTRY[method]["cost"]),
                auroc=round(float(selection.ranking.loc[method, "auroc"]), 4),
                probability=probability,
                calibration=fitted,
                support_level=level,
                support_ceiling=ceiling,
            )
    return tiers


def print_selection(selection: Selection, registry: dict[str, dict]) -> None:
    """Print the choice, the comparison with the best, and the exclusions."""
    print(f"\n{selection.model}: chosen {selection.chosen}")
    print(f"  {selection.reason}")
    print(f"  {'method':<27} {'cost':>5} {'AUROC':>6}  {'diff to best':>12}  {'95% interval':<17} tied")
    for method, row in selection.ranking.iterrows():
        cost = registry[str(method)]["cost"]
        if method == selection.best:
            print(f"  {method:<27} {cost:>5g} {row.auroc:>6.3f}  {'(best)':>12}")
            continue
        d = selection.differences[str(method)]
        tied = "yes" if method in selection.tied else "no"
        if method in selection.below_guard:
            tied += " (not better than random)"
        print(
            f"  {method:<27} {cost:>5g} {row.auroc:>6.3f}  {d['diff']:>+12.3f}  "
            f"[{d['low']:+.3f}, {d['high']:+.3f}]  {tied}"
        )
    for method, why in selection.excluded.items():
        print(f"  excluded {method}: {why}")


def main() -> None:
    """Run the selector for one or all models."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="qwen0.5b,qwen1.5b,qwen3b,qwen7b")
    parser.add_argument("--dataset", default="triviaqa")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--calibration-size", type=int, default=DEFAULT_CALIBRATION_SIZE)
    parser.add_argument("--access", default="white_box", choices=list(ALLOWED_ACCESS))
    parser.add_argument("--max-cost", type=float, default=None)
    parser.add_argument("--cost-mode", default="aware", choices=COST_MODES)
    parser.add_argument("--min-auroc-low", type=float, default=DEFAULT_MIN_AUROC_LOW)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--save", action="store_true", help="write profiles/<model>.json")
    parser.add_argument(
        "--stack", action="store_true", help="also fit the stack; it replaces the choice if significantly better"
    )
    args = parser.parse_args()

    for model in args.models.split(","):
        table = load_score_table(model, args.dataset, args.n)
        split = make_split(table, args.calibration_size, args.seed)
        try:
            selection = select_method(
                subset(table, split.calibration),
                access=args.access,
                max_cost=args.max_cost,
                n_boot=args.n_boot,
                seed=args.seed,
                cost_mode=args.cost_mode,
                min_auroc_low=args.min_auroc_low,
            )
        except NoMethodBeatsRandomError:
            print(f"{model}: no pick, no method is better than random\n")
            continue
        print_selection(selection, DEFAULT_REGISTRY)
        stack = None
        if args.stack:
            stack, stack_reason = consider_stack(
                selection,
                subset(table, split.calibration),
                subset(table, split.held_out),
                max_cost=args.max_cost,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            print(f"  {stack_reason}")
            if stack is not None and args.save:
                profile = build_stack_profile(stack, selection, table, split, stack_reason, dataset=args.dataset)
                profile = add_tiers(profile, table, split, args)
                print(f"  saved {save_profile(profile)}")
                continue
        if args.save:
            profile = build_profile(selection, table, split, dataset=args.dataset)
            u = table.scores[selection.chosen]
            profile, brier = calibrate_profile(
                profile,
                u.loc[split.calibration],
                table.correct.loc[split.calibration],
                u.loc[split.held_out],
                table.correct.loc[split.held_out],
            )
            cal = profile.calibration
            before = "n/a (raw score)" if cal.ece_before is None else f"{cal.ece_before:.3f}"
            print(
                f"  calibration: {cal.type} (CV Brier platt {brier['platt']:.4f}, isotonic {brier['isotonic']:.4f}); "
                f"held-out ECE before {before}, after {cal.ece_after:.3f}"
            )
            profile = add_tiers(profile, table, split, args)
            print(f"  saved {save_profile(profile)}")


def add_tiers(profile: Profile, table: ScoreTable, split: Split, args: argparse.Namespace) -> Profile:
    """Fill the budget tiers and the selector settings of a profile, and print the tiers."""
    tiers = fill_tiers(table, split, args.cost_mode, args.min_auroc_low, args.n_boot)
    for access, by_budget in tiers.items():
        row = ", ".join(f"{key}: {choice.method if choice else '-'}" for key, choice in by_budget.items())
        print(f"  tiers {access:<10} {row}")
    return replace(profile, tiers=tiers, cost_mode=args.cost_mode, min_auroc_low=args.min_auroc_low)


if __name__ == "__main__":
    main()
