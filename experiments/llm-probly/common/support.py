"""Support level of every method-model pair, from the results and the validation records.

A level is a claim, so every level is reached only through automated checks
(``docs/support.md``):

====  ============  ==============================================================
0     not run       No result file.
1     runs          At least 20 questions, at most 5 % failed, finite values
                      (CONTRACT.md); the generation cache has meta version 3.
2     validated     Level 1 + the method's correctness checks on that model
                      (``METHOD_CHECKS``).
3     benchmarked   Level 2 + at least 200 questions, checked labels, and a row in
                      the run's ``summary.md`` (bootstrap intervals).
====  ============  ==============================================================

Every check ends as ``pass``, ``fail`` or ``pending``. *Pending* means the check
cannot be made yet (the check does not exist, or nobody has recorded it), which
is not a failure: the pair stays at the level below and the report says
"validation pending" instead of downgrading or over-claiming it.

Checks that need a model (sanity AUROC, log-prob agreement, label checks) are
written by whoever runs them into ``results/validation/<model>.json`` with
:func:`record_check`; the sanity runs in ``results/sanity/`` count as records too.
The probe checks of a semantic model do not depend on the LLM, so they live in one
shared file, ``results/validation/semantic_models.json`` (:func:`record_semantic_probe`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

from common import io
from common.capabilities import Signal
from common.data import cache_path, folder_gen_tag, load_jsonl
from common.registry import REGISTRY
from common.summary import model_key

Status = Literal["pass", "fail", "pending"]

LEVELS = ("not run", "runs", "validated", "benchmarked")
MIN_QUESTIONS_RUNS = 20
MAX_FAILED_SHARE = 0.05
MIN_QUESTIONS_BENCHMARK = 200
META_VERSION = 3
MIN_COVERAGE = 0.9
MIN_SANITY_AUROC = 0.8
MIN_PARSE_RATE = 0.95
LOGPROB_TOLERANCE = 1e-4
EXACT_LABEL_DATASETS = frozenset({"mmlu"})
"""Datasets whose labels are exact by construction (the answer letter), so they need no label check."""


@dataclass(frozen=True)
class Check:
    """Outcome of one check.

    Attributes:
        name: Short name, e.g. ``failed_share`` or ``sanity_auroc``.
        status: ``pass``, ``fail`` or ``pending``.
        detail: The measured value or why the check is pending.
    """

    name: str
    status: Status
    detail: str = ""


@dataclass
class PairSupport:
    """Support of one method on one run.

    Attributes:
        model: Short model name, e.g. ``qwen0.5b``.
        run: Results folder below the model, e.g. ``triviaqa_200``.
        method: Method name.
        level: Highest level whose checks all pass (0-3).
        checks: Checks of every level, keyed by level (1-3).
    """

    model: str
    run: str
    method: str
    level: int = 0
    checks: dict[int, list[Check]] = field(default_factory=dict)

    @property
    def blocking(self) -> list[Check]:
        """The checks of the next level that did not pass (empty at level 3)."""
        return [c for c in self.checks.get(self.level + 1, []) if c.status != "pass"]

    @property
    def pending_only(self) -> bool:
        """True if the next level waits only for checks that cannot be made yet."""
        blocking = self.blocking
        return bool(blocking) and all(c.status == "pending" for c in blocking)

    @property
    def ceiling(self) -> int:
        """Highest level reachable once the pending checks are made: the first failed check caps it."""
        ceiling = self.level
        for level in range(self.level + 1, 4):
            if not self.checks.get(level) or any(c.status == "fail" for c in self.checks[level]):
                break
            ceiling = level
        return ceiling

    @property
    def cell(self) -> str:
        """Matrix cell: the level, and in brackets the ceiling when pending checks hold it back."""
        return f"{self.level} ({self.ceiling})" if self.ceiling > self.level else str(self.level)


# ----- validation records ---------------------------------------------------------------------


SEMANTIC_MODELS = "semantic_models"
"""Name of the shared record file of the semantic models (``results/validation/semantic_models.json``)."""


def validation_path(model: str) -> Path:
    """File with the recorded checks of a model: ``results/validation/<model>.json``."""
    return io.RESULTS_ROOT / "validation" / f"{model}.json"


def load_records(model: str) -> dict[str, dict[str, Any]]:
    """Recorded checks of a model, by check name (empty if none were recorded)."""
    path = validation_path(model)
    return json.loads(path.read_text())["checks"] if path.exists() else {}


def record_check(model: str, name: str, *, passed: bool, value: float | None = None, source: str = "") -> Path:
    """Record the outcome of a check that needs a model run, for :func:`pair_support`.

    Check names used by this module: ``logprob_agreement`` (raw vs teacher-forced
    log-probs, max absolute difference), ``semantic_probe:<semantic tag>`` (the
    probe checks of the semantic model), ``label_check:<dataset>`` (labels checked
    by hand) and ``sanity_auroc:<method>``.

    Args:
        model: Short model name, e.g. ``qwen0.5b``.
        name: Check name.
        passed: Whether the check passed.
        value: The measured number, if there is one.
        source: Script or document that made the check.

    Returns:
        The file the record was written to.
    """
    path = validation_path(model)
    checks: dict[str, dict[str, Any]] = load_records(model)
    checks[name] = {
        "passed": bool(passed),
        "value": value,
        "source": source,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "checks": checks}, indent=2, sort_keys=True) + "\n")
    return path


def record_semantic_probe(tag: str, *, passed: bool, value: float | None = None, source: str = "") -> Path:
    """Record the probe checks of a semantic model, for every LLM at once.

    Args:
        tag: The semantic setup's tag, as in a score record's ``"nli"`` field
            (e.g. ``deberta-large``, ``embedding-all-mpnet-base-v2@0.9``).
        passed: Whether the probe checks passed.
        value: The measured number, if there is one.
        source: Script that made the check.

    Returns:
        The file the record was written to.
    """
    return record_check(SEMANTIC_MODELS, f"semantic_probe:{tag}", passed=passed, value=value, source=source)


def _recorded(records: dict[str, dict[str, Any]], name: str, why_missing: str) -> Check:
    """A check from the records: pass or fail as recorded, pending if missing."""
    record = records.get(name)
    if record is None:
        return Check(name, "pending", why_missing)
    value = record.get("value")
    detail = f"{value:g}" if isinstance(value, int | float) else ""
    return Check(name, "pass" if record["passed"] else "fail", f"{detail} ({record.get('source', '')})".strip())


def _sanity_auroc(method: str, model_id: str, records: dict[str, dict[str, Any]]) -> Check:
    """Sanity AUROC of a reflexive method (``common/sanity.py``): recorded, or from ``results/sanity/``."""
    name = f"sanity_auroc:{method}"
    if name in records:
        return _recorded(records, name, "")
    path = io.RESULTS_ROOT / "sanity" / f"{method}_{model_id.rsplit('/', maxsplit=1)[-1]}.json"
    if not path.exists():
        return Check(name, "pending", "no sanity run (common/sanity.py) for this model")
    auroc = float(json.loads(path.read_text())["auroc"])
    return Check(name, "pass" if auroc > MIN_SANITY_AUROC else "fail", f"{auroc:.3f}, needs > {MIN_SANITY_AUROC}")


# ----- the checks of each level ---------------------------------------------------------------


def _mean(values: list[Any]) -> float:
    finite = [float(v) for v in values if isinstance(v, int | float) and math.isfinite(v)]
    return sum(finite) / len(finite) if finite else math.nan


def level1_checks(record: dict[str, Any], n_questions: int, meta: dict[str, Any] | None) -> list[Check]:
    """Level 1: enough questions, few failures, finite values, meta version 3.

    Args:
        record: The method's score record (already checked against CONTRACT.md).
        n_questions: Questions in the run.
        meta: The generation cache's ``.meta.json``, or None if missing.

    Returns:
        The checks.
    """
    failed_share = sum(record["failed"]) / n_questions
    version = (meta or {}).get("settings", {}).get("cache_version", 0)
    if version >= META_VERSION:
        meta_check = Check("meta_v3", "pass", f"cache version {version}")
    elif _meta_v3_exists():
        meta_check = Check("meta_v3", "fail", f"cache version {version}: rescore the cache")
    else:
        meta_check = Check("meta_v3", "pending", "meta version 3 checks are not implemented yet")
    return [
        Check("questions", "pass" if n_questions >= MIN_QUESTIONS_RUNS else "fail", f"{n_questions}"),
        Check("failed_share", "pass" if failed_share <= MAX_FAILED_SHARE else "fail", f"{failed_share:.3f}"),
        Check("finite", "pass", "checked by CONTRACT.md"),
        meta_check,
    ]


def _meta_v3_exists() -> bool:
    """True once the generator writes meta version 3 (``CACHE_VERSION`` in scripts/generate.py)."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "generate.py").read_text()
    found = re.search(r"^CACHE_VERSION\s*=\s*(\d+)", source, flags=re.MULTILINE)
    return found is not None and int(found.group(1)) >= META_VERSION


def _coverage(record: dict[str, Any]) -> Check:
    coverage = _mean(record.get("coverage", []))
    if math.isnan(coverage):
        return Check("coverage", "pending", "the record stores no coverage")
    return Check("coverage", "pass" if coverage >= MIN_COVERAGE else "fail", f"{coverage:.3f}, needs >= {MIN_COVERAGE}")


def _parse_rate(record: dict[str, Any]) -> Check:
    rate = _mean(record["parsed_fraction"]) if "parsed_fraction" in record else 1 - _mean(record["failed"])
    return Check("parse_rate", "pass" if rate >= MIN_PARSE_RATE else "fail", f"{rate:.3f}, needs >= {MIN_PARSE_RATE}")


def _semantic_probe(record: dict[str, Any]) -> Check:
    """Probe checks of the semantic model the record was computed with (its ``"nli"`` tag)."""
    tag = record.get("nli")
    if not isinstance(tag, str):
        return Check("semantic_probe", "pending", "the record does not say which semantic model it used")
    return _recorded(load_records(SEMANTIC_MODELS), f"semantic_probe:{tag}", f"probe checks of {tag} not recorded")


PROBABILITY_P_TRUE = ("p_true_zeroshot", "p_true_brainstorm", "cocoa_p_true")
PARSED = ("p_true_empirical", "verbalized_2s")


def level2_checks(method: str, record: dict[str, Any], records: dict[str, dict[str, Any]]) -> list[Check]:
    """Level 2: the correctness checks of the method on this model (section 4.5 of the plan).

    - p(True) (``p_true_zeroshot``, ``p_true_brainstorm``, ``cocoa_p_true``): coverage >= 0.9 and
      sanity AUROC > 0.8;
    - ``p_true_empirical``, ``verbalized_2s``: parse rate >= 0.95;
    - methods that use the semantic model: its probe checks (``semantic_probe:<tag>``, with the tag
      the record stores in ``"nli"``, looked up in the shared file of the semantic models);
    - methods that read token log-probabilities or the full distribution: raw and teacher-forced
      log-probs agree within 1e-4 (``logprob_agreement``);
    - a method without any of these has no correctness check yet, so it stays pending.

    Args:
        method: Method name.
        record: Its score record.
        records: The model's recorded checks.

    Returns:
        The checks.
    """
    spec = REGISTRY.get(method)
    checks: list[Check] = []
    if method in PROBABILITY_P_TRUE:
        checks += [_coverage(record), _sanity_auroc(method, record["model"], records)]
    if method in PARSED:
        checks.append(_parse_rate(record))
    if spec is not None and spec.uses_nli:
        checks.append(_semantic_probe(record))
    if spec is not None and spec.requires & {Signal.TOKEN_LOGPROBS, Signal.FULL_DISTRIBUTION}:
        checks.append(_recorded(records, "logprob_agreement", "raw vs teacher-forced log-probs not recorded"))
    if not checks:
        checks.append(Check("correctness", "pending", "no correctness check is defined for this method"))
    return checks


def level3_checks(method: str, n_questions: int, dataset: str, folder: Path, records: dict[str, dict]) -> list[Check]:
    """Level 3: a full run with checked labels, in the comparison table.

    Args:
        method: Method name.
        n_questions: Questions in the run.
        dataset: Dataset name.
        folder: The run's results folder.
        records: The model's recorded checks.

    Returns:
        The checks.
    """
    if dataset in EXACT_LABEL_DATASETS:
        labels = Check(f"label_check:{dataset}", "pass", "exact answer letter")
    else:
        labels = _recorded(records, f"label_check:{dataset}", "labels not checked by hand on this model")
    summary = folder / "summary.md"
    in_table = summary.exists() and f"| {method} |" in summary.read_text()
    return [
        Check("questions", "pass" if n_questions >= MIN_QUESTIONS_BENCHMARK else "fail", f"{n_questions}"),
        labels,
        Check("in_table", "pass" if in_table else "fail", "row in summary.md" if in_table else "no row in summary.md"),
    ]


# ----- one pair, the matrix -------------------------------------------------------------------


def parse_folder(run: str) -> tuple[str, int, str]:
    """Split ``<dataset>_<n>[_<suffix>]`` into dataset, n and the suffix ('' for the default setup)."""
    parts = run.split("_")
    numbers = [i for i, part in enumerate(parts) if part.isdigit()]
    if not numbers or numbers[-1] == 0:
        msg = f"not a run folder: {run!r}"
        raise ValueError(msg)
    i = numbers[-1]
    return "_".join(parts[:i]), int(parts[i]), "_".join(parts[i + 1 :])


def pair_support(model: str, run: str, method: str) -> PairSupport:
    """Support level of one method on one run.

    Args:
        model: Short model name.
        run: Results folder below the model, e.g. ``triviaqa_200`` or ``triviaqa_200_embedding``.
        method: Method name.

    Returns:
        The level with the checks behind it.
    """
    support = PairSupport(model, run, method)
    folder = io.RESULTS_ROOT / model / run
    path = folder / f"{method}.json"
    if not path.exists():
        return support
    dataset, n, _ = parse_folder(run)
    cache = cache_path(model, n, dataset, gen_tag=folder_gen_tag(run))
    ids = [row["id"] for row in load_jsonl(cache)] if cache.exists() else None
    try:
        record = io.load_scores(path, expected_ids=ids)
    except ValueError as error:
        support.checks[1] = [Check("contract", "fail", str(error))]
        return support
    meta_file = cache.with_name(cache.name.removesuffix(".jsonl") + ".meta.json")
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else None
    records = load_records(model)
    n_questions = len(record["ids"])
    support.checks = {
        1: level1_checks(record, n_questions, meta),
        2: level2_checks(method, record, records),
        3: level3_checks(method, n_questions, dataset, folder, records),
    }
    for level in (1, 2, 3):
        if any(check.status != "pass" for check in support.checks[level]):
            break
        support.level = level
    return support


def support_matrix(run: str = "triviaqa_200", models: list[str] | None = None) -> list[PairSupport]:
    """Support of every registered method on one run of every model that has it.

    Args:
        run: Results folder below each model.
        models: Model names; default: every model folder with this run.

    Returns:
        One entry per (model, method), models in the given or folder order.
    """
    if models is None:
        models = sorted(p.parent.name for p in io.RESULTS_ROOT.glob(f"*/{run}") if p.is_dir())
    return [pair_support(model, run, method) for model in models for method in REGISTRY]


def matrix_table(pairs: list[PairSupport]) -> tuple[list[str], list[list[str]]]:
    """Methods x models table of the matrix cells.

    Args:
        pairs: Output of :func:`support_matrix`.

    Returns:
        The header and the rows.
    """
    models = sorted({p.model for p in pairs}, key=model_key)
    cell = {(p.method, p.model): p.cell for p in pairs}
    methods = list(dict.fromkeys(p.method for p in pairs))
    return ["method", *models], [[m, *(cell.get((m, model), "0") for model in models)] for m in methods]


def open_checks(pairs: list[PairSupport]) -> dict[str, int]:
    """How many pairs have each check not passed (any level), e.g. ``{"meta_v3 (pending)": 95}``."""
    counts: dict[str, int] = {}
    for pair in pairs:
        for checks in pair.checks.values():
            for check in checks:
                if check.status != "pass":
                    key = f"level {_level_of(pair, check)}: {check.name.split(':')[0]} ({check.status})"
                    counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (item[0][:7], -item[1])))


def _level_of(pair: PairSupport, check: Check) -> int:
    return next(level for level, checks in pair.checks.items() if check in checks)


LEGEND = (
    "Levels: 0 not run, 1 runs, 2 validated, 3 benchmarked (docs/support.md). "
    "The first number is the level the checks prove. In brackets: the level the pair reaches once the "
    "pending checks (not implemented or not recorded yet) pass; a failed check caps it. "
    "Only the first number is claimed."
)


def to_markdown(pairs: list[PairSupport], run: str) -> str:
    """The matrix, its legend and the checks not passed yet, as Markdown.

    Args:
        pairs: Output of :func:`support_matrix`.
        run: The run the matrix is about.

    Returns:
        The Markdown text.
    """
    header, rows = matrix_table(pairs)
    lines = [f"## Support levels on {run}", "", LEGEND, ""]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    lines += ["", "Checks not passed yet (pairs with a result file):", ""]
    lines += [f"- {name}: {count} pairs" for name, count in open_checks(pairs).items()]
    return "\n".join(lines) + "\n"


README_START = "<!-- support:start (generated by python -m cli support --readme) -->"
README_END = "<!-- support:end -->"


def readme_claim(pairs: list[PairSupport], run: str) -> str:
    """The README's sentence about the support levels, made only from the matrix.

    Args:
        pairs: Output of :func:`support_matrix`.
        run: The run the matrix is about.

    Returns:
        One paragraph; it never states a level above the one the checks prove.
    """
    with_result = [p for p in pairs if p.checks]
    by_level = {level: sum(p.level == level for p in with_result) for level in range(4)}
    capped = sorted({f"{p.method} on {p.model}" for p in with_result if p.ceiling < 3})
    pending = sorted({name.split(": ", 1)[1].split(" (")[0] for name in open_checks(pairs) if "(pending)" in name})
    proved = ", ".join(
        f"{by_level[level]} at level {level} ({LEVELS[level]})" for level in (1, 2, 3) if by_level[level]
    )
    text = (
        f"**Support levels** ([docs/support.md](docs/support.md)), {run}: {len(with_result)} method-model pairs "
        "have a result; "
        + (f"proved by the checks: {proved}." if proved else "none is proved at level 1 or above yet.")
    )
    if pending:
        text += f" Validation pending for: {', '.join(pending)}."
    if capped:
        text += f" A failed check caps {len(capped)} pairs below level 3: {', '.join(capped)}."
    return text


def update_readme(path: Path, claim: str) -> bool:
    """Replace the generated block between ``README_START`` and ``README_END`` in a README.

    Args:
        path: The README file.
        claim: The new text of the block.

    Returns:
        True if the file changed.

    Raises:
        ValueError: If the README has no generated block.
    """
    text = path.read_text()
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < start:
        msg = f"{path} has no block between {README_START!r} and {README_END!r}"
        raise ValueError(msg)
    new = text[: start + len(README_START)] + "\n" + claim + "\n" + text[end:]
    if new == text:
        return False
    path.write_text(new)
    return True


def explain(pair: PairSupport) -> str:
    """Every check of one pair, one line each, for ``cli support --explain``."""
    if not pair.checks:
        return f"{pair.model}/{pair.run} {pair.method}: level 0 (not run), no result file"
    lines = [f"{pair.model}/{pair.run} {pair.method}: level {pair.level}, ceiling {pair.ceiling}"]
    lines += [
        f"  level {level}  {check.status:<7} {check.name:<28} {check.detail}"
        for level, checks in pair.checks.items()
        for check in checks
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """``python -m cli support``: print the matrix (and write results/support.md)."""
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="Support level of every method-model pair (docs/support.md).")
    parser.add_argument("--run", default="triviaqa_200", help="results folder below each model")
    parser.add_argument("--explain", help="print every check of one pair, e.g. qwen0.5b:semantic_entropy")
    parser.add_argument("--out", default=None, help="also write the Markdown here (e.g. results/support.md)")
    parser.add_argument("--readme", action="store_true", help="update the generated support claim in README.md")
    args = parser.parse_args(argv)

    if args.explain:
        model, _, method = args.explain.partition(":")
        print(explain(pair_support(model, args.run, method)))
        return
    pairs = support_matrix(args.run)
    text = to_markdown(pairs, args.run)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"written to {args.out}")
    if args.readme:
        readme = io.RESULTS_ROOT.parent / "README.md"
        changed = update_readme(readme, readme_claim(pairs, args.run))
        print(f"{readme.name}: {'updated' if changed else 'unchanged'}")


if __name__ == "__main__":
    main()
