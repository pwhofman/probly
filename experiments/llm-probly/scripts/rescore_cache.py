"""Turn a v2 answer cache into cache v3 by teacher forcing: raw log-probs for the stored texts.

Cache v2 stores the log-prob of every answer under the distribution it was sampled from
(after temperature, top-k, top-p and repetition penalty). Cache v3 adds the model's own
("raw") values as ``*_raw`` fields (``docs/model_backends.md``). This script adds them to
an existing cache without generating anything new: every stored answer (greedy and samples)
is put after its prompt and scored with one forward pass (``HFBackend.teacher_force``).
The v2 fields stay as they are, so every result computed from them is unchanged.

Run from ``experiments/llm-probly``::

    uv run python -m scripts.rescore_cache --model qwen0.5b --n 200
    uv run python -m scripts.rescore_cache --model qwen1.5b --n 200 --dataset mmlu

What it writes:

* the cache itself, in place, with the raw fields added (atomic replace);
* the meta file as a v3 meta (``scripts.generate.settings``), with the old environment kept
  and a ``rescored`` entry saying how the raw fields were made;
* ``<cache>.rescore.json``: raw vs processed per cache (the diff report);
* with ``--verify K`` (default 5): the greedy answers of the first K questions are generated
  again, their raw log-probs from generation are compared with teacher forcing of the same
  text, and the largest difference is recorded as ``logprob_agreement`` in
  ``results/validation/<model>.json`` (passes at most 1e-4).

The script refuses a cache whose generation settings differ from the model's entry in
``configs/registry/models.yaml`` (the v3 meta would then describe the wrong sampling), and a
cache that already has raw fields. ``--force`` overrides both.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import math
import platform
from typing import TYPE_CHECKING, Any

from common.backends import generation_params, load_backend
from common.backends.hf import HFBackend
from common.data import DATASETS, cache_path, load_jsonl, load_questions
from common.models import get_model
from common.support import record_check
from scripts.generate import MODELS, PRECISIONS, build_prompt, settings
import torch
import transformers

if TYPE_CHECKING:
    from pathlib import Path

TOLERANCE = 1e-4
"""Largest raw log-prob difference between generation and teacher forcing that counts as agreement."""
LOGPROB_SOURCE = "processed_generated_raw_teacher_forced"
"""``logprob_source`` of a rescored cache: v2 fields from generation, raw fields from teacher forcing."""
HF_DEFAULTS = {"top_p": 1.0, "top_k": 50, "repetition_penalty": 1.0}
"""transformers' values for settings a v2 cache took from a model config that does not set them."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="triviaqa")
    parser.add_argument("--n", type=int, default=200, help="number of questions of the cache")
    parser.add_argument("--device", default="cpu", help="cpu or mps (Apple GPU)")
    parser.add_argument("--precision", choices=sorted(PRECISIONS), default=None, help="default: the cache's")
    parser.add_argument("--verify", type=int, default=5, help="questions to generate again for the agreement check")
    parser.add_argument("--force", action="store_true", help="rescore despite other settings or existing raw fields")
    return parser.parse_args(argv)


def recorded_generation(meta: dict[str, Any]) -> dict[str, Any]:
    """The generation settings a cache was made with (v3: recorded; v2: rebuilt from the meta)."""
    run = meta["settings"]
    if "generation_params" in run:
        return dict(run["generation_params"])
    native = meta.get("environment", {}).get("model_generation_config") or {}
    used = {key: HF_DEFAULTS[key] if native.get(key) is None else native[key] for key in HF_DEFAULTS}
    return used | {k: run[k] for k in ("temperature", "max_new_tokens", "num_samples") if k in run}


def generation_mismatch(meta: dict[str, Any], model: str) -> dict[str, tuple[Any, Any]]:
    """Settings where the cache and the model's registry entry differ: ``{key: (cache, registry)}``."""
    used = recorded_generation(meta)
    wanted = generation_params(get_model(model)).as_dict()
    return {k: (used[k], wanted[k]) for k in used if k in wanted and used[k] != wanted[k]}


def mean(values: list[float]) -> float:
    """Mean token log-prob as in the cache (0.0 for an empty answer)."""
    return float(sum(values)) / len(values) if values else 0.0


def raw_fields(greedy: tuple[list[float], list[float]], samples: list[tuple[list[float], list[float]]]) -> dict:
    """The ``*_raw`` fields of a v3 row (``scripts.generate.cache_fields``) from teacher-forced scores."""
    logprobs, entropies = greedy
    return {
        "greedy_ll_sum_raw": float(sum(logprobs)),
        "greedy_ll_mean_raw": mean(logprobs),
        "greedy_token_logprobs_raw": logprobs,
        "greedy_token_entropies_raw": entropies,
        "samples_ll_mean_raw": [mean(lp) for lp, _ in samples],
        "samples_ll_sum_raw": [float(sum(lp)) for lp, _ in samples],
    }


def sample_count(text: str, ll_sum: float, ll_mean: float) -> int | None:
    """Tokens generation scored for a sample: ``ll_sum / ll_mean``, or ``None`` if the cache does not tell.

    A processed log-prob is exactly 0 when top-k/top-p left a single token, so a sample whose
    every token was such a sure step has sum and mean 0 like an empty answer; its count is unknown.
    """
    if ll_mean:
        return round(ll_sum / ll_mean)
    return 0 if not text else None


def scored_counts(row: dict) -> list[int | None]:
    """Number of tokens generation scored for the greedy answer and each sample of a v2 row.

    The greedy answer stores its token log-probs; a sample only its sum and mean (``sample_count``).
    """
    samples = [
        sample_count(t, s, m)
        for t, s, m in zip(row["samples"], row["samples_ll_sum"], row["samples_ll_mean"], strict=True)
    ]
    return [len(row["greedy_token_logprobs"]), *samples]


MAX_EXAMPLES = 30
"""Answers whose token count differs that the report lists (text and tokens)."""


def rescore_rows(backend: HFBackend, rows: list[dict], prompts: dict[int, str]) -> tuple[list[dict], list[dict]]:
    """The rows with the raw fields added (every other field unchanged), and examples of count mismatches."""
    out, examples = [], []
    for i, row in enumerate(rows):
        answers = [row["greedy_answer"], *row["samples"]]
        counts = scored_counts(row)
        scored = backend.teacher_force(prompts[row["id"]], answers, counts)
        out.append(row | raw_fields(scored[0], scored[1:]))
        for j, (answer, n, (logprobs, _)) in enumerate(zip(answers, counts, scored, strict=True)):
            if n is not None and len(logprobs) != n and len(examples) < MAX_EXAMPLES:
                examples.append(
                    {
                        "id": row["id"],
                        "answer": "greedy" if j == 0 else f"sample {j - 1}",
                        "text": answer,
                        "scored_in_generation": n,
                        "teacher_forced": len(logprobs),
                        "tokens": backend.answer_tokens(prompts[row["id"]], answer),
                    }
                )
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"[{i + 1}/{len(rows)}] rescored", flush=True)
    return out, examples


def _spearman(a: list[float], b: list[float]) -> float | None:
    from scipy.stats import spearmanr  # noqa: PLC0415

    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    rho = float(spearmanr(a, b).statistic)
    return None if math.isnan(rho) else round(rho, 6)


def _diffs(raw: list[float], processed: list[float]) -> dict[str, Any]:
    d = [r - p for r, p in zip(raw, processed, strict=True)]
    return {
        "n": len(d),
        "mean_raw": round(sum(raw) / len(raw), 6) if raw else None,
        "mean_processed": round(sum(processed) / len(processed), 6) if processed else None,
        "mean_raw_minus_processed": round(sum(d) / len(d), 6) if d else None,
        "mean_abs_diff": round(sum(abs(x) for x in d) / len(d), 6) if d else None,
        "max_abs_diff": round(max((abs(x) for x in d), default=0.0), 6),
        "spearman": _spearman(raw, processed),
    }


def diff_report(rows: list[dict]) -> dict[str, Any]:
    """Raw vs processed for one cache: how much the v2 numbers move and whether rankings change."""
    greedy = [r for r in rows if len(r["greedy_token_logprobs_raw"]) == len(r["greedy_token_logprobs"])]
    entropies_raw = [mean(r["greedy_token_entropies_raw"]) for r in greedy]
    entropies = [mean(r["greedy_token_entropies"]) for r in greedy]
    sample_counts = [
        (n, sample_count(t, s, m))
        for r in rows
        for n, t, s, m in zip(
            scored_counts(r)[1:], r["samples"], r["samples_ll_sum_raw"], r["samples_ll_mean_raw"], strict=True
        )
    ]
    sample_mismatch = sum(n is not None and n != forced for n, forced in sample_counts)
    return {
        "rows": len(rows),
        "greedy_token_count_mismatch": len(rows) - len(greedy),
        "sample_token_count_mismatch": sample_mismatch,
        "sample_token_count_unknown": sum(n is None for n, _ in sample_counts),
        "greedy_ll_mean": _diffs([r["greedy_ll_mean_raw"] for r in rows], [r["greedy_ll_mean"] for r in rows]),
        "greedy_ll_sum": _diffs([r["greedy_ll_sum_raw"] for r in rows], [r["greedy_ll_sum"] for r in rows]),
        "greedy_mean_token_entropy": _diffs(entropies_raw, entropies),
        "samples_ll_mean": _diffs(
            [x for r in rows for x in r["samples_ll_mean_raw"]], [x for r in rows for x in r["samples_ll_mean"]]
        ),
    }


def verify(backend: HFBackend, rows: list[dict], prompts: dict[int, str], k: int) -> dict[str, Any]:
    """Generate the greedy answer of the first ``k`` questions again and compare raw log-probs.

    The raw log-probs from generation (``output_logits``) and from teacher forcing of the same
    text must agree; this is what makes the rescored fields mean the same as in a generated v3
    cache. Also counts how many regenerated answers equal the stored ones.
    """
    params = generation_params(backend.spec)
    max_diff, mismatched, same_text, compared = 0.0, 0, 0, 0
    for row in rows[:k]:
        prompt = prompts[row["id"]]
        generated = backend.generate(prompt, params, n=1, do_sample=False)[0]
        forced, _ = backend.teacher_force(prompt, [generated.text], [len(generated.token_logprobs_raw)])[0]
        same_text += generated.text == row["greedy_answer"]
        if len(forced) != len(generated.token_logprobs_raw):
            mismatched += 1
            continue
        compared += 1
        diffs = [abs(a - b) for a, b in zip(forced, generated.token_logprobs_raw, strict=True)]
        max_diff = max(max_diff, *diffs, 0.0)
    return {
        "questions": min(k, len(rows)),
        "compared": compared,
        "token_count_mismatch": mismatched,
        "same_greedy_text_as_cache": same_text,
        "max_abs_diff": max_diff,
        "tolerance": TOLERANCE,
        "passed": compared > 0 and mismatched == 0 and max_diff <= TOLERANCE,
    }


def v3_meta(args: argparse.Namespace, meta: dict[str, Any], report_path: Path) -> dict[str, Any]:
    """The v3 meta of the rescored cache: v3 settings, old environment, and how the raw fields were made."""
    run = settings(
        argparse.Namespace(
            model=args.model,
            dataset=args.dataset,
            n=args.n,
            seed=meta["settings"]["seed"],
            precision=meta["settings"]["precision"],
            **dict.fromkeys(("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "num_samples")),
        )
    )
    run["logprob_source"] = LOGPROB_SOURCE
    # what the answers were sampled with (equal to the registry entry unless --force was needed)
    run["generation_params"] = {k: recorded_generation(meta).get(k, v) for k, v in run["generation_params"].items()}
    rescored = {
        "from_cache_version": meta["settings"].get("cache_version"),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "script": "scripts/rescore_cache.py",
        "method": "teacher forcing of the stored texts, one forward pass per answer",
        "device": args.device,
        "precision": args.precision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "machine": platform.platform(),
        "report": report_path.name,
    }
    return {**{k: v for k, v in meta.items() if k != "settings"}, "settings": run, "rescored": rescored}


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file, so a crash never leaves half a cache."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    """Rescore one cache and write the cache, its meta, the diff report and the agreement record."""
    args = parse_args(argv)
    out_path = cache_path(args.model, args.n, args.dataset)
    meta_path = cache_path(args.model, args.n, args.dataset, suffix=".meta.json")
    report_path = cache_path(args.model, args.n, args.dataset, suffix=".rescore.json")
    if not out_path.exists() or not meta_path.exists():
        msg = f"{out_path} or its meta file does not exist; generate it first (scripts/generate.py)."
        raise SystemExit(msg)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = load_jsonl(out_path)

    if meta["settings"]["model"] != MODELS[args.model]:
        msg = f"{out_path} was made with {meta['settings']['model']}, not {MODELS[args.model]}."
        raise SystemExit(msg)
    mismatch = generation_mismatch(meta, args.model)
    if mismatch and not args.force:
        msg = (
            f"{out_path} was sampled with other settings than the models.yaml entry of {args.model} "
            f"({{key: (cache, models.yaml)}} = {mismatch}); fix the entry or pass --force."
        )
        raise SystemExit(msg)
    if all("greedy_token_logprobs_raw" in r for r in rows) and not args.force:
        msg = f"{out_path} already has raw log-probs; pass --force to compute them again."
        raise SystemExit(msg)
    args.precision = args.precision or meta["settings"]["precision"]

    questions = load_questions(args.dataset, args.n, seed=meta["settings"]["seed"])
    by_id = {q["id"]: q for q in questions}
    for row in rows:
        if by_id[row["id"]]["question"] != row["question"]:
            msg = f"question {row['id']} of {out_path} is not the one the loader gives; wrong seed or dataset?"
            raise SystemExit(msg)
    prompts = {row["id"]: build_prompt(by_id[row["id"]]) for row in rows}

    backend = load_backend(args.model, device=args.device, precision=args.precision)
    if not isinstance(backend, HFBackend):
        msg = f"{args.model} has no white-box backend; only hf models can be teacher-forced."
        raise SystemExit(msg)

    print(f"{MODELS[args.model]}: rescoring {len(rows)} rows of {out_path}", flush=True)
    rescored, examples = rescore_rows(backend, rows, prompts)
    report: dict[str, Any] = {
        "cache": out_path.name,
        "model": args.model,
        "generation_mismatch": {k: list(v) for k, v in mismatch.items()},
        **diff_report(rescored),
        "token_count_mismatch_examples": examples,
    }
    if args.verify > 0:
        report["logprob_agreement"] = check = verify(backend, rows, prompts, args.verify)
        where = record_check(
            args.model,
            "logprob_agreement",
            passed=check["passed"],
            value=check["max_abs_diff"],
            source="scripts/rescore_cache.py",
        )
        print(f"logprob_agreement: {check} -> {where}")

    write_atomic(out_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rescored))
    write_atomic(meta_path, json.dumps(v3_meta(args, meta, report_path), indent=2) + "\n")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "token_count_mismatch_examples"}, indent=2))
    print(f"{len(examples)} token count mismatch examples in {report_path.name}")
    print(f"Done: {out_path}, {meta_path.name}, {report_path.name}")


if __name__ == "__main__":
    main()
