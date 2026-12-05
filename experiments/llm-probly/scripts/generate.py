"""Generate the shared answer cache (cache v3) for any model and dataset.

For every question we store one greedy answer (the answer that all methods
judge) and 10 sampled answers, with their log likelihoods. For the greedy answer
the cache also stores the log probability and the entropy of every generated
token, so the MSP / perplexity / mean token entropy baselines need no extra model
run.

Cache v3 keeps every v2 field (with the same meaning: values of the distribution
the token was sampled from) and adds the model's raw values as ``*_raw`` fields.
The model is loaded through its backend (``configs/registry/models.yaml``), and every
generation parameter is written to the meta file. To reproduce a v2 Qwen cache,
pass Qwen's own sampling values::

    uv run python -m scripts.generate --model qwen0.5b --n 5 --top-p 0.8 --top-k 20 --repetition-penalty 1.1

Run from ``experiments/llm-probly``::

    uv run python -m scripts.generate --model qwen0.5b --n 5
    uv run python -m scripts.generate --model qwen0.5b --n 200
    uv run python -m scripts.generate --model qwen3b --n 200 --device mps

For long runs, keep the computer awake (macOS: put ``caffeinate -i`` in front of the
command; Linux: ``systemd-inhibit``; Windows: the power settings).

Rows are appended to ``data/<model>/<dataset>_<n>.partial.jsonl`` after every
question, so an interrupted run continues where it stopped (run the same
command again). At the end the file is renamed to ``<dataset>_<n>.jsonl``.
The generation settings are written to ``<dataset>_<n>.meta.json``; a resumed
run refuses to continue if the settings differ.

The same seed gives the same questions in the same order, and answers are
seeded per question, so the first 50 rows of a 200-question file equal the
50-question file of the same model.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import platform
import time
from typing import TYPE_CHECKING

from common.backends import generation_params, ignored_params, load_backend
from common.data import (
    DATASETS,
    DEFAULT_SEED,
    INSTRUCTION,
    MMLU_INSTRUCTION,
    cache_path,
    generation_tag,
    load_jsonl,
    load_questions,
)
from common.models import get_model, hf_ids
import torch
import transformers
from transformers import set_seed

if TYPE_CHECKING:
    from pathlib import Path

    from common.backends import Generation, GenerationParams

MODELS = hf_ids(None)  # short name -> Hugging Face id of every hf model in configs/registry/models.yaml
PRECISIONS = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

CACHE_VERSION = 3


def build_prompt(row: dict) -> str:
    """Return the user message sent to the model (the chat template is applied in generate_answers).

    Datasets that bring their own prompt (MMLU) are sent as the loader built it;
    free-text questions get our instruction.
    """
    if "prompt" in row:
        return row["prompt"]
    return f"{INSTRUCTION}\nQuestion: {row['question']}"


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen0.5b")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="triviaqa")
    parser.add_argument("--n", type=int, default=5, help="number of questions")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="cpu", help="cpu or mps (Apple GPU)")
    parser.add_argument(
        "--precision", choices=sorted(PRECISIONS), default=None, help="default: the model's entry in models.yaml"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace a finished cache made with other generation settings"
    )
    gen = parser.add_argument_group("generation (default: models.yaml, then the project defaults)")
    gen.add_argument("--temperature", type=float)
    gen.add_argument("--top-p", type=float)
    gen.add_argument("--top-k", type=int)
    gen.add_argument("--repetition-penalty", type=float)
    gen.add_argument("--max-new-tokens", type=int)
    gen.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    if args.precision is None:
        args.precision = get_model(args.model).precision
    return args


def run_params(args: argparse.Namespace) -> GenerationParams:
    """Generation parameters of this run: command line > models.yaml > project defaults."""
    return generation_params(
        get_model(args.model),
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
        num_samples=args.num_samples,
    )


def cache_tag(args: argparse.Namespace) -> str:
    """Generation tag of the cache file name: the settings that differ from the model's defaults (``""`` if none).

    A run with non-default settings writes ``<dataset>_<n>_gen-<tag>.jsonl`` and never
    overwrites or resumes the default cache (``common.data.generation_tag``).
    """
    defaults = generation_params(get_model(args.model)).as_dict()
    return generation_tag(run_params(args).as_dict(), defaults, args.seed)


def settings(args: argparse.Namespace) -> dict:
    """The settings that define a cache file; a resumed run must use the same ones."""
    return {
        "cache_version": CACHE_VERSION,
        "model": MODELS[args.model],
        "dataset": args.dataset,
        "n": args.n,
        "seed": args.seed,
        "precision": args.precision,
        "instruction": INSTRUCTION if args.dataset == "triviaqa" else f"{MMLU_INSTRUCTION} + LM-Polygraph prompt",
        "backend": get_model(args.model).backend,
        "model_registry_entry": args.model,
        "generation_params": run_params(args).as_dict(),
        "ignored_generation_params": sorted(ignored_params(get_model(args.model).backend)),
        "logprob_source": "raw_and_processed",
        "stop": "first newline or EOS; only tokens before the stop are scored",
    }


def cache_fields(greedy: Generation, samples: list[Generation]) -> dict:
    """The answer fields of one cache row: the v2 fields (processed values) plus the raw ones."""
    return {
        "greedy_answer": greedy.text,
        "greedy_ll_sum": greedy.ll_sum,
        "greedy_ll_mean": greedy.ll_mean,
        "greedy_token_logprobs": greedy.token_logprobs,
        "greedy_token_entropies": greedy.token_entropies,
        "samples": [s.text for s in samples],
        "samples_ll_mean": [s.ll_mean for s in samples],
        "samples_ll_sum": [s.ll_sum for s in samples],
        "greedy_ll_sum_raw": greedy.ll_sum_raw,
        "greedy_ll_mean_raw": greedy.ll_mean_raw,
        "greedy_token_logprobs_raw": greedy.token_logprobs_raw,
        "greedy_token_entropies_raw": greedy.token_entropies_raw,
        "samples_ll_mean_raw": [s.ll_mean_raw for s in samples],
        "samples_ll_sum_raw": [s.ll_sum_raw for s in samples],
    }


def check_resume(meta_path: Path, wanted: dict) -> None:
    """Stop if an unfinished run with different settings would be continued."""
    if not meta_path.exists():
        return
    old = json.loads(meta_path.read_text())["settings"]
    changed = {k: (old.get(k), v) for k, v in wanted.items() if old.get(k) != v}
    if changed:
        msg = f"{meta_path} was written with other settings {changed}; delete the .partial.jsonl to start over."
        raise SystemExit(msg)


def check_finished(out_path: Path, meta_path: Path, wanted: dict, *, overwrite: bool) -> None:
    """Stop before a finished cache is replaced by answers sampled with other generation settings.

    A finished cache keeps its name when it is rescored to v3, so an untagged run must not
    silently regenerate it with the new project defaults. Caches without recorded settings
    (before v3) count as different.
    """
    if not out_path.exists() or overwrite:
        return
    old = json.loads(meta_path.read_text())["settings"] if meta_path.exists() else {}
    recorded = old.get("generation_params")
    if recorded != wanted["generation_params"]:
        msg = (
            f"{out_path} exists and was generated with {recorded or 'unrecorded (pre-v3)'} generation settings, "
            f"not {wanted['generation_params']}. Set other values in the config (they give a tagged cache), "
            "or pass --overwrite to replace it."
        )
        raise SystemExit(msg)


def write_meta(meta_path: Path, run_settings: dict, extra: dict) -> None:
    """Write the meta file next to the cache."""
    meta = {"settings": run_settings, **extra}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Generate greedy answers and samples and write them as JSONL."""
    args = parse_args()
    model_name = MODELS[args.model]
    tag = cache_tag(args)
    out_path = cache_path(args.model, args.n, args.dataset, gen_tag=tag)
    partial_path = cache_path(args.model, args.n, args.dataset, suffix=".partial.jsonl", gen_tag=tag)
    meta_path = cache_path(args.model, args.n, args.dataset, suffix=".meta.json", gen_tag=tag)
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    run_settings = settings(args)
    check_finished(out_path, meta_path, run_settings, overwrite=args.overwrite)
    if partial_path.exists():
        check_resume(meta_path, run_settings)
    done = {row["id"] for row in load_jsonl(partial_path)} if partial_path.exists() else set()

    questions = load_questions(args.dataset, args.n, seed=args.seed)
    print(f"{model_name} on {args.dataset}: {len(questions)} questions, {len(done)} already done", flush=True)

    params = run_params(args)
    backend = load_backend(args.model, device=args.device, precision=args.precision)
    native = getattr(getattr(backend, "model", None), "generation_config", None)  # HF backend only
    environment = {
        "device": args.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "machine": platform.platform(),
        # the model's own sampling defaults, for reference; generation uses generation_params
        "model_generation_config": {
            k: getattr(native, k, None) for k in ("top_p", "top_k", "repetition_penalty", "do_sample")
        },
    }
    started = datetime.now(UTC).isoformat(timespec="seconds")
    write_meta(meta_path, run_settings, {"environment": environment, "started": started, "finished": None})

    start = time.time()
    n_new = 0
    for q in questions:
        if q["id"] in done:
            continue
        set_seed(args.seed + q["id"])  # reproducible samples per question
        prompt = build_prompt(q)
        greedy = backend.generate(prompt, params, n=1, do_sample=False)[0]
        samples = backend.generate(prompt, params, n=params.num_samples, do_sample=True)

        row = {
            "id": q["id"],
            "dataset": args.dataset,
            "question": q["question"],
            "aliases": q["aliases"],
            **cache_fields(greedy, samples),
            "model": model_name,
        }
        with partial_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n_new += 1
        print(f"[{q['id'] + 1}/{args.n}] {q['question'][:60]!r} -> {row['greedy_answer']!r}", flush=True)

    elapsed = time.time() - start
    n_rows = len(load_jsonl(partial_path))
    partial_path.replace(out_path)
    write_meta(
        meta_path,
        run_settings,
        {
            "environment": environment,
            "started": started,
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "seconds_per_question_last_run": round(elapsed / n_new, 2) if n_new else None,
        },
    )
    print(f"Done: {n_rows} rows -> {out_path} ({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
