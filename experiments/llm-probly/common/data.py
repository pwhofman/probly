"""Shared data helpers for the LLM-probly experiments.

Adapted from ``experiments/gemma/experiments/calibration/generate.py``
(``load_trivia_questions``) so that every team member loads exactly the
same TriviaQA questions in the same order.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any

from datasets import load_dataset

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

DATASET_NAME = "mandarjoshi/trivia_qa"
DATASET_CONFIG = "rc.nocontext"
DATASET_SPLIT = "validation"
DEFAULT_SEED = 42

# experiments/llm-probly/data
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_trivia_questions(num_questions: int, seed: int = DEFAULT_SEED) -> list[dict]:
    """Sample questions from the TriviaQA validation split.

    The same ``seed`` always gives the same questions in the same order, so
    the 5-question file is the first 5 questions of the 50-question file.

    Args:
        num_questions: How many questions to return.
        seed: Random seed for the shuffle.

    Returns:
        List of dicts with keys ``id``, ``question`` and ``aliases``. The
        canonical answer is always the first alias.
    """
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)  # noqa: S311 (not used for security)

    questions = []
    for qid, idx in enumerate(indices[:num_questions]):
        item = ds[idx]
        value = item["answer"]["value"]
        aliases = [value, *(a for a in item["answer"]["aliases"] if a != value)]
        questions.append({"id": qid, "question": item["question"], "aliases": aliases})
    return questions


def save_jsonl(rows: list[dict], path: str | Path) -> None:
    """Write one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


MMLU_NAME = "LM-Polygraph/mmlu"
MMLU_CONFIG = "continuation"  # 5-shot prompt per subject, at most 100 test questions per subject
MMLU_SPLIT = "test"
# Chat models otherwise start explaining ("Let's analyze each option...") and never reach a letter.
MMLU_INSTRUCTION = "Reply with only the letter (A, B, C or D) of the correct answer."
# Free-text questions (TriviaQA): sent before "Question: ...", by generate.py and decomposed SE.
INSTRUCTION = "Answer the following question with as few words as possible."


def load_mmlu_questions(num_questions: int, seed: int = DEFAULT_SEED) -> list[dict]:
    """Sample multiple-choice questions from LM-Polygraph's prepared MMLU.

    LM-Polygraph's ``continuation`` config stores, per question, a ready prompt
    (``input``: subject description, five solved examples, then the question
    with options A-D and an empty ``Answer:``) and the gold letter (``output``).
    That prompt is meant for base models, which simply continue with a letter.
    Instruct models treat it as a chat message and start explaining, so we put a
    one-line instruction (``MMLU_INSTRUCTION``) in front and otherwise keep it unchanged.

    Returns:
        Dicts with ``id``, ``question`` (only the last question block, for reading),
        ``prompt`` (the full prompt that is sent) and ``aliases`` (``[gold letter]``).
    """
    ds = load_dataset(MMLU_NAME, MMLU_CONFIG, split=MMLU_SPLIT)
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)  # noqa: S311 (not used for security)

    questions = []
    for qid, idx in enumerate(indices[:num_questions]):
        item = ds[idx]
        question = item["input"].rsplit("Q:", 1)[-1].removesuffix("Answer:").strip()
        prompt = f"{MMLU_INSTRUCTION}\n\n{item['input']}"
        questions.append({"id": qid, "question": question, "prompt": prompt, "aliases": [item["output"].strip()]})
    return questions


# Every dataset loader returns rows with ``id``, ``question`` and ``aliases``; a loader
# may add ``prompt`` when the dataset brings its own prompt (then it is sent as is).
DATASETS: dict[str, Callable[..., list[dict]]] = {
    "triviaqa": load_trivia_questions,
    "mmlu": load_mmlu_questions,
}


def load_questions(dataset: str, num_questions: int, seed: int = DEFAULT_SEED) -> list[dict]:
    """Load ``num_questions`` questions of a registered dataset."""
    if dataset not in DATASETS:
        msg = f"Unknown dataset {dataset!r}; known: {sorted(DATASETS)}"
        raise ValueError(msg)
    return DATASETS[dataset](num_questions, seed=seed)


GEN_PREFIX = "gen-"
"""Start of the generation tag in cache and results folder names, e.g. ``triviaqa_200_gen-t0.5``."""

_GEN_ABBREVIATIONS = {
    "temperature": "t",
    "top_p": "p",
    "top_k": "k",
    "repetition_penalty": "rp",
    "max_new_tokens": "len",
    "num_samples": "s",
    "seed": "seed",
}


def cache_path(model: str, n: int, dataset: str = "triviaqa", suffix: str = ".jsonl", gen_tag: str = "") -> Path:
    """Path of a cache file, e.g. ``data/qwen0.5b/triviaqa_200.jsonl`` (``suffix=".meta.json"`` for the meta file).

    Args:
        model: Short model name.
        n: Number of questions.
        dataset: Dataset name.
        suffix: File ending, ``.jsonl`` for the cache itself.
        gen_tag: Generation tag of a run with non-default generation settings
            (:func:`generation_tag`); empty for the defaults.

    Returns:
        The path, e.g. ``data/qwen0.5b/triviaqa_200_gen-t0.5.jsonl`` with ``gen_tag="t0.5"``.
    """
    name = f"{dataset}_{n}_{GEN_PREFIX}{gen_tag}" if gen_tag else f"{dataset}_{n}"
    return DATA_DIR / model / f"{name}{suffix}"


def generation_tag(params: Mapping[str, Any], defaults: Mapping[str, Any], seed: int) -> str:
    """Short tag of the generation settings that differ from the model's defaults.

    Args:
        params: The settings of the run (``GenerationParams.as_dict()``).
        defaults: The model's default settings (models.yaml, then the project defaults).
        seed: The run's seed.

    Returns:
        E.g. ``"t0.5-k20"`` for temperature 0.5 and top_k 20, ``""`` when nothing differs.
    """
    changed = {key: value for key, value in params.items() if defaults.get(key) != value}
    if seed != DEFAULT_SEED:
        changed["seed"] = seed
    return "-".join(f"{_GEN_ABBREVIATIONS.get(key, key)}{value:g}" for key, value in sorted(changed.items()))


def folder_gen_tag(folder: str) -> str:
    """Generation tag of a results folder name: ``triviaqa_200_gen-t0.5`` -> ``t0.5``, ``triviaqa_200`` -> ``""``."""
    last = folder.rsplit("_", 1)[-1]
    return last.removeprefix(GEN_PREFIX) if last.startswith(GEN_PREFIX) else ""


def load_data(model: str = "qwen0.5b", n: int = 50, dataset: str = "triviaqa") -> list[dict]:
    """Load the shared generated data, e.g. ``load_data("qwen0.5b", 200)``.

    Args:
        model: Sub-folder of ``data/`` (``"qwen0.5b"``, ``"qwen1.5b"``, ``"qwen3b"``, ...).
        n: Number of questions (``5``, ``50`` or ``200``).
        dataset: Dataset name (``"triviaqa"``).

    Returns:
        One dict per question, in ``id`` order.
    """
    return load_jsonl(cache_path(model, n, dataset))
