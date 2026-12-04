"""Verbalized confidence, two-stage (2S): the model states its confidence as a number.

After the model's own answer, ask "How confident are you that your answer is correct? Reply with
only a number between 0 and 100." and read the number in the reply (a stated fraction or
percentage first, see common/verbalized.parse_confidence).

Wraps common/verbalized.verbalized_2s() with scale=100 (written in week 1, moved out of scripts/ in week 3).
Greedy decoding (do_sample=False), so no seed is needed. 1 short model call per question.
Uncertainty = 1 - confidence; if no number can be read: uncertainty 1.0, failed (contract rule 3).
Also stores the raw reply per question, to check parsing and how many distinct numbers the model uses.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from common.verbalized import verbalized_2s

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "verbalized_2s"
SCALE = 100  # the week 1 run on real data used 0-100


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Score the greedy answer of every row with verbalized confidence."""
    if model is None or tok is None:
        msg = f"{NAME} needs the model (needs_model=True in common/registry.py)"
        raise ValueError(msg)

    uncertainty, failed, replies = [], [], []
    start = time.perf_counter()
    for row in rows:
        confidence, no_number, reply = verbalized_2s(model, tok, row["question"], row["greedy_answer"], scale=SCALE)
        uncertainty.append(1.0 if no_number else 1.0 - confidence)  # contract rule 3
        failed.append(no_number)
        replies.append(reply)
    seconds = (time.perf_counter() - start) / len(rows)

    return {
        "method": NAME,
        "model": rows[0]["model"],
        "answer": "greedy",
        "probability": True,  # uncertainty = 1 - probability, so summary.py computes ECE
        "scale": SCALE,
        "replies": replies,
        "ids": [row["id"] for row in rows],
        "uncertainty": uncertainty,
        "failed": failed,
        "seconds_per_question": seconds,
        "model_calls_per_question": 1,
    }
