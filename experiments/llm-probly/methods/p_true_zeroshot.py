"""Zero-shot p(True): ask the model whether its own greedy answer is true.

Thin wrapper around probly's ``HFSelfEvaluator`` in plain_ab mode (written in week 1, in the library since week 3).
Uncertainty = 1 - p_true (score contract rule 1). A row with coverage below MIN_COVERAGE is failed.
Also stores coverage = P(A) + P(B) per question, to check that the model
really answers with A/B.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

from probly.representer.self_evaluation.huggingface import HFSelfEvaluator

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "p_true_zeroshot"
MODE = "plain_ab"
BATCH_SIZE = 8
MIN_COVERAGE = 0.5
"""Below this, most of the mass is not on A/B, so p_true is not trusted (failed row)."""


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Score the greedy answer of every row with zero-shot p(True)."""
    if model is None or tok is None:
        msg = f"{NAME} needs the model (needs_model=True in common/registry.py)"
        raise ValueError(msg)

    evaluator = HFSelfEvaluator(model, tok, mode=MODE, batch_size=BATCH_SIZE, min_coverage=MIN_COVERAGE)
    start = time.perf_counter()
    result = evaluator.evaluate([row["question"] for row in rows], [row["greedy_answer"] for row in rows])
    seconds = (time.perf_counter() - start) / len(rows)

    ok = [math.isfinite(p) for p in result.p_true]
    uncertainty = [1.0 - p if good else 1.0 for p, good in zip(result.p_true, ok, strict=True)]  # rule 3: failed -> 1.0

    return {
        "method": NAME,
        "model": rows[0]["model"],
        "answer": "greedy",
        "probability": True,  # uncertainty = 1 - probability, so summary.py computes ECE
        "mode": MODE,
        "min_coverage": MIN_COVERAGE,
        "coverage": result.coverage.tolist(),
        "ids": [row["id"] for row in rows],
        "uncertainty": uncertainty,
        "failed": [not good for good in ok],
        "seconds_per_question": seconds,
    }
