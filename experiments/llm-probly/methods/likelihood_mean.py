"""Likelihood baseline: how unlikely the model found its own greedy answer.

uncertainty = -mean token log likelihood of the greedy answer (length-normalised).
Reads the cache only, so it needs no model and costs nothing extra.
The summed version (no length normalisation) is the msp plugin.
Reads the raw log-prob fields when every row has them, else the processed ones
(see methods/_cache_baselines.py); the record stores which in logprob_source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from methods._cache_baselines import field, logprob_source, record

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "likelihood_mean"


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Uncertainty = minus the mean log likelihood of the greedy answer.

    An answer without scored tokens is failed (``record``), not scored as certain.
    """
    source = logprob_source(rows)
    mean, tokens = field("greedy_ll_mean", source), field("greedy_token_logprobs", source)
    values = [-row[mean] if row[tokens] else None for row in rows]
    return record(NAME, rows, values, logprob_source=source)
