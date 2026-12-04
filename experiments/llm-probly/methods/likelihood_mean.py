"""Likelihood baseline: how unlikely the model found its own greedy answer.

uncertainty = -mean token log likelihood of the greedy answer (length-normalised).
Reads the cache only, so it needs no model and costs nothing extra.
The summed version (no length normalisation) is the msp plugin.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from methods._cache_baselines import record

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
    values = [-row["greedy_ll_mean"] if row["greedy_token_logprobs"] else None for row in rows]
    return record(NAME, rows, values)
