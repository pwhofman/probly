"""Maximum sequence probability (MSP) baseline.

uncertainty = -sum of the token log probabilities of the greedy answer
            = -log P(greedy answer | question).
Same as lm-polygraph's MaximumSequenceProbability. Reads the cache only.
Unlike likelihood_mean it is not length-normalised, so longer answers look
more uncertain.
Reads the raw log-prob fields when every row has them, else the processed ones
(see methods/_cache_baselines.py); the record stores which in logprob_source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from methods._cache_baselines import field, logprob_source, record

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "msp"


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Uncertainty = minus the log probability of the whole greedy answer."""
    source = logprob_source(rows)
    key = field("greedy_token_logprobs", source)
    values = [-sum(r[key]) if r[key] else None for r in rows]
    return record(NAME, rows, values, logprob_source=source)
