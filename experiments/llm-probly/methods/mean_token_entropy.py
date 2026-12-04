"""Mean token entropy baseline.

uncertainty = mean entropy of the model's next-token distribution over the
tokens of the greedy answer (cache field greedy_token_entropies, or its _raw version).
Same as lm-polygraph's MeanTokenEntropy. Reads the cache only.
Unlike MSP it looks at the whole distribution at every step, not only at the
token that was chosen.
Reads the raw log-prob fields when every row has them, else the processed ones
(see methods/_cache_baselines.py); the record stores which in logprob_source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from methods._cache_baselines import field, logprob_source, record

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "mean_token_entropy"


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Uncertainty = mean token entropy of the greedy answer."""
    source = logprob_source(rows)
    key = field("greedy_token_entropies", source)
    values = []
    for r in rows:
        ents = r[key]
        values.append(sum(ents) / len(ents) if ents else None)
    return record(NAME, rows, values, logprob_source=source)
