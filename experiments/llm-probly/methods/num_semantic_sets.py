"""Number of semantic sets: how many meaning clusters the samples form.

Counts the clusters of probly's greedy NLI clusterer (the clusters semantic
entropy uses), read from the shared NLI matrix. Follows LM-Polygraph's
NumSemSets (Lin et al., 2024). Higher = more uncertain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from methods._graph_common import score_rows

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "num_semantic_sets"


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Score every row from the shared NLI matrix (see methods/_graph_common.py)."""
    return score_rows(rows, NAME)
