"""Shared helpers for the baselines that only read the cache.

Not a plugin (the runner skips files that start with "_").

Log-prob source: cache v3 (and v2 caches after scripts/rescore_cache.py) stores raw log-probs and
entropies, from the model's own distribution, next to the processed ones (after temperature,
top-k/top-p and the repetition penalty; plan G1). A baseline reads the raw fields when every row
has them and the processed ones otherwise, never a mix within one file, and records which.
"""

from __future__ import annotations

import math

RAW = "raw"
PROCESSED = "processed"


def logprob_source(rows: list[dict]) -> str:
    """Return ``"raw"`` if every row has the raw log-prob fields, else ``"processed"``."""
    raw = bool(rows) and all(row.get("greedy_token_logprobs_raw") is not None for row in rows)
    return RAW if raw else PROCESSED


def field(name: str, source: str) -> str:
    """Return the cache field ``name`` in the given log-prob source (``<name>_raw`` for raw)."""
    return f"{name}_raw" if source == RAW else name


def record(
    name: str,
    rows: list[dict],
    values: list[float | None],
    seconds: float = 0.0,
    logprob_source: str | None = None,
) -> dict:
    """Build a score record from one value per row (higher = more uncertain).

    A row without a value (the greedy answer has no scored tokens) is marked
    failed and gets uncertainty 1.0, as CONTRACT.md rule 3 requires.
    ``logprob_source`` ("raw" or "processed") is stored when given.
    """
    clean = [v if v is not None and math.isfinite(v) else None for v in values]
    failed = [v is None for v in clean]
    out = {
        "method": name,
        "model": rows[0]["model"],
        "answer": "greedy",
        "ids": [row["id"] for row in rows],
        "uncertainty": [1.0 if v is None else float(v) for v in clean],
        "failed": failed,
        "seconds_per_question": seconds,
    }
    if logprob_source is not None:
        out["logprob_source"] = logprob_source
    return out
