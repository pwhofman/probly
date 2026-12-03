"""Model capabilities: which signals a backend provides and which signals a method needs.

A method declares the signals it reads (``MethodSpec.requires``); a backend declares
the signals it provides. The three access levels are named bundles of signals, so
``access="logprobs"`` keeps working everywhere.

Example::

    from common.capabilities import Signal, signals_for

    Signal.TOKEN_LOGPROBS in signals_for("text_only")  # False
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Signal(StrEnum):
    """One kind of information a model backend can return."""

    TEXT = "text"  # the greedy answer
    SAMPLE_TEXT = "sample_text"  # sampled answers
    CHAT = "chat"  # follow-up turns (self-evaluation prompts)
    TOKEN_LOGPROBS = "token_logprobs"  # noqa: S105 - LLM tokens, not a secret
    TOP_LOGPROBS = "top_logprobs"  # top-k alternatives at a position
    FULL_DISTRIBUTION = "full_distribution"  # whole next-token distribution
    PROMPT_SCORING = "prompt_scoring"  # log-probs of a given (teacher-forced) text
    HIDDEN_STATES = "hidden_states"  # declared, no extraction yet


_TEXT_ONLY = frozenset({Signal.TEXT, Signal.SAMPLE_TEXT, Signal.CHAT})
_LOGPROBS = _TEXT_ONLY | {Signal.TOKEN_LOGPROBS, Signal.TOP_LOGPROBS}
_WHITE_BOX = _LOGPROBS | {Signal.FULL_DISTRIBUTION, Signal.PROMPT_SCORING, Signal.HIDDEN_STATES}

ACCESS_SIGNALS: dict[str, frozenset[Signal]] = {
    "text_only": _TEXT_ONLY,
    "logprobs": _LOGPROBS,
    "white_box": _WHITE_BOX,
}


def signals_for(access: str) -> frozenset[Signal]:
    """Signals available at an access level.

    Raises:
        ValueError: If ``access`` is not a known level.
    """
    if access not in ACCESS_SIGNALS:
        msg = f"access must be one of {tuple(ACCESS_SIGNALS)}, got {access!r}"
        raise ValueError(msg)
    return ACCESS_SIGNALS[access]


@dataclass(frozen=True)
class Cost:
    """Cost per question in generation-pass equivalents, split by source."""

    greedy: float = 1
    samples: float = 0
    nli: float = 0
    extra_calls: float = 0

    @property
    def total(self) -> float:
        """Sum of the parts; equals the old single ``cost`` number."""
        return self.greedy + self.samples + self.nli + self.extra_calls
