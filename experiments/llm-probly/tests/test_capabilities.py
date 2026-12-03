from __future__ import annotations

import json

from common.capabilities import ACCESS_SIGNALS, Cost, Signal, signals_for
from common.registry import ACCESS_LEVELS
import pytest


def test_access_levels_match_the_registry():
    # Same names and order as common/registry.py, so profiles keep working.
    assert tuple(ACCESS_SIGNALS) == ACCESS_LEVELS


def test_bundles_are_nested():
    # text_only ⊂ logprobs ⊂ white_box: a cheaper level never offers more.
    assert signals_for("text_only") < signals_for("logprobs") < signals_for("white_box")


def test_text_only_has_no_logprobs():
    assert Signal.TOKEN_LOGPROBS not in signals_for("text_only")
    assert Signal.FULL_DISTRIBUTION not in signals_for("logprobs")


def test_unknown_access_raises():
    with pytest.raises(ValueError, match="access must be one of"):
        signals_for("black_box")


def test_cost_total_sums_the_parts():
    assert Cost().total == 1  # greedy alone
    assert Cost(samples=10, nli=1).total == 12  # semantic entropy
    assert Cost(extra_calls=10).total == 11  # p_true_empirical: 10 judgments, not samples


def test_signals_serialize_as_plain_strings():
    assert json.dumps(sorted(signals_for("text_only"))) == '["chat", "sample_text", "text"]'
