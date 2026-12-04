"""Tests for the cache-only baselines: msp, mean_token_entropy, lexical_similarity."""

from __future__ import annotations

from typing import Any

from common.io import validate_scores
from common.registry import get
from methods import lexical_similarity, likelihood_mean, mean_token_entropy, msp
import pytest


def row(i, logprobs, entropies, samples=("Paris",) * 10):
    return {
        "id": i,
        "model": "test/model",
        "greedy_token_logprobs": list(logprobs),
        "greedy_token_entropies": list(entropies),
        "samples": list(samples),
    }


ROWS = [
    row(0, [-0.1, -0.1], [0.2, 0.4]),  # confident
    row(1, [-2.0, -1.0], [1.5, 2.5], samples=["Paris", "Berlin", "a city in France"] + ["Rome"] * 7),  # unsure
    row(2, [], []),  # no scored tokens -> failed
]


@pytest.mark.parametrize("plugin", [msp, mean_token_entropy, lexical_similarity])
def test_record_follows_contract(plugin):
    rec = plugin.score(ROWS)
    assert validate_scores(rec, expected_ids=[0, 1, 2]) == []
    assert rec["method"] == plugin.NAME
    assert not get(plugin.NAME).needs_model


def test_values():
    assert msp.score(ROWS)["uncertainty"][:2] == pytest.approx([0.2, 3.0])
    assert mean_token_entropy.score(ROWS)["uncertainty"][:2] == pytest.approx([0.3, 2.0])


@pytest.mark.parametrize("plugin", [msp, mean_token_entropy])
def test_unsure_answer_is_more_uncertain(plugin):
    u = plugin.score(ROWS)["uncertainty"]
    assert u[1] > u[0]


@pytest.mark.parametrize("plugin", [msp, mean_token_entropy])
def test_empty_answer_is_failed(plugin):
    rec = plugin.score(ROWS)
    assert rec["failed"] == [False, False, True]
    assert rec["uncertainty"][2] == 1.0


def test_likelihood_mean_empty_answer_is_failed():
    rows = [
        {"id": 0, "model": "test/model", "greedy_ll_mean": -0.5, "greedy_token_logprobs": [-0.4, -0.6]},
        {"id": 1, "model": "test/model", "greedy_ll_mean": 0.0, "greedy_token_logprobs": []},  # empty answer
    ]
    rec = likelihood_mean.score(rows)
    assert rec["uncertainty"] == pytest.approx([0.5, 1.0])
    assert rec["failed"] == [False, True]


def test_rouge_l():
    assert lexical_similarity.rouge_l("Paris", "paris.") == 1.0
    assert lexical_similarity.rouge_l("Paris", "Berlin") == 0.0
    assert lexical_similarity.rouge_l("", "Paris") == 0.0  # an empty answer shares no words
    # LCS of "the city of paris" and "paris city" is 1 word -> P=1/2, R=1/4
    assert lexical_similarity.rouge_l("the city of paris", "paris city") == pytest.approx(2 * 0.5 * 0.25 / 0.75)


def test_identical_samples_are_least_uncertain():
    u = lexical_similarity.score(ROWS)["uncertainty"]
    assert u[0] == pytest.approx(-1.0)
    assert u[1] > u[0]


def test_msp_is_the_summed_log_likelihood():
    # The scripts/baseline_likelihood.py "likelihood_sum" was dropped as a duplicate of msp (#98); keep it so.
    rows: list[dict[str, Any]] = [
        {"id": 0, "model": "m", "greedy_token_logprobs": [-0.5, -1.0, -0.25], "greedy_ll_sum": -1.75},
        {"id": 1, "model": "m", "greedy_token_logprobs": [-2.0], "greedy_ll_sum": -2.0},
    ]
    assert msp.score(rows)["uncertainty"] == pytest.approx([-r["greedy_ll_sum"] for r in rows])


def raw_row(i, logprobs, entropies, raw_logprobs, raw_entropies):
    """A cache v3 row: processed fields plus raw fields with other values."""
    r = row(i, logprobs, entropies)
    r["greedy_ll_mean"] = sum(logprobs) / len(logprobs) if logprobs else 0.0
    r["greedy_token_logprobs_raw"] = list(raw_logprobs)
    r["greedy_token_entropies_raw"] = list(raw_entropies)
    r["greedy_ll_mean_raw"] = sum(raw_logprobs) / len(raw_logprobs) if raw_logprobs else 0.0
    return r


V3_ROWS = [
    raw_row(0, [-0.1, -0.1], [0.2, 0.4], [-0.5, -0.3], [1.0, 2.0]),
    raw_row(1, [-2.0, -1.0], [1.5, 2.5], [-1.0, -1.0], [0.5, 0.5]),
    raw_row(2, [], [], [], []),  # empty answer -> failed in both sources
]


def test_raw_fields_are_read_when_every_row_has_them():
    assert msp.score(V3_ROWS)["uncertainty"] == pytest.approx([0.8, 2.0, 1.0])
    assert likelihood_mean.score(V3_ROWS)["uncertainty"] == pytest.approx([0.4, 1.0, 1.0])
    assert mean_token_entropy.score(V3_ROWS)["uncertainty"] == pytest.approx([1.5, 0.5, 1.0])
    for plugin in (msp, likelihood_mean, mean_token_entropy):
        rec = plugin.score(V3_ROWS)
        assert rec["logprob_source"] == "raw"
        assert rec["failed"] == [False, False, True]
        assert validate_scores(rec, expected_ids=[0, 1, 2]) == []


def test_v2_rows_keep_the_processed_numbers():
    rows = [dict(r, greedy_ll_mean=ll_mean) for r, ll_mean in zip(ROWS, [-0.1, -1.5, 0.0], strict=True)]
    assert msp.score(rows)["uncertainty"][:2] == pytest.approx([0.2, 3.0])
    assert likelihood_mean.score(rows)["uncertainty"][:2] == pytest.approx([0.1, 1.5])
    assert mean_token_entropy.score(rows)["uncertainty"][:2] == pytest.approx([0.3, 2.0])
    for plugin in (msp, likelihood_mean, mean_token_entropy):
        assert plugin.score(rows)["logprob_source"] == "processed"


def test_a_file_with_some_raw_rows_is_read_processed_only():
    mixed = [V3_ROWS[0], ROWS[1]]  # second row has no raw fields
    mixed[1] = dict(mixed[1], greedy_ll_mean=-1.5)
    rec = msp.score(mixed)
    assert rec["logprob_source"] == "processed"
    assert rec["uncertainty"] == pytest.approx([0.2, 3.0])  # processed values of both rows
