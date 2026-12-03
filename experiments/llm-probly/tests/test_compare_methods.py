"""Tests for scripts/compare_methods.py (cli compare-methods)."""

from __future__ import annotations

import json

from common.data import cache_path, load_jsonl
import pytest

from scripts import compare_methods

RUN = "qwen0.5b/triviaqa_5"


@pytest.fixture
def results(tmp_path):
    """Three method files for the 5-question cache in a temporary results folder."""
    ids = [row["id"] for row in load_jsonl(cache_path("qwen0.5b", 5))]
    folder = tmp_path / RUN
    folder.mkdir(parents=True)
    records = {
        "msp": ([0.1, 2.0, 0.5, 3.0, 0.2], [False] * 5, False),
        "semantic_entropy": ([1.0, 1.5, 0.3, 1.0, 0.1], [True, False, False, True, False], False),
        "p_true_zeroshot": ([0.2, 0.9, 0.4, 0.8, 0.1], [False] * 5, True),
    }
    for name, (u, failed, probability) in records.items():
        record = {
            "method": name,
            "model": "m",
            "answer": "greedy",
            "ids": ids,
            "uncertainty": u,
            "failed": failed,
            "seconds_per_question": 0.0,
            "probability": probability,
        }
        (folder / f"{name}.json").write_text(json.dumps(record))
    (folder / "msp_details.json").write_text("{}")  # not a method file
    return tmp_path


def test_load_run_reads_every_method_file(results):
    correct, records = compare_methods.load_run(RUN, None, results_root=results)
    assert len(correct) == 5
    assert sorted(records) == ["msp", "p_true_zeroshot", "semantic_entropy"]


def test_load_run_rejects_missing_or_single_methods(results):
    with pytest.raises(ValueError, match="no result file"):
        compare_methods.load_run(RUN, ["msp", "nope"], results_root=results)
    with pytest.raises(ValueError, match="at least two"):
        compare_methods.load_run(RUN, ["msp"], results_root=results)


def test_tables(results):
    correct, records = compare_methods.load_run(RUN, None, results_root=results)
    metrics = compare_methods.metrics_table(correct, records, n_boot=50)
    assert list(metrics["method"]) == sorted(metrics["method"], key=lambda m: -metrics.set_index("method").auroc[m])
    by_name = metrics.set_index("method")
    assert by_name.loc["semantic_entropy", "n_failed"] == 2
    assert by_name["ece"].notna().tolist() == [name == "p_true_zeroshot" for name in by_name.index]

    order = list(metrics["method"])
    pairs = compare_methods.pairwise_table(correct, records, order, n_boot=50)
    assert pairs.shape == (3, 3)
    assert all(pairs.loc[m, m] == "-" for m in order)
    a, b = order[0], order[1]
    assert pairs.loc[a, b].split()[0] == f"{-float(pairs.loc[b, a].split()[0]):+.3f}"  # antisymmetric

    text = compare_methods.report(RUN, metrics, pairs, "auroc")
    assert "## Pairwise AUROC" in text
    assert "auroc [95 % CI]" in text


def test_parse_run_accepts_a_semantic_suffix():
    from scripts.diff_methods import parse_run  # noqa: PLC0415

    assert parse_run("qwen1.5b/triviaqa_200_embedding") == ("qwen1.5b", "triviaqa", 200)
    with pytest.raises(ValueError, match="run must look like"):
        parse_run("qwen1.5b/triviaqa")
