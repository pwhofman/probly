"""Tests for common/support.py (support level per method-model pair)."""

from __future__ import annotations

import json

import cli
from common import data, io, support
from common.registry import REGISTRY
import pytest

from scripts import report

MODEL = "m"
MODEL_ID = "Org/Tiny-Model"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Empty data/ and results/ folders; meta version 3 is not implemented yet."""
    data_dir, results = tmp_path / "data", tmp_path / "results"
    (data_dir / MODEL).mkdir(parents=True)
    results.mkdir()
    monkeypatch.setattr(data, "DATA_DIR", data_dir)
    monkeypatch.setattr(io, "RESULTS_ROOT", results)
    monkeypatch.setattr(support, "_meta_v3_exists", lambda: False)
    return data_dir, results


def make_run(world, n=20, version=2, dataset="triviaqa"):
    """A generation cache with n labelled rows and its meta file; returns the run folder name."""
    data_dir, _ = world
    rows = [{"id": i, "correct": i % 2 == 0} for i in range(n)]
    (data_dir / MODEL / f"{dataset}_{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"settings": {"cache_version": version, "dataset": dataset, "n": n}}
    (data_dir / MODEL / f"{dataset}_{n}.meta.json").write_text(json.dumps(meta))
    return f"{dataset}_{n}"


def write_result(world, run, method, n, failed=0, in_summary=True, **extra):
    _, results = world
    folder = results / MODEL / run
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "method": method,
        "model": MODEL_ID,
        "answer": "greedy",
        "ids": list(range(n)),
        "uncertainty": [1.0] * failed + [0.3] * (n - failed),
        "failed": [True] * failed + [False] * (n - failed),
        "seconds_per_question": 0.0,
        **extra,
    }
    (folder / f"{method}.json").write_text(json.dumps(record))
    if in_summary:
        summary = folder / "summary.md"
        old = summary.read_text() if summary.exists() else "| method |\n|---|\n"
        summary.write_text(old + f"| {method} | 0.7 |\n")


def test_no_result_file_is_level_0(world):
    run = make_run(world)
    pair = support.pair_support(MODEL, run, "msp")
    assert (pair.level, pair.cell, pair.checks) == (0, "0", {})
    assert "no result file" in support.explain(pair)


def test_pending_meta_keeps_level_0_and_shows_the_ceiling(world):
    run = make_run(world, n=20)
    write_result(world, run, "msp", 20)
    pair = support.pair_support(MODEL, run, "msp")
    assert pair.level == 0
    assert pair.pending_only
    assert pair.ceiling == 2  # level 3 needs >= 200 questions: a failed check caps it
    assert pair.cell == "0 (2)"


def test_all_checks_pass_gives_level_3(world):
    run = make_run(world, n=200, version=3)
    write_result(world, run, "msp", 200)
    support.record_check(MODEL, "logprob_agreement", passed=True, value=3e-5, source="test")
    support.record_check(MODEL, "label_check:triviaqa", passed=True, value=0.025, source="test")
    pair = support.pair_support(MODEL, run, "msp")
    assert (pair.level, pair.cell, pair.blocking) == (3, "3", [])


def test_mmlu_labels_need_no_hand_check(world):
    run = make_run(world, n=200, version=3, dataset="mmlu")
    write_result(world, run, "msp", 200)
    support.record_check(MODEL, "logprob_agreement", passed=True)
    assert support.pair_support(MODEL, run, "msp").level == 3


def test_too_many_failed_questions_cap_at_0(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "msp", 20, failed=2)  # 10 % > 5 %
    pair = support.pair_support(MODEL, run, "msp")
    assert (pair.level, pair.ceiling, pair.cell) == (0, 0, "0")


def test_old_cache_fails_once_meta_v3_exists(world, monkeypatch):
    monkeypatch.setattr(support, "_meta_v3_exists", lambda: True)
    run = make_run(world, n=20, version=2)
    write_result(world, run, "msp", 20)
    meta = next(c for c in support.pair_support(MODEL, run, "msp").checks[1] if c.name == "meta_v3")
    assert meta.status == "fail"
    assert "rescore" in meta.detail


def test_p_true_checks_coverage_and_sanity(world):
    _, results = world
    run = make_run(world, n=20, version=3)
    write_result(world, run, "p_true_zeroshot", 20, coverage=[0.95] * 20, probability=True)
    pair = support.pair_support(MODEL, run, "p_true_zeroshot")
    assert pair.level == 1
    assert {c.name: c.status for c in pair.checks[2]} == {"coverage": "pass", "sanity_auroc:p_true_zeroshot": "pending"}

    (results / "sanity").mkdir()
    (results / "sanity" / "p_true_zeroshot_Tiny-Model.json").write_text(json.dumps({"auroc": 0.6}))
    sanity = support.pair_support(MODEL, run, "p_true_zeroshot").checks[2][1]
    assert (sanity.status, sanity.detail) == ("fail", "0.600, needs > 0.8")

    support.record_check(MODEL, "sanity_auroc:p_true_zeroshot", passed=True, value=0.9, source="rerun")
    assert support.pair_support(MODEL, run, "p_true_zeroshot").checks[2][1].status == "pass"  # the record wins


def test_low_coverage_fails(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "p_true_zeroshot", 20, coverage=[0.5] * 20, probability=True)
    coverage = support.pair_support(MODEL, run, "p_true_zeroshot").checks[2][0]
    assert coverage.status == "fail"


def test_parse_rate_from_parsed_fraction_or_failed(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "p_true_empirical", 20, parsed_fraction=[0.9] * 20, probability=True)
    write_result(world, run, "verbalized_2s", 20, failed=0, probability=True)
    empirical = support.pair_support(MODEL, run, "p_true_empirical").checks[2]
    verbalized = support.pair_support(MODEL, run, "verbalized_2s").checks[2]
    assert [c.status for c in empirical] == ["fail"]
    assert [c.status for c in verbalized] == ["pass"]


def test_semantic_methods_need_the_probe_record_of_their_own_semantic_model(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "num_semantic_sets", 20, nli="embedding-all-mpnet-base-v2@0.9")
    names = [c.name for c in support.pair_support(MODEL, run, "num_semantic_sets").checks[2]]
    assert names == ["semantic_probe:embedding-all-mpnet-base-v2@0.9"]  # review #144: not deberta-large

    support.record_semantic_probe("deberta-large", passed=True, source="test")  # another semantic model
    assert support.pair_support(MODEL, run, "num_semantic_sets").level == 1
    path = support.record_semantic_probe("embedding-all-mpnet-base-v2@0.9", passed=True, source="test")
    assert path.name == "semantic_models.json"  # one shared file for every LLM
    assert support.pair_support(MODEL, run, "num_semantic_sets").level == 2


def test_semantic_record_without_a_tag_stays_pending(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "num_semantic_sets", 20)
    (check,) = support.pair_support(MODEL, run, "num_semantic_sets").checks[2]
    assert (check.name, check.status) == ("semantic_probe", "pending")


def test_method_without_a_check_stays_pending(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "lexical_similarity", 20)
    (check,) = support.pair_support(MODEL, run, "lexical_similarity").checks[2]
    assert (check.name, check.status) == ("correctness", "pending")


def test_a_record_that_breaks_the_contract_is_level_0(world):
    run = make_run(world, n=20, version=3)
    write_result(world, run, "msp", 19)  # ids do not match the cache
    pair = support.pair_support(MODEL, run, "msp")
    assert pair.level == 0
    assert pair.checks[1][0].name == "contract"


@pytest.mark.usefixtures("world")
def test_record_check_overwrites_and_keeps_other_checks():
    support.record_check(MODEL, "a", passed=False)
    support.record_check(MODEL, "b", passed=True, value=1.0)
    path = support.record_check(MODEL, "a", passed=True, source="second run")
    records = support.load_records(MODEL)
    assert path.name == f"{MODEL}.json"
    assert records["a"]["passed"] is True
    assert records["a"]["source"] == "second run"
    assert records["b"]["value"] == 1.0


def test_matrix_markdown_and_open_checks(world):
    run = make_run(world, n=20)
    write_result(world, run, "msp", 20)
    pairs = support.support_matrix(run)
    assert len(pairs) == len(REGISTRY)
    header, rows = support.matrix_table(pairs)
    assert header == ["method", MODEL]
    assert dict(rows)["msp"] == "0 (2)"
    assert dict(rows)["semantic_entropy"] == "0"
    text = support.to_markdown(pairs, run)
    assert "Only the first number is claimed." in text
    assert "level 1: meta_v3 (pending): 1 pairs" in text


@pytest.mark.parametrize("run", ["triviaqa", "x_y"])
def test_parse_folder_rejects_non_runs(run):
    with pytest.raises(ValueError, match="not a run folder"):
        support.parse_folder(run)


def test_parse_folder():
    assert support.parse_folder("triviaqa_200_embedding") == ("triviaqa", 200, "embedding")


def test_cli_support_on_the_stored_results(capsys):
    cli.main(["support"])
    out = capsys.readouterr().out
    assert "## Support levels on triviaqa_200" in out
    assert "| semantic_entropy |" in out
    cli.main(["support", "--explain", "qwen0.5b:p_true_empirical"])
    assert "parse_rate" in capsys.readouterr().out


def test_report_has_the_support_section():
    header, cells, open_lines = report.support_section()
    assert header[0] == "method"
    assert len(cells) == len(REGISTRY)
    assert open_lines[0] == "Checks not passed yet:"


def test_readme_claim_never_exceeds_the_proved_level(world, tmp_path):
    run = make_run(world, n=20)
    write_result(world, run, "msp", 20)
    write_result(world, run, "verbalized_2s", 20, failed=2)
    pairs = support.support_matrix(run)
    claim = support.readme_claim(pairs, run)
    assert "2 method-model pairs have a result; none is proved at level 1 or above yet." in claim
    assert "Validation pending for:" in claim
    assert "meta_v3" in claim
    assert "caps 2 pairs below level 3" in claim  # msp: 20 questions; verbalized_2s: 10 % failed

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{support.README_START}\nold\n{support.README_END}\nend\n")
    assert support.update_readme(readme, claim) is True
    assert support.update_readme(readme, claim) is False  # same text: no change
    assert readme.read_text() == f"intro\n{support.README_START}\n{claim}\n{support.README_END}\nend\n"
    readme.write_text("no block")
    with pytest.raises(ValueError, match="no block"):
        support.update_readme(readme, claim)
