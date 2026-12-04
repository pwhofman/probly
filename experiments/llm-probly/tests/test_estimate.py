"""Tests for the time estimate and the run limits (common/estimate.py, run_benchmark, cli plan)."""

from __future__ import annotations

import argparse
import json

import cli
from common import data, io
from common.config import expand
from common.estimate import RunEstimate, check_limit, estimate_runs, format_seconds
from common.registry import REGISTRY
import pytest

from scripts import run_benchmark

BASE = {"model": "m", "dataset": "triviaqa", "n": 10}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Empty data/ and results/ folders in tmp_path."""
    data_dir, results = tmp_path / "data", tmp_path / "results"
    data_dir.mkdir()
    results.mkdir()
    monkeypatch.setattr(data, "DATA_DIR", data_dir)
    monkeypatch.setattr(io, "RESULTS_ROOT", results)
    return data_dir, results


def write_meta(data_dir, model, dataset, n, seconds, device="cpu"):
    folder = data_dir / model
    folder.mkdir(exist_ok=True)
    meta = {
        "settings": {"dataset": dataset, "n": n, "precision": "float32"},
        "environment": {"device": device},
        "seconds_per_question_last_run": seconds,
    }
    (folder / f"{dataset}_{n}.meta.json").write_text(json.dumps(meta))


def write_result(results, model, run, method, seconds):
    folder = results / model / run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{method}.json").write_text(json.dumps({"seconds_per_question": seconds}))


def one(config_changes=None, methods=("msp",)):
    (config,) = expand({**BASE, **(config_changes or {})})
    return config, {name: REGISTRY[name] for name in methods}


def test_generation_uses_the_same_dataset_first(folders):
    data_dir, results = folders
    write_meta(data_dir, "m", "mmlu", 200, 9.0)
    write_meta(data_dir, "m", "triviaqa", 5, 2.0)
    write_result(results, "m", "triviaqa_5", "msp", 0.0)
    (estimate,) = estimate_runs([one()])
    assert estimate.generation == pytest.approx(20.0)
    assert estimate.total == pytest.approx(20.0)


def test_shared_cache_is_paid_once_and_existing_work_is_free(folders):
    data_dir, results = folders
    write_meta(data_dir, "m", "triviaqa", 5, 2.0)
    write_result(results, "m", "triviaqa_10", "msp", 0.0)
    first, second = estimate_runs([one(), one(methods=("msp", "dummy_random"))])
    assert first.generation == pytest.approx(20.0)
    assert second.generation == 0.0
    assert second.methods == 0.0  # dummy_random never ran, but it only reads the cache


def test_a_model_method_without_any_timing_is_unknown(folders):
    data_dir, _ = folders
    write_meta(data_dir, "m", "triviaqa", 5, 1.0)
    (estimate,) = estimate_runs([one(methods=("p_true_zeroshot",))])
    assert estimate.methods is None


def test_methods_use_own_timing_then_slowest_other_model(folders):
    data_dir, results = folders
    write_meta(data_dir, "m", "triviaqa", 5, 1.0)
    write_result(results, "a", "triviaqa_200", "p_true_zeroshot", 0.5)
    write_result(results, "b", "triviaqa_200", "p_true_zeroshot", 2.0)
    write_result(results, "m", "triviaqa_200", "msp", 0.1)
    (estimate,) = estimate_runs([one(methods=("msp", "p_true_zeroshot"))])
    assert estimate.methods == pytest.approx(10 * (0.1 + 2.0))
    assert any("slowest other model" in note for note in estimate.notes)


def test_force_counts_existing_results(folders):
    data_dir, results = folders
    write_meta(data_dir, "m", "triviaqa", 5, 1.0)
    write_result(results, "m", "triviaqa_10", "msp", 0.3)
    assert estimate_runs([one()])[0].methods == 0.0
    assert estimate_runs([one()], force=True)[0].methods == pytest.approx(3.0)


def test_unknown_parts_make_the_total_unknown(folders):
    _, results = folders
    write_result(results, "m", "triviaqa_10", "semantic_entropy", 0.0)
    (estimate,) = estimate_runs([one(methods=("semantic_entropy",))])
    assert estimate.generation is None  # no .meta.json for model m
    assert estimate.nli is None  # no NLI cache with this setup
    assert estimate.total is None


def test_check_limit():
    ok = RunEstimate("r", 100.0, 0.0, 0.0, ())
    unknown = RunEstimate("u", None, 0.0, 0.0, ())
    assert check_limit([ok], max_hours=1, max_runs=1) is None
    assert "max_runs=1" in str(check_limit([ok, ok], max_hours=1, max_runs=1))
    assert "max_hours=0.01" in str(check_limit([ok], max_hours=0.01, max_runs=1))
    assert "cannot be checked" in str(check_limit([unknown], max_hours=1, max_runs=1))


@pytest.mark.parametrize(("seconds", "text"), [(None, "unknown"), (40, "40 s"), (720, "12 min"), (3900, "1 h 05 min")])
def test_format_seconds(seconds, text):
    assert format_seconds(seconds) == text


def test_limit_keys_take_single_positive_values():
    assert expand(BASE)[0]["max_hours"] == 2.0
    with pytest.raises(ValueError, match="single value"):
        expand({**BASE, "max_hours": [1, 2]})
    with pytest.raises(ValueError, match="max_runs"):
        expand({**BASE, "max_runs": 0})


def sweep_args(tmp_path, text, **kwargs):
    path = tmp_path / "sweep.yaml"
    path.write_text(text)
    defaults = {"methods": None, "skip_model_methods": False, "force": False, "semantic_backend": None}
    return argparse.Namespace(config=str(path), **(defaults | kwargs))


def test_run_does_every_run_of_a_sweep_within_the_limits(tmp_path, monkeypatch):
    done = []
    monkeypatch.setattr(run_benchmark, "run_one", lambda config, *_: done.append(config["n"]))
    monkeypatch.setattr(run_benchmark, "estimate_runs", lambda *_, **__: [RunEstimate("r", 1.0, 0, 0, ())] * 2)
    run_benchmark.run(sweep_args(tmp_path, "model: qwen0.5b\ndataset: triviaqa\nn: [5, 7]\nmethods: [msp]\n"))
    assert done == [5, 7]


def test_run_over_the_limit_does_nothing(tmp_path, monkeypatch):
    done = []
    monkeypatch.setattr(run_benchmark, "run_one", lambda config, *_: done.append(config["n"]))
    monkeypatch.setattr(run_benchmark, "estimate_runs", lambda *_, **__: [RunEstimate("r", 7200.0, 0, 0, ())] * 2)
    args = sweep_args(tmp_path, "model: qwen0.5b\ndataset: triviaqa\nn: [5, 7]\nmax_hours: 3\n")
    with pytest.raises(SystemExit, match="more than max_hours=3"):
        run_benchmark.run(args)
    assert done == []

    args.no_limit = True  # --no-limit starts anyway
    run_benchmark.run(args)
    assert done == [5, 7]

    args.no_limit, args.max_hours = False, 5.0  # --max-hours overrides the config
    run_benchmark.run(args)
    assert done == [5, 7, 5, 7]


def test_existing_cache_is_not_generated_again(monkeypatch):
    def no_scripts(*args: str) -> None:
        raise AssertionError(args)

    monkeypatch.setattr(run_benchmark, "run_script", no_scripts)
    rows = run_benchmark.prepare_data({"model": "qwen0.5b", "dataset": "triviaqa", "n": 5})
    assert len(rows) == 5


def test_cli_plan_shows_the_estimate_and_the_limit(tmp_path, capsys):
    path = tmp_path / "plan.yaml"
    path.write_text("model: qwen0.5b\ndataset: triviaqa\nn: 5\nmethods: [msp, dummy_random]\nmax_runs: 1\n")
    cli.main(["plan", "--config", str(path)])
    out = capsys.readouterr().out
    assert "estimate: 1 run(s)" in out
    assert "within the limits" in out

    path.write_text("model: [qwen0.5b, qwen1.5b]\ndataset: triviaqa\nn: 5\nmax_runs: 1\n")
    cli.main(["plan", "--config", str(path)])
    assert "cli run would stop: 2 runs, more than max_runs=1" in capsys.readouterr().out


def test_nli_timing_is_found_under_the_cache_file_name(folders, monkeypatch):
    from common import estimate  # noqa: PLC0415
    from common.nli_matrix import NliSettings, nli_cache_path  # noqa: PLC0415

    data_dir, _ = folders
    (data_dir / "m").mkdir()
    base = NliSettings(model="deberta-base")
    path = nli_cache_path(data_dir / "m" / "triviaqa_5.jsonl", base)
    assert path.name == "triviaqa_5.nli.npz"  # deberta-base keeps the old file name
    path.write_bytes(b"")
    monkeypatch.setattr(estimate, "cached_nli_seconds", lambda p: 0.25 if p == path else 0.0)
    assert estimate.nli_rate(base, "m")[0] == 0.25
    assert estimate.nli_rate(NliSettings(), "m")[0] is None
