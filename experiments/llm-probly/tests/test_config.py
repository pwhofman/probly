"""Tests for common/config.py (defaults and sweep expansion) and ``cli plan``."""

from __future__ import annotations

from pathlib import Path

import cli
from common.config import DEFAULTS, expand, read_config, run_name, swept_keys
import pytest
import yaml

from scripts import run_benchmark

NOT_RUN_CONFIGS = {"models.yaml"}  # the model registry (Person A) lives next to the run configs
CONFIGS = sorted(
    p for p in (Path(__file__).resolve().parent.parent / "configs").glob("*.yaml") if p.name not in NOT_RUN_CONFIGS
)
BASE = {"model": "qwen0.5b", "dataset": "triviaqa", "n": 5}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_existing_config_is_one_run_with_its_own_values(path):
    raw = read_config(path)
    (run,) = expand(raw)
    assert {key: run[key] for key in raw} == raw
    assert run_benchmark.load_config(str(path)) == run


def test_missing_keys_get_the_defaults():
    (run,) = expand(BASE)
    assert run == {**BASE, **DEFAULTS}
    assert run_name(run) == "qwen0.5b/triviaqa_5"


def test_lists_expand_into_the_cartesian_product_except_methods():
    raw = {**BASE, "model": ["qwen0.5b", "qwen1.5b"], "n": [5, 200], "methods": ["msp", "deg_mat"]}
    runs = expand(raw)
    assert [(r["model"], r["n"]) for r in runs] == [
        ("qwen0.5b", 5),
        ("qwen0.5b", 200),
        ("qwen1.5b", 5),
        ("qwen1.5b", 200),
    ]
    assert all(r["methods"] == ["msp", "deg_mat"] for r in runs)
    assert swept_keys(raw) == ["model", "n"]


def test_embedding_backend_gets_its_own_results_folder():
    runs = expand({**BASE, "semantic_backend": ["nli", "embedding"]})
    assert [run_name(r) for r in runs] == ["qwen0.5b/triviaqa_5", "qwen0.5b/triviaqa_5_embedding"]


def test_runs_that_share_a_results_folder_are_rejected():
    # The NLI backend ignores the embedding threshold, so both runs are the same run.
    with pytest.raises(ValueError, match=r"write to results/qwen0\.5b/triviaqa_5/"):
        expand({**BASE, "embedding_threshold": [0.8, 0.9]})


def test_semantic_setups_get_their_own_results_folders():
    runs = expand({**BASE, "nli_model": ["deberta-large", "deberta-base"], "nli_use_question": [False, True]})
    assert [run_name(r) for r in runs] == [
        "qwen0.5b/triviaqa_5",
        "qwen0.5b/triviaqa_5_deberta-large+question",
        "qwen0.5b/triviaqa_5_deberta-base",
        "qwen0.5b/triviaqa_5_deberta-base+question",
    ]
    (embedding,) = expand({**BASE, "semantic_backend": "embedding", "embedding_model": "org/other-model"})
    assert run_name(embedding) == "qwen0.5b/triviaqa_5_embedding-org-other-model@0.9"
    with pytest.raises(TypeError, match="embedding_model"):
        expand({**BASE, "embedding_model": ""})


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"model": None}, ValueError, "missing keys"),
        ({"temprature": 0.5}, ValueError, "unknown keys"),
        ({"model": []}, ValueError, "empty list"),
        ({"dataset": "squad"}, ValueError, "unknown dataset"),
        ({"n": 0}, TypeError, "positive integer"),
        ({"n": True}, TypeError, "positive integer"),
        ({"precision": "int8"}, ValueError, "precision"),
        ({"device": "gpu"}, ValueError, "device"),
        ({"semantic_backend": "cosine"}, ValueError, "semantic_backend"),
        ({"nli_use_question": "maybe"}, TypeError, "nli_use_question"),
        ({"methods": "some"}, TypeError, "methods"),
        ({"embedding_threshold": 1.5}, ValueError, "embedding_threshold"),
    ],
)
def test_wrong_values_are_rejected(change, error, match):
    raw = {key: value for key, value in {**BASE, **change}.items() if value is not None}
    with pytest.raises(error, match=match):
        expand(raw)


def test_runner_refuses_a_sweep(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text("model: [qwen0.5b, qwen1.5b]\ndataset: triviaqa\nn: 5\n")
    with pytest.raises(ValueError, match="describes 2 runs"):
        run_benchmark.load_config(str(path))


def test_read_config_needs_a_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- model\n")
    with pytest.raises(TypeError, match="mapping"):
        read_config(path)


def test_cli_plan_prints_one_line_per_run(tmp_path, capsys):
    path = tmp_path / "sweep.yaml"
    path.write_text("model: [qwen0.5b, qwen1.5b]\ndataset: triviaqa\nn: 7\nsemantic_backend: [nli, embedding]\n")
    cli.main(["plan", "--config", str(path)])
    out = capsys.readouterr().out
    assert "4 run(s), sweep over model, semantic_backend" in out
    assert "2 needed, 0 exist, 2 to generate" in out
    assert "results/qwen1.5b/triviaqa_7_embedding/" in out
    assert "nli_model: deberta-large" in out


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("model: llama\ndataset: triviaqa\nn: 5\n", "unknown models"),
        ("model: qwen0.5b\ndataset: triviaqa\nn: 5\nmethods: [nope]\n", "unknown methods"),
        ("model: qwen0.5b\ndataset: triviaqa\n", "missing keys"),
    ],
)
def test_cli_plan_stops_on_a_wrong_config(tmp_path, text, match):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(SystemExit, match=match):
        cli.main(["plan", "--config", str(path)])


def test_the_sweep_example_in_the_module_docstring_works():
    import common.config  # noqa: PLC0415

    doc = common.config.__doc__ or ""
    block = doc.split("::\n\n", 1)[1].split("\n\n", 1)[0]
    raw = yaml.safe_load("\n".join(line[4:] for line in block.splitlines()))
    assert len(expand(raw)) == 4
