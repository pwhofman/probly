"""Generation settings in the config and the generation tag of caches and results folders."""

from __future__ import annotations

import argparse
from itertools import pairwise
import json

from common import data
from common.backends.base import GenerationParams
from common.config import expand, gen_tag, generation_overrides, generation_settings, run_name
from common.data import DEFAULT_SEED, cache_path, folder_gen_tag, generation_tag
import pytest

from scripts import generate, run_benchmark

BASE = {"model": "qwen0.5b", "dataset": "triviaqa", "n": 5}


def one(**changes):
    (config,) = expand({**BASE, **changes})
    return config


def test_defaults_keep_todays_names():
    config = one()
    assert all(config[k] is None for k in ("temperature", "top_p", "top_k", "repetition_penalty"))
    assert config["seed"] == DEFAULT_SEED
    assert gen_tag(config) == ""
    assert run_name(config) == "qwen0.5b/triviaqa_5"


def test_a_value_equal_to_the_default_adds_no_tag():
    default = generation_settings(one())[1]
    assert gen_tag(one(temperature=default.temperature, num_samples=default.num_samples)) == ""


def test_non_default_settings_get_their_own_folder_and_cache():
    config = one(temperature=0.5, top_k=5)  # qwen0.5b's own top_k is 20 (models.yaml)
    assert generation_overrides(config) == {"temperature": 0.5, "top_k": 5}
    assert generation_settings(config)[0].temperature == 0.5
    assert gen_tag(config) == "t0.5-k5"
    assert run_name(config) == "qwen0.5b/triviaqa_5_gen-t0.5-k5"
    assert cache_path("qwen0.5b", 5, gen_tag="t0.5-k5").name == "triviaqa_5_gen-t0.5-k5.jsonl"
    assert run_name(one(seed=7, semantic_backend="embedding")) == "qwen0.5b/triviaqa_5_embedding_gen-seed7"


def test_a_sweep_over_temperature_gives_one_folder_per_value():
    runs = expand({**BASE, "temperature": [0.5, 1.0]})
    assert [run_name(r) for r in runs] == ["qwen0.5b/triviaqa_5_gen-t0.5", "qwen0.5b/triviaqa_5_gen-t1"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"temperature": 0}, "temperature"),
        ({"top_p": 1.5}, "top_p"),
        ({"top_k": 2.5}, "top_k"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"num_samples": True}, "num_samples"),
        ({"seed": None}, "seed"),
        ({"repetition_penalty": "high"}, "repetition_penalty"),
    ],
)
def test_wrong_generation_values_are_rejected(change, match):
    with pytest.raises(ValueError, match=match):
        expand({**BASE, **change})


def test_generation_tag_and_folder_gen_tag():
    defaults = GenerationParams().as_dict()
    params = GenerationParams(top_p=0.9, max_new_tokens=64).as_dict()
    assert generation_tag(params, defaults, DEFAULT_SEED) == "len64-p0.9"
    assert generation_tag(defaults, defaults, 3) == "seed3"
    assert folder_gen_tag("triviaqa_200_deberta-base_gen-t0.5") == "t0.5"
    assert folder_gen_tag("triviaqa_200_embedding") == ""


def test_unknown_model_uses_the_project_defaults():
    config = one(model="not-in-registry", top_p=0.5)
    assert generation_settings(config)[1] == GenerationParams()
    assert gen_tag(config) == "p0.5"


def test_runner_passes_the_settings_to_generate_and_label(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    calls = []

    def fake_script(module: str, *args: str) -> None:
        calls.append((module, args))
        if module == "scripts.generate":
            path = cache_path("qwen0.5b", 5, gen_tag="t0.5")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"id": 0}) + "\n")

    monkeypatch.setattr(run_benchmark, "run_script", fake_script)
    run_benchmark.prepare_data(one(temperature=0.5))
    (gen_module, gen_args), (label_module, label_args) = calls
    assert gen_module == "scripts.generate"
    assert ("--temperature", "0.5") in pairwise(gen_args)
    assert ("--seed", "42") in pairwise(gen_args)
    assert label_module == "scripts.label"
    assert ("--gen-tag", "t0.5") in pairwise(label_args)


def test_runner_stops_when_the_cache_was_made_with_other_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    meta = cache_path("qwen0.5b", 5, suffix=".meta.json")
    meta.parent.mkdir(parents=True)
    settings = {"precision": "float32", "generation_params": GenerationParams(top_p=0.8).as_dict()}
    meta.write_text(json.dumps({"settings": settings}))
    with pytest.raises(ValueError, match="other settings"):
        run_benchmark.cache_precision(one())
    meta.write_text(
        json.dumps({"settings": {**settings, "generation_params": generation_settings(one())[0].as_dict()}})
    )
    assert run_benchmark.cache_precision(one()) == "float32"
    meta.write_text(json.dumps({"settings": {"precision": "float32"}}))  # v2: settings not recorded, not checked
    assert run_benchmark.cache_precision(one()) == "float32"


def test_generate_writes_a_tagged_cache_for_non_default_settings():
    names = ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "num_samples")
    args = argparse.Namespace(model="qwen0.5b", seed=DEFAULT_SEED, **dict.fromkeys(names))
    assert generate.cache_tag(args) == ""
    args.temperature, args.seed = 0.5, 3
    assert generate.cache_tag(args) == "seed3-t0.5"


def test_generate_does_not_replace_a_finished_cache_with_other_settings(tmp_path):
    out, meta = tmp_path / "triviaqa_5.jsonl", tmp_path / "triviaqa_5.meta.json"
    wanted = {"generation_params": GenerationParams().as_dict()}
    generate.check_finished(out, meta, wanted, overwrite=False)  # no cache yet
    out.write_text("{}\n")
    meta.write_text(json.dumps({"settings": {"precision": "float32"}}))  # v2: settings not recorded
    with pytest.raises(SystemExit, match="unrecorded"):
        generate.check_finished(out, meta, wanted, overwrite=False)
    meta.write_text(json.dumps({"settings": {"generation_params": GenerationParams(top_p=0.8).as_dict()}}))
    with pytest.raises(SystemExit, match="--overwrite"):
        generate.check_finished(out, meta, wanted, overwrite=False)
    generate.check_finished(out, meta, wanted, overwrite=True)
    meta.write_text(json.dumps({"settings": wanted}))
    generate.check_finished(out, meta, wanted, overwrite=False)  # same settings: fine
