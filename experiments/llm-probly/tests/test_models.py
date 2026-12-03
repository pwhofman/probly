"""Tests for the model registry (configs/models.yaml, common/models.py)."""

from __future__ import annotations

from pathlib import Path

from common import models
import pytest
import yaml

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

# The hard-coded MODELS dict of scripts/generate.py before the registry existed.
OLD_MODELS = {
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


def test_benchmarked_models_are_the_old_list():
    assert models.hf_ids() == OLD_MODELS


def test_generate_reads_its_models_from_the_registry():
    from scripts.generate import MODELS  # noqa: PLC0415

    assert MODELS == OLD_MODELS


def test_every_config_names_a_registered_model():
    for path in CONFIGS.glob("*.yaml"):
        if path.name == "models.yaml":
            continue
        name = yaml.safe_load(path.read_text())["model"]
        assert models.get_model(name).status == "benchmarked", path.name


def test_defaults_fill_missing_keys():
    spec = models.get_model("qwen0.5b")
    assert spec.precision == "float32"
    assert spec.backend == "hf"
    assert spec.gated is False
    assert spec.chat_template_kwargs == {}


def test_entries_override_defaults():
    assert models.get_model("qwen7b").precision == "float16"
    assert models.get_model("qwen3-1.7b").chat_template_kwargs == {"enable_thinking": False}
    assert models.get_model("llama3.2-1b").gated is True


def test_candidates_are_not_benchmarked():
    candidates = models.model_names("candidate")
    assert "qwen3-1.7b" in candidates
    assert not set(candidates) & set(OLD_MODELS)


def test_unknown_model_names_the_file():
    with pytest.raises(KeyError, match=r"models\.yaml"):
        models.get_model("gpt-9")


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("models:\n  m: {hf_id: a/b, family: f, size: 1B, license: x, precison: float16}\n", "unknown keys"),
        ("models:\n  m: {hf_id: a/b, family: f, size: 1B}\n", "missing"),
        ("models:\n  m: {hf_id: a/b, family: f, size: 1B, license: x, precision: float8}\n", "precision"),
        ("defaults: {colour: red}\nmodels: {}\n", "unknown keys in defaults"),
    ],
)
def test_bad_entries_are_rejected(text, error):
    with pytest.raises(ValueError, match=error):
        models.parse_models(text)
