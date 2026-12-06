"""Tests for the model registry (configs/registry/models.yaml, common/models.py)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from common import models
from common.backends import generation_params
from common.capabilities import Signal, signals_for
from common.config import expand, read_config
import pytest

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


def test_generate_accepts_every_hf_model_of_the_registry():
    from scripts.generate import MODELS  # noqa: PLC0415

    assert models.hf_ids(None) == MODELS
    assert set(OLD_MODELS.items()) <= set(MODELS.items())
    assert "qwen3-1.7b" in MODELS  # candidates too, for the new-family runs
    assert "ollama-qwen0.5b" not in MODELS  # not an hf model


def test_every_config_names_a_registered_model():
    for path in CONFIGS.glob("*.yaml"):
        for run in expand(read_config(path)):
            models.get_model(run["model"])  # any status: new-family configs name candidates


def test_the_registry_is_not_read_as_a_run_config():
    assert models.MODELS_FILE.parent != CONFIGS
    assert models.MODELS_FILE.exists()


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


def test_signals_default_to_the_backend():
    hf = models.get_model("qwen0.5b")
    assert hf.signals is None
    assert models.model_signals(hf) == signals_for("white_box") - {Signal.HIDDEN_STATES}
    api = dataclasses.replace(hf, backend="openai_compat")
    assert models.model_signals(api) == signals_for("text_only")


def test_signals_listed_in_the_entry_win():
    text = (
        "models:\n  my-vllm-model: {hf_id: a/b, family: f, size: 1B, license: x, backend: openai_compat,"
        " model_id: m, signals: [text, sample_text, chat, token_logprobs]}\n"
    )
    spec = models.parse_models(text)["my-vllm-model"]
    assert models.model_signals(spec) == {Signal.TEXT, Signal.SAMPLE_TEXT, Signal.CHAT, Signal.TOKEN_LOGPROBS}


def test_unknown_signal_is_rejected():
    text = "models:\n  m: {hf_id: a/b, family: f, size: 1B, license: x, signals: [telepathy]}\n"
    with pytest.raises(ValueError, match="signals"):
        models.parse_models(text)


def test_non_hf_models_need_a_model_id_instead_of_an_hf_id():
    spec = models.get_model("ollama-qwen0.5b")
    assert (spec.backend, spec.hf_id, spec.model_id) == ("openai_compat", None, "qwen2.5:0.5b")
    assert spec.endpoint == "http://localhost:11434/v1"
    assert "ollama-qwen0.5b" not in models.hf_ids(None)
    with pytest.raises(ValueError, match="needs model_id"):
        models.parse_models("models:\n  m: {backend: openai_compat, family: f, size: 1B, license: x}\n")
    with pytest.raises(ValueError, match="needs hf_id"):
        models.parse_models("models:\n  m: {family: f, size: 1B, license: x}\n")


def test_stop_strings_and_remote_code_have_safe_defaults():
    spec = models.get_model("qwen0.5b")
    assert (spec.stop_strings, spec.trust_remote_code) == ((), False)
    text = "models:\n  m: {hf_id: a/b, family: f, size: 1B, license: x, stop_strings: [<|end|>]}\n"
    assert models.parse_models(text)["m"].stop_strings == ("<|end|>",)


# transformers' own values for settings a model leaves unset (GenerationConfig._get_default_generation_params)
HF_DEFAULTS = {"top_p": 1.0, "top_k": 50, "repetition_penalty": 1.0}


@pytest.mark.parametrize(
    "meta", sorted((CONFIGS.parent / "data").glob("*/*.meta.json")), ids=lambda p: p.parent.name + "/" + p.name
)
def test_default_generation_reproduces_the_stored_caches(meta):
    """Without overrides, a benchmarked model samples like the cache it already has (no tag, no mismatch)."""
    data = json.loads(meta.read_text(encoding="utf-8"))
    settings = data.get("settings", {})
    native = data.get("environment", {}).get("model_generation_config")
    name = meta.parent.name
    if native is None or name not in models.load_models():
        pytest.skip("no recorded sampling settings or not a registry model")
    used = settings.get("generation_params") or {
        key: HF_DEFAULTS[key] if native.get(key) is None else native[key] for key in HF_DEFAULTS
    } | {"temperature": settings["temperature"]}
    params = generation_params(models.get_model(name)).as_dict()
    assert {k: params[k] for k in used if k in params} == {k: v for k, v in used.items() if k in params}
