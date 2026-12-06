"""The scripts read their model list from configs/registry/models.yaml, not from a copy of it."""

from __future__ import annotations

from common.models import hf_ids
import pytest

from scripts import bench_self_eval, c4_verbalized_prompt


@pytest.mark.parametrize("script", [bench_self_eval, c4_verbalized_prompt])
def test_scripts_use_the_model_registry(script):
    assert hf_ids() == script.MODELS
    # the models the scripts listed before keep their Hugging Face ids
    assert script.MODELS["qwen0.5b"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert script.MODELS["qwen3b"] == "Qwen/Qwen2.5-3B-Instruct"
