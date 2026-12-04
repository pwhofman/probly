"""MODEL_ORDER and SIZE_LABEL come from the model registry (configs/registry/models.yaml)."""

from __future__ import annotations

from common.models import load_models
from common.summary import MODEL_ORDER, model_key
from scripts.plot_results import SIZE_LABEL


def test_model_order_has_the_main_family_first_then_the_registry_order():
    models = load_models()
    assert set(MODEL_ORDER) == set(models)
    main = [m for m in MODEL_ORDER if models[m].family == "qwen2.5"]
    assert list(MODEL_ORDER[: len(main)]) == main == [m for m in models if models[m].family == "qwen2.5"]
    assert MODEL_ORDER.index("smollm2") < MODEL_ORDER.index("smollm2-1.7b")
    assert "smollm135m" not in MODEL_ORDER  # the old name of smollm2 (135M)


def test_model_key_puts_unknown_models_last():
    models = ["unknown-model", "qwen7b", "smollm2-1.7b", "qwen0.5b"]
    assert sorted(models, key=model_key) == ["qwen0.5b", "qwen7b", "smollm2-1.7b", "unknown-model"]


def test_every_registered_model_has_a_size_label():
    assert SIZE_LABEL["smollm2-1.7b"] == "1.7B"
    assert SIZE_LABEL["qwen0.5b"] == "0.5B"
    assert set(SIZE_LABEL) == set(load_models())
