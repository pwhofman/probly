"""Tests for the uncertainty API (SmolLM2 135M Instruct for the end-to-end test, CPU only)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
from typing import Any

import pytest

# The API dependencies are an optional uv group (`uv sync --group api`): skip instead of failing collection.
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from api.app import app
from api.profiles import find_profile
from api.scoring import (
    SCORERS,
    Generation,
    generate,
    likelihood_mean,
    likelihood_sum,
    mean_token_entropy,
    msp,
    p_true_zeroshot,
)
from common.data import cache_path, load_jsonl
from fastapi.testclient import TestClient
from huggingface_hub import try_to_load_from_cache
from methods import (
    likelihood_mean as plugin_likelihood_mean,
    mean_token_entropy as plugin_mean_token_entropy,
    msp as plugin_msp,
)
from selector.profile import (
    PROFILES_ROOT,
    Calibration,
    Family,
    MethodChoice,
    Metrics,
    Profile,
    TierChoice,
    save_profile,
)

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
METRICS = Metrics(auroc=0.8, auroc_low=0.7, auroc_high=0.9, prr=0.6, prr_low=0.4, prr_high=0.8)
PROFILE_EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "profile_example_qwen1.5b.json"
client = TestClient(app)


def make_profile(
    name: str = "tiny",
    method: str = "likelihood_mean",
    cost: float = 1.0,
    family: Family = "baseline",
    **changes: object,
) -> Profile:
    """A valid profile for SmolLM2 135M; keyword arguments replace fields."""
    fields: dict[str, Any] = {
        "model": name,
        "model_id": MODEL_ID,
        "dataset": "triviaqa",
        "n_questions": 200,
        "split_seed": 0,
        "calibration_size": 100,
        "method": MethodChoice(name=method, family=family, access="logprobs", cost=cost),
        "reason": "test profile",
        "calibration_metrics": METRICS,
        "calibration": Calibration(type="platt", parameters={"a": 1.0, "b": -2.0}),
    }
    fields.update(changes)
    return Profile(**fields)


@pytest.fixture
def profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A profiles folder with one valid profile named ``tiny``."""
    save_profile(make_profile(), tmp_path / "tiny.json")
    monkeypatch.setenv("PROFILES_DIR", str(tmp_path))
    return tmp_path


def require_local_model(model_id: str) -> None:
    """Skip the test unless the model is in the local Hugging Face cache.

    The tests that load a real model must not download it (CI has no model cache, and offline runs
    would fail instead of skip). Set ALLOW_MODEL_DOWNLOAD=1 to download it once, as in
    tests/test_self_eval_equivalence.py.
    """
    if os.environ.get("ALLOW_MODEL_DOWNLOAD"):
        return
    for filename in ("config.json", "model.safetensors"):
        if not isinstance(try_to_load_from_cache(model_id, filename), str):
            pytest.skip(f"{model_id} is not in the local Hugging Face cache (set ALLOW_MODEL_DOWNLOAD=1)")


def fake_generation(logprob: float) -> Generation:
    """Two tokens with the given log-probability each."""
    return Generation(answer="Paris", token_logprobs=[logprob, logprob], token_entropies=[0.5, 0.5])


@pytest.mark.usefixtures("profiles")
def test_end_to_end_with_smollm() -> None:
    require_local_model(MODEL_ID)
    r = client.post("/uncertainty", json={"question": "What is the capital of France?", "model": "tiny"})
    assert r.status_code == 200
    body = r.json()
    assert {"answer", "confidence", "method", "cost", "uncertainty", "tier", "calibrated", "fallback"} <= set(body)
    assert isinstance(body["answer"], str)
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["method"] == "likelihood_mean"
    assert body["cost"] == 1.0


@pytest.mark.usefixtures("profiles")
def test_model_can_be_given_as_huggingface_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    r = client.post("/uncertainty", json={"question": "hi", "model": MODEL_ID})
    assert r.status_code == 200
    assert r.json()["method"] == "likelihood_mean"


@pytest.mark.usefixtures("profiles")
def test_more_certain_generation_gets_higher_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    confidences = []
    for p in (0.95, 0.1):
        monkeypatch.setattr("api.app.generate", lambda *_, p=p: fake_generation(math.log(p)))
        confidences.append(client.post("/uncertainty", json={"question": "hi", "model": "tiny"}).json()["confidence"])
    assert confidences[0] > confidences[1]


@pytest.mark.usefixtures("profiles")
def test_unknown_short_name_returns_404() -> None:
    # Without a profile and without a Hugging Face id there is no model to load.
    r = client.post("/uncertainty", json={"question": "hi", "model": "does-not-exist"})
    assert r.status_code == 404
    assert "Hugging Face id" in r.json()["detail"]


@pytest.mark.usefixtures("profiles")
def test_path_like_model_name_is_not_followed() -> None:
    assert client.post("/uncertainty", json={"question": "hi", "model": "../tiny"}).status_code == 404


@pytest.mark.usefixtures("profiles")
def test_budget_below_method_cost_rejected() -> None:
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "budget": 0.5})
    assert r.status_code == 422


def test_unsupported_method_returns_501(profiles: Path) -> None:
    save_profile(make_profile(method="semantic_entropy", family="agreement", cost=12.0), profiles / "tiny.json")
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny"})
    assert r.status_code == 501
    assert "semantic_entropy" in r.json()["detail"]


def test_uncalibrated_raw_score_returns_500(profiles: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    save_profile(make_profile(calibration=Calibration()), profiles / "tiny.json")
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny"})
    assert r.status_code == 500


def test_invalid_profile_file_returns_500(profiles: Path) -> None:
    (profiles / "tiny.json").write_text('{"model": "tiny"}')
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny"})
    assert r.status_code == 500


def test_invalid_file_does_not_hide_valid_profiles(profiles: Path) -> None:
    (profiles / "broken.json").write_text("not json")
    profile = find_profile(MODEL_ID)
    assert profile is not None
    assert profile.model == "tiny"


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "", "model": "tiny"},
        {"question": "hi", "model": ""},
        {"question": "hi"},
        {"question": "hi", "model": "tiny", "budget": -1},
    ],
)
@pytest.mark.usefixtures("profiles")
def test_invalid_requests_rejected(payload: dict) -> None:
    assert client.post("/uncertainty", json=payload).status_code == 422


@pytest.mark.skipif(not PROFILE_EXAMPLE.exists(), reason="example profile not found")
@pytest.mark.parametrize("model", ["qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct"])
def test_real_example_profile_is_found_and_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """The example profile in docs/ (p_true_zeroshot, not calibrated, a probability) gives confidence = p(True)."""
    shutil.copy(PROFILE_EXAMPLE, tmp_path / "qwen1.5b.json")
    monkeypatch.setenv("PROFILES_DIR", str(tmp_path))
    profile = find_profile(model)
    assert profile is not None
    assert profile.method.name == "p_true_zeroshot"
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    monkeypatch.setitem(SCORERS, "p_true_zeroshot", lambda _: 0.3)
    r = client.post("/uncertainty", json={"question": "hi", "model": model})
    assert r.status_code == 200
    assert r.json()["confidence"] == pytest.approx(0.7)
    assert r.json()["cost"] == 2.0


@pytest.mark.skipif(not PROFILE_EXAMPLE.exists(), reason="example profile not found")
def test_real_example_profile_budget_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copy(PROFILE_EXAMPLE, tmp_path / "qwen1.5b.json")
    monkeypatch.setenv("PROFILES_DIR", str(tmp_path))
    r = client.post("/uncertainty", json={"question": "hi", "model": "qwen1.5b", "budget": 1.0})
    assert r.status_code == 422


def test_real_3b_profile_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    """profiles/qwen3b.json chooses p_true_zeroshot (isotonic); the API now serves it instead of 501."""
    if not (PROFILES_ROOT / "qwen3b.json").exists():
        pytest.skip("profiles/qwen3b.json not found")
    monkeypatch.delenv("PROFILES_DIR", raising=False)
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    confidences = []
    for u in (0.05, 0.95):
        monkeypatch.setitem(SCORERS, "p_true_zeroshot", lambda _, u=u: u)
        r = client.post("/uncertainty", json={"question": "hi", "model": "qwen3b"})
        assert r.status_code == 200
        assert r.json()["method"] == "p_true_zeroshot"
        confidences.append(r.json()["confidence"])
    assert confidences[0] >= confidences[1]  # isotonic calibration is monotone


def test_p_true_scorer_calls_the_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scorer passes question and answer to methods/p_true_zeroshot.py on the API's loaded model."""
    model, tok = object(), object()
    seen: dict[str, Any] = {}

    def fake_score(rows: list[dict], m: object, t: object) -> dict:
        seen.update(rows=rows, model=m, tok=t)
        return {"uncertainty": [0.25]}

    monkeypatch.setattr("api.scoring._load", lambda _: (model, tok, None))
    monkeypatch.setattr("api.scoring.plugin_p_true_zeroshot.score", fake_score)
    gen = Generation(
        answer="Paris", token_logprobs=[-0.1], token_entropies=[0.5], question="Capital?", model_id=MODEL_ID
    )
    assert p_true_zeroshot(gen) == 0.25
    assert seen["model"] is model
    assert seen["tok"] is tok
    assert seen["rows"][0]["question"] == "Capital?"
    assert seen["rows"][0]["greedy_answer"] == "Paris"


def test_p_true_scorer_needs_question_and_model() -> None:
    assert p_true_zeroshot(Generation(answer="", token_logprobs=[], token_entropies=[])) is None
    with pytest.raises(ValueError, match="question"):
        p_true_zeroshot(fake_generation(math.log(0.9)))


@pytest.mark.usefixtures("profiles")
def test_end_to_end_p_true_with_smollm(profiles: Path) -> None:
    """Real SmolLM2: generation, then p(True) on the same model, then calibration."""
    require_local_model(MODEL_ID)
    save_profile(make_profile(method="p_true_zeroshot", family="self_eval", cost=2.0), profiles / "tiny.json")
    r = client.post("/uncertainty", json={"question": "What is the capital of France?", "model": "tiny"})
    assert r.status_code == 200
    assert r.json()["method"] == "p_true_zeroshot"
    assert 0.0 <= r.json()["confidence"] <= 1.0


def test_scorers_on_known_values() -> None:
    gen = fake_generation(math.log(0.5))
    assert likelihood_sum(gen) == pytest.approx(2 * math.log(2))
    assert likelihood_mean(gen) == pytest.approx(math.log(2))
    assert msp(gen) == pytest.approx(2 * math.log(2))
    assert mean_token_entropy(gen) == pytest.approx(0.5)


def test_scorers_on_an_empty_generation() -> None:
    """As in the plugins: no scored tokens gives None (likelihood_sum keeps its cache value)."""
    empty = Generation(answer="", token_logprobs=[], token_entropies=[])
    assert likelihood_sum(empty) == 0.0
    assert likelihood_mean(empty) is None
    assert msp(empty) is None
    assert mean_token_entropy(empty) is None


def test_empty_answer_gets_zero_confidence(profiles: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_profile(make_profile(method="msp"), profiles / "tiny.json")
    empty = Generation(answer="", token_logprobs=[], token_entropies=[])
    monkeypatch.setattr("api.app.generate", lambda *_: empty)
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny"})
    assert r.status_code == 200
    assert r.json()["confidence"] == 0.0


@pytest.mark.parametrize("method", ["msp", "mean_token_entropy", "likelihood_mean", "likelihood_sum"])
def test_every_baseline_in_the_registry_is_supported(
    profiles: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    assert method in SCORERS
    save_profile(make_profile(method=method), profiles / "tiny.json")
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny"})
    assert r.status_code == 200
    assert r.json()["method"] == method


def test_scorers_match_the_plugins() -> None:
    """The API's scorers give the same numbers as the benchmark plugins on the cached rows (no model needed)."""
    path = cache_path("qwen0.5b", 5, "triviaqa")
    if not path.exists():
        pytest.skip(f"{path} not found")
    rows = load_jsonl(path)
    gens = [
        Generation(
            answer=row["greedy_answer"],
            token_logprobs=row["greedy_token_logprobs"],
            token_entropies=row["greedy_token_entropies"],
        )
        for row in rows
    ]
    plugins = {
        "likelihood_mean": plugin_likelihood_mean,
        "msp": plugin_msp,
        "mean_token_entropy": plugin_mean_token_entropy,
    }
    for name, plugin in plugins.items():
        expected = plugin.score(rows)["uncertainty"]
        got = [SCORERS[name](gen) for gen in gens]
        assert len(got) == len(expected)
        for g, e in zip(got, expected, strict=True):
            if e is None:
                assert g is None
            else:
                assert g == pytest.approx(e, rel=1e-6, abs=1e-9)


def test_openapi_docs_available() -> None:
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert "/uncertainty" in r.json()["paths"]


def test_generation_matches_the_benchmark_cache() -> None:
    """The API must reproduce the cached greedy answer and likelihood of the benchmark."""
    path = cache_path("qwen0.5b", 5, "triviaqa")
    if not path.exists():
        pytest.skip(f"{path} not found")
    require_local_model(QWEN_ID)
    row = load_jsonl(path)[0]
    gen = generate(QWEN_ID, row["question"])
    assert gen.answer == row["greedy_answer"]
    assert likelihood_mean(gen) == pytest.approx(-row["greedy_ll_mean"], abs=1e-3)
    assert likelihood_sum(gen) == pytest.approx(-row["greedy_ll_sum"], abs=1e-2)


PLATT = Calibration(type="platt", parameters={"a": 1.0, "b": -2.0})


def tiered_profile() -> Profile:
    """The main choice costs 2 (p_true_zeroshot); tiers for budget 1 and for text_only access."""
    return make_profile(
        method="p_true_zeroshot",
        family="self_eval",
        cost=2.0,
        tiers={
            "logprobs": {
                "1": TierChoice(method="msp", cost=1.0, auroc=0.7, calibration=PLATT),
                "2": TierChoice(method="p_true_zeroshot", cost=2.0, auroc=0.8, probability=True, calibration=PLATT),
            },
            "text_only": {
                "2": None,
                "11": TierChoice(method="lexical_similarity", cost=11.0, auroc=0.7, calibration=PLATT),
            },
        },
    )


def test_low_budget_uses_the_budget_tier_instead_of_422(profiles: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_profile(tiered_profile(), profiles / "tiny.json")
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "budget": 1.5})
    assert r.status_code == 200
    body = r.json()
    assert (body["method"], body["cost"], body["tier"]) == ("msp", 1.0, "1")
    # msp of two tokens with p = 0.9, through the tier's own Platt map
    u = -2 * math.log(0.9)
    assert body["uncertainty"] == pytest.approx(u)
    assert body["confidence"] == pytest.approx(1 / (1 + math.exp(1.0 * u - 2.0)))


def test_budget_within_the_main_choice_keeps_it(profiles: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_profile(tiered_profile(), profiles / "tiny.json")
    monkeypatch.setitem(SCORERS, "p_true_zeroshot", lambda _: 0.3)
    monkeypatch.setattr("api.app.generate", lambda *_: fake_generation(math.log(0.9)))
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "budget": 5, "access": "white_box"})
    assert r.status_code == 200
    assert (r.json()["method"], r.json()["tier"]) == ("p_true_zeroshot", None)


def test_budget_below_every_tier_returns_422(profiles: Path) -> None:
    save_profile(tiered_profile(), profiles / "tiny.json")
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "budget": 0.5})
    assert r.status_code == 422
    assert "no tier fits" in r.json()["detail"]


def test_text_only_access_uses_the_text_only_tier(profiles: Path) -> None:
    save_profile(tiered_profile(), profiles / "tiny.json")
    # budget 2: the text_only tier is empty (nothing better than random fits)
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "budget": 2, "access": "text_only"})
    assert r.status_code == 422
    # no budget: lexical_similarity, which the API cannot compute yet (needs sampled answers)
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "access": "text_only"})
    assert r.status_code == 501
    assert "lexical_similarity" in r.json()["detail"]


@pytest.mark.usefixtures("profiles")
def test_unknown_access_level_is_rejected() -> None:
    r = client.post("/uncertainty", json={"question": "hi", "model": "tiny", "access": "black_box"})
    assert r.status_code == 422


def test_unknown_model_gets_the_fallback_vote(profiles: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Two profiled models choose likelihood_mean, one msp: likelihood_mean wins the vote.
    save_profile(make_profile(name="a"), profiles / "a.json")
    save_profile(make_profile(name="b", method="msp"), profiles / "b.json")
    calls = []
    monkeypatch.setattr(
        "api.app.generate", lambda model_id, _q: calls.append(model_id) or fake_generation(math.log(0.9))
    )
    r = client.post("/uncertainty", json={"question": "hi", "model": "org/new-model"})
    assert r.status_code == 200
    body = r.json()
    assert calls == ["org/new-model"]
    assert (body["method"], body["fallback"], body["calibrated"]) == ("likelihood_mean", True, False)
    assert body["uncertainty"] == pytest.approx(-math.log(0.9))
    assert body["confidence"] is None  # likelihood_mean is not a probability, and nothing calibrates it
    assert sorted(body["evidence"]) == ["a: likelihood_mean", "b: msp", "tiny: likelihood_mean"]
    assert "cli plan" in body["recommended_benchmark"]


def test_fallback_with_text_only_access_and_no_text_only_choice_returns_422(profiles: Path) -> None:
    del profiles
    r = client.post("/uncertainty", json={"question": "hi", "model": "org/new-model", "access": "text_only"})
    assert r.status_code == 422
    assert "No profiled model" in r.json()["detail"]


def test_methods_lists_runnable_methods_and_the_profile_choice(profiles: Path) -> None:
    save_profile(tiered_profile(), profiles / "tiny.json")
    r = client.get("/methods", params={"model": "tiny", "access": "logprobs", "budget": 1.5})
    assert r.status_code == 200
    body = r.json()
    names = [m["name"] for m in body["runnable"]]
    assert set(names) == {"msp", "likelihood_mean", "dummy_random"}  # cost 1 with logprobs
    msp = next(m for m in body["runnable"] if m["name"] == "msp")
    assert msp["requires"] == ["text", "token_logprobs"]
    assert msp["servable"] is True
    assert body["profile"] is True
    assert (body["choice"]["method"], body["choice"]["tier"]) == ("msp", "1")


def test_methods_for_text_only_access_lists_no_logprob_methods(profiles: Path) -> None:
    del profiles
    r = client.get("/methods", params={"model": "tiny", "access": "text_only"})
    assert r.status_code == 200
    body = r.json()
    assert all("token_logprobs" not in m["requires"] for m in body["runnable"])
    assert "verbalized_2s" in [m["name"] for m in body["runnable"]]
    # The tiny profile (likelihood_mean, logprobs, schema 1) has no tier for text_only.
    assert body["choice"] is None
    assert "no budget tiers" in body["reason"]


def test_methods_for_an_unknown_model_shows_the_fallback_vote(profiles: Path) -> None:
    save_profile(make_profile(name="a", method="msp"), profiles / "a.json")
    r = client.get("/methods", params={"model": "org/new-model", "access": "logprobs"})
    assert r.status_code == 200
    choice = r.json()["choice"]
    # tiny and a: one vote each; the tie goes to the cheaper method, then to the name.
    assert choice["fallback"] is True
    assert choice["calibrated"] is False
    assert choice["method"] == "likelihood_mean"
    assert sorted(choice["evidence"]) == ["a: msp", "tiny: likelihood_mean"]


@pytest.mark.usefixtures("profiles")
def test_methods_for_an_unknown_short_name_returns_404() -> None:
    assert client.get("/methods", params={"model": "nope"}).status_code == 404


def test_registered_model_without_a_profile_gets_the_fallback_with_its_hf_id(
    profiles: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # qwen3-1.7b is in configs/registry/models.yaml but has no profile: its Hugging Face id is
    # loaded, and the vote runs (family qwen3 has no profiles, so every profile votes).
    del profiles
    calls: list[str] = []

    def fake(model_id: str, _question: str) -> Generation:
        calls.append(model_id)
        return fake_generation(math.log(0.9))

    monkeypatch.setattr("api.app.generate", fake)
    r = client.post("/uncertainty", json={"question": "hi", "model": "qwen3-1.7b"})
    assert r.status_code == 200
    assert calls == ["Qwen/Qwen3-1.7B"]
    assert (r.json()["method"], r.json()["fallback"]) == ("likelihood_mean", True)


def test_same_family_profiles_vote_first(profiles: Path) -> None:
    # Profiles named like registry entries: qwen0.5b (family qwen2.5) chose msp, smollm2 chose
    # likelihood_mean. A new qwen2.5 model follows qwen0.5b.
    save_profile(make_profile(name="qwen0.5b", method="msp"), profiles / "qwen0.5b.json")
    save_profile(make_profile(name="smollm2"), profiles / "smollm2.json")
    (profiles / "tiny.json").unlink()
    choice = client.get("/methods", params={"model": "Qwen/Qwen2.5-1.5B-Instruct"}).json()["choice"]
    # qwen1.5b is registered but has no profile in this folder, so it gets the vote.
    assert choice["method"] == "msp"
    assert choice["evidence"] == ["qwen0.5b: msp"]


def test_text_only_backend_model_caps_the_access_level(profiles: Path) -> None:
    # ollama-qwen0.5b (openai_compat, text only): the vote runs at text_only even if the caller
    # asks for white_box, so no log-prob method is listed.
    del profiles
    body = client.get("/methods", params={"model": "ollama-qwen0.5b", "access": "white_box"}).json()
    assert body["access"] == "text_only"
    assert all("token_logprobs" not in m["requires"] for m in body["runnable"])
    assert body["choice"] is None  # no profile picks a text_only method the API can compute
