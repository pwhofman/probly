"""Tests for the fallback vote (api/fallback.py) on synthetic and on the saved profiles."""

from __future__ import annotations

from dataclasses import replace

from api.fallback import fallback_vote, profile_pick
from api.profiles import registry_entry
from api.scoring import SCORERS
from common.capabilities import Signal, access_level
from common.models import get_model, model_signals
from selector.profile import PROFILES_ROOT, Calibration, MethodChoice, Metrics, Profile, TierChoice, load_profile

METRICS = Metrics(auroc=0.7, auroc_low=0.6, auroc_high=0.8, prr=0.3, prr_low=0.2, prr_high=0.4)


def profile(model: str, method: str, cost: float = 1.0) -> Profile:
    """A minimal valid profile whose main choice is ``method``."""
    return Profile(
        model=model,
        model_id=f"org/{model}",
        dataset="triviaqa",
        n_questions=200,
        split_seed=0,
        calibration_size=100,
        method=MethodChoice(name=method, family="baseline", access="logprobs", cost=cost),
        reason="test",
        calibration_metrics=METRICS,
        calibration=Calibration(type="platt", parameters={"a": 1.0, "b": 0.0}),
    )


SAVED = [load_profile(path) for path in sorted(PROFILES_ROOT.glob("*.json"))]


def test_saved_profiles_vote_likelihood_mean_for_logprobs_access() -> None:
    # As in plan 4.3: likelihood_mean wins. With schema-2 profiles every model votes with its
    # logprobs tier, so qwen7b (main choice mean_token_entropy, white box) votes likelihood_mean.
    vote = fallback_vote(SAVED, "logprobs")
    assert vote is not None
    assert vote.method == "likelihood_mean"
    assert "qwen7b: likelihood_mean" in vote.evidence
    assert "qwen3b: p_true_zeroshot" in vote.evidence


def test_saved_profiles_with_budget_1_use_their_budget_1_tier() -> None:
    vote = fallback_vote(SAVED, "white_box", budget=1)
    assert vote is not None
    assert vote.method == "likelihood_mean"
    assert "qwen3b: mean_token_entropy" in vote.evidence  # its main choice p_true_zeroshot costs 2


def test_saved_profiles_text_only_choice_is_not_computable_by_the_api() -> None:
    # The text_only tiers choose sample-based methods, which the API cannot compute yet.
    assert fallback_vote(SAVED, "text_only", servable=SCORERS) is None
    vote = fallback_vote(SAVED, "text_only")
    assert vote is not None
    assert vote.method == "lexical_similarity"


def test_a_method_the_api_cannot_compute_does_not_win() -> None:
    profiles = [profile("a", "p_true_zeroshot", cost=2), profile("b", "p_true_zeroshot", cost=2), profile("c", "msp")]
    vote = fallback_vote(profiles, "logprobs", servable={"msp", "likelihood_mean"})
    assert vote is not None
    assert vote.method == "msp"


def test_same_family_profiles_vote_first() -> None:
    profiles = [profile("qwen-a", "likelihood_mean"), profile("qwen-b", "likelihood_mean"), profile("llama-a", "msp")]
    family = {"qwen-a": "qwen", "qwen-b": "qwen", "llama-a": "llama"}
    vote = fallback_vote(profiles, "logprobs", family_of=family.get, family="llama")
    assert vote is not None
    assert vote.method == "msp"
    assert vote.evidence == ["llama-a: msp"]
    # A family without profiles: everyone votes.
    vote = fallback_vote(profiles, "logprobs", family_of=family.get, family="gemma")
    assert vote is not None
    assert vote.method == "likelihood_mean"


def test_a_tie_goes_to_the_cheaper_method() -> None:
    profiles = [profile("a", "p_true_zeroshot", cost=2), profile("b", "msp")]
    vote = fallback_vote(profiles, "logprobs")
    assert vote is not None
    assert vote.method == "msp"


def test_a_schema_2_profile_votes_with_its_budget_tier() -> None:
    tiered = replace(
        profile("a", "p_true_zeroshot", cost=2),
        tiers={"logprobs": {"1": TierChoice(method="msp", cost=1.0, auroc=0.7), "inf": None}},
    )
    assert profile_pick(tiered, "logprobs", budget=1) == "msp"
    assert profile_pick(tiered, "logprobs", budget=None) is None  # the inf tier found nothing


def test_access_level_of_the_backend_defaults() -> None:
    assert access_level(model_signals(get_model("qwen0.5b"))) == "white_box"  # hf: no hidden states, still white box
    assert access_level(model_signals(get_model("ollama-qwen0.5b"))) == "text_only"
    assert access_level(frozenset({Signal.TEXT})) is None


def test_registry_entry_by_short_name_or_hugging_face_id() -> None:
    by_name = registry_entry("qwen3-1.7b")
    assert by_name is not None
    assert registry_entry("Qwen/Qwen3-1.7B") == by_name
    assert registry_entry("org/unregistered") is None
