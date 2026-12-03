from __future__ import annotations

import json

from common.capabilities import Cost, Signal, signals_for
from common.decomposed_se import N_ANSWERS, N_CLARIFICATIONS
from common.registry import (
    ACCESS_LEVELS,
    FAMILIES,
    REGISTRY,
    MethodSpec,
    candidates,
    check_registry,
    combined_cost,
    family_of,
    get,
    load_plugin,
    plugin_names,
    runnable,
)
import pytest


def test_registry_and_plugin_files_agree():
    assert check_registry() == []


def test_every_plugin_file_is_registered():
    assert set(plugin_names()) == set(REGISTRY)


def test_values_match_the_d4_profile_schema():
    # The profile (selector/profile.py) accepts exactly these values.
    assert FAMILIES == ("agreement", "self_eval", "baseline", "hybrid")
    assert ACCESS_LEVELS == ("text_only", "logprobs", "white_box")


def test_cost_counts_greedy_samples_extra_calls_and_nli():
    assert get("msp").cost == 1
    assert get("semantic_entropy").cost == 12  # greedy + 10 samples + NLI pass, as in the selector
    assert get("discrete_semantic_entropy").cost == 12
    assert get("lexical_similarity").cost == 11
    assert get("p_true_zeroshot").cost == 2


def test_methods_that_need_the_model_are_self_evaluation_or_opt_in():
    # decomposed SE generates clarifications and answers, so it needs the model; it is opt-in.
    # cocoa_p_true is the one hybrid that needs it: it runs zero-shot p(True).
    assert {s.name for s in REGISTRY.values() if s.needs_model and not s.opt_in} == {
        "cocoa_p_true",
        "p_true_zeroshot",
        "p_true_brainstorm",
        "p_true_empirical",
        "verbalized_2s",
    }
    assert {s.name for s in REGISTRY.values() if s.opt_in} == {"decomposed_semantic_entropy"}


def test_nli_methods_cost_one_more_than_their_llm_passes():
    for spec in REGISTRY.values():
        if spec.uses_nli and not spec.opt_in and spec.name != "cocoa_p_true":
            assert spec.cost == 12
    assert get("cocoa_p_true").cost == 12 + 1  # plus the p(True) scoring pass
    # greedy, clarifications, answers, NLI: tied to the constants the plugin samples with
    assert get("decomposed_semantic_entropy").cost == 1 + N_CLARIFICATIONS + N_CLARIFICATIONS * N_ANSWERS + 1


def test_text_only_methods_match_f2():
    # The text-only backend runs exactly these through an OpenAI-compatible API (plus the random reference).
    # The graph measures need only the sample texts and the NLI matrix, like discrete SE.
    text_only = {s.name for s in candidates(access="text_only")}
    assert text_only == {
        "lexical_similarity",
        "discrete_semantic_entropy",
        "num_semantic_sets",
        "eig_val_laplacian",
        "deg_mat",
        "eccentricity",
        "decomposed_semantic_entropy",
        "largest_cluster_share",
        "greedy_cluster_share",
        "verbalized_2s",
        "p_true_empirical",
        "dummy_random",
    }


def test_more_access_allows_more_methods():
    sizes = [len(candidates(access=a)) for a in ACCESS_LEVELS]
    assert sizes == sorted(sizes)
    assert sizes[-1] == len(REGISTRY)


def test_candidates_respects_cost_and_sorts_cheapest_first():
    found = candidates(max_cost=2)
    assert found
    assert all(s.cost <= 2 for s in found)
    assert [s.cost for s in found] == sorted(s.cost for s in found)


def test_candidates_filters_family():
    assert {s.family for s in candidates(family="agreement")} == {"agreement"}


def test_candidates_rejects_unknown_access():
    with pytest.raises(ValueError, match="access must be one of"):
        candidates(access="api")


def test_get_unknown_method_lists_known_names():
    with pytest.raises(KeyError, match="semantic_entropy"):
        get("semantic_entropi")


def test_family_of_unregistered_week1_result_is_empty():
    assert family_of("p_true_zeroshot_norm") == ""
    assert family_of("msp") == "baseline"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"family": "agreeement"}, "family"),
        ({"access": "api"}, "access"),
        ({"cost": -1}, "cost"),
        ({"cost": float("nan")}, "cost"),
    ],
)
def test_spec_rejects_bad_values(kwargs, match):
    fields = {"name": "x", "family": "baseline", "access": "text_only", "cost": 1} | kwargs
    with pytest.raises(ValueError, match=match):
        MethodSpec(**fields)


def test_to_dict_is_json_serializable():
    data = json.loads(json.dumps(get("semantic_entropy").to_dict()))
    assert data["access"] == "logprobs"
    assert data["uses_nli"] is True


def test_load_plugin_returns_module_with_score():
    module = load_plugin("msp")
    assert module.NAME == "msp"
    assert callable(module.score)


def test_probability_flag_matches_self_evaluation():
    assert {s.name for s in REGISTRY.values() if s.probability} == {
        s.name for s in REGISTRY.values() if s.family == "self_eval"
    }


# The totals before the cost was split into parts; the split must not change them.
OLD_COSTS = {
    "msp": 1,
    "likelihood_mean": 1,
    "mean_token_entropy": 1,
    "dummy_random": 1,
    "lexical_similarity": 11,
    "discrete_semantic_entropy": 12,
    "semantic_entropy": 12,
    "num_semantic_sets": 12,
    "eig_val_laplacian": 12,
    "deg_mat": 12,
    "eccentricity": 12,
    "decomposed_semantic_entropy": 20,
    "largest_cluster_share": 12,
    "greedy_cluster_share": 12,
    "cocoa_msp": 12,
    "cocoa_p_true": 13,
    "p_true_zeroshot": 2,
    "p_true_brainstorm": 12,
    "p_true_empirical": 11,
    "verbalized_2s": 2,
}


def test_every_method_declares_requires_and_cost_parts():
    for spec in REGISTRY.values():
        assert spec.requires, spec.name
        assert spec.cost_parts is not None, spec.name


def test_requires_is_offered_by_the_access_level():
    for spec in REGISTRY.values():
        assert spec.requires <= signals_for(spec.access), spec.name


def test_cost_split_keeps_every_total():
    assert {name: spec.cost for name, spec in REGISTRY.items()} == OLD_COSTS
    for spec in REGISTRY.values():
        assert spec.cost_parts is not None, spec.name
        assert spec.cost_parts.total == spec.cost, spec.name


def test_p_true_empirical_judgments_are_extra_calls_not_samples():
    # Matters for the union cost of combinations: these 10 calls are not shared with SE.
    parts = get("p_true_empirical").cost_parts
    assert parts is not None
    assert (parts.samples, parts.extra_calls) == (0, 10)


def test_text_only_candidates_need_no_logprobs():
    for spec in candidates(access="text_only"):
        assert not spec.requires & {Signal.TOKEN_LOGPROBS, Signal.TOP_LOGPROBS, Signal.FULL_DISTRIBUTION}


def test_spec_rejects_requires_above_its_access():
    with pytest.raises(ValueError, match="does not offer"):
        MethodSpec("x", "baseline", "text_only", 1, requires=frozenset({Signal.TOKEN_LOGPROBS}))


def test_spec_rejects_cost_parts_that_do_not_add_up():
    with pytest.raises(ValueError, match="add up to"):
        MethodSpec("x", "agreement", "text_only", 12, cost_parts=Cost(samples=10))


def test_to_dict_lists_requires_as_strings():
    assert get("msp").to_dict()["requires"] == ["text", "token_logprobs"]


@pytest.mark.parametrize("access", ACCESS_LEVELS)
def test_runnable_with_a_level_bundle_equals_candidates(access):
    assert runnable(signals_for(access)) == candidates(access=access)


def test_runnable_with_token_logprobs_but_no_top_k():
    # An API with logprobs of the generated tokens only: no p(True), but msp and SE run.
    signals = frozenset({Signal.TEXT, Signal.SAMPLE_TEXT, Signal.CHAT, Signal.TOKEN_LOGPROBS})
    names = {spec.name for spec in runnable(signals)}
    assert {"msp", "semantic_entropy", "cocoa_msp"} <= names
    assert not names & {"p_true_zeroshot", "p_true_brainstorm", "cocoa_p_true", "mean_token_entropy"}


def test_combined_cost_counts_samples_and_nli_once():
    agreement = [
        "semantic_entropy",
        "num_semantic_sets",
        "eig_val_laplacian",
        "deg_mat",
        "eccentricity",
        "largest_cluster_share",
        "greedy_cluster_share",
    ]
    assert combined_cost(agreement).total == 12  # not 7 x 12 = 84


def test_combined_cost_adds_extra_calls():
    # p_true_empirical's 10 judgments are new calls, not the cached samples of SE.
    assert combined_cost(["semantic_entropy", "p_true_empirical"]).total == 12 + 10
    assert combined_cost(["msp", "p_true_zeroshot"]).total == 2


def test_combined_cost_of_one_method_is_its_cost():
    for name, spec in REGISTRY.items():
        assert combined_cost([name]).total == spec.cost, name


def test_combined_cost_of_nothing_raises():
    with pytest.raises(ValueError, match="at least one method"):
        combined_cost([])
