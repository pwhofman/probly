"""Tests for choosing the stack: its parameters, the profile and the decision rule."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from selector.combine import fit_stack, stack_parameters, stack_uncertainty as sklearn_stack_uncertainty
from selector.profile import (
    BUDGET_TIERS,
    STACK,
    TierChoice,
    confidence,
    load_profile,
    save_profile,
    stack_uncertainty,
    tier_choice,
    validate_profile,
)
from selector.select import build_stack_profile, consider_stack, fill_tiers, select_method
from selector.split import Split, subset
from selector.table import ScoreTable

if TYPE_CHECKING:
    from pathlib import Path

# Real method names, because the stack's cost comes from the method registry.
MEMBERS = ["msp", "p_true_zeroshot", "lexical_similarity"]


def make_table(n: int = 400, seed: int = 0) -> ScoreTable:
    """Two registered methods that each see half of the signal, plus a useless one."""
    rng = np.random.default_rng(seed)
    correct = rng.random(n) < 0.4
    wrong = (~correct).astype(float)
    part = rng.random(n) < 0.5
    columns = {
        "msp": 5 * (wrong * part + rng.normal(0, 0.4, n)) + 10,  # unbounded scale
        "p_true_zeroshot": wrong * (~part) + rng.normal(0, 0.4, n),
        "lexical_similarity": rng.normal(0, 1, n),
    }
    ids = list(range(n))
    info = pd.DataFrame({"probability": [False, True, False]}, index=pd.Index(MEMBERS))
    return ScoreTable(
        model="m",
        run="triviaqa_400",
        scores=pd.DataFrame(columns, index=pd.Index(ids)),
        correct=pd.Series(correct, index=ids, name="correct"),
        info=info,
    )


SPLIT = Split(calibration=list(range(200)), held_out=list(range(200, 400)), seed=0)


def test_profile_parameters_reproduce_the_fitted_stack() -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    model = fit_stack(calibration, MEMBERS)
    parameters = stack_parameters(model, MEMBERS)
    from_profile = stack_uncertainty(parameters, {m: held_out.scores[m].to_numpy() for m in MEMBERS})
    assert from_profile == pytest.approx(sklearn_stack_uncertainty(model, held_out, MEMBERS))


def test_stack_is_chosen_when_significantly_better_and_within_budget() -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is not None
    assert "significantly better" in reason
    # Members: msp and p_true_zeroshot; lexical_similarity is random (below the guard), so left out.
    assert sorted(report.methods) == ["msp", "p_true_zeroshot"]
    # msp (1) + p_true_zeroshot (1 extra call) = 2
    report, reason = consider_stack(selection, calibration, held_out, max_cost=1, n_boot=200)
    assert report is None
    assert "above the budget 1" in reason


def test_stack_is_not_chosen_without_a_held_out_gain() -> None:
    table = make_table()
    # Only one informative member left: the stack cannot beat it.
    table = replace(table, scores=table.scores.assign(p_true_zeroshot=np.random.default_rng(1).normal(0, 1, 400)))
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200, min_auroc_low=0.0)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is None
    assert f"so {selection.chosen} stays" in reason


def test_stack_profile_saves_loads_and_gives_a_confidence(tmp_path: Path) -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is not None
    profile = build_stack_profile(report, selection, table, SPLIT, reason, model_id="org/m", n_boot=200)
    assert profile.method.name == STACK
    assert profile.method.cost == 2  # msp + one p(True) call; the random member is left out
    assert profile.method.access == "logprobs"
    assert profile.held_out_metrics is not None
    assert profile.held_out_metrics.auroc > max(profile.candidates[m].auroc for m in report.methods)

    loaded = load_profile(save_profile(profile, tmp_path / "m.json"))
    u = stack_uncertainty(loaded.method.parameters, {"msp": 12.0, "p_true_zeroshot": 0.1, "lexical_similarity": 0.0})
    assert confidence(loaded, u) == pytest.approx(1 - u)


def test_stack_profile_without_knots_is_invalid() -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is not None
    profile = build_stack_profile(report, selection, table, SPLIT, reason, model_id="org/m", n_boot=200)
    profile.method.parameters = {k: v for k, v in profile.method.parameters.items() if k != "knots"}
    assert validate_profile(profile) == ["stack parameters miss ['knots']"]


def test_tiers_cover_every_access_level_and_budget() -> None:
    table = make_table()
    tiers = fill_tiers(table, SPLIT, n_boot=200)
    assert set(tiers) == {"text_only", "logprobs", "white_box"}
    assert all(set(by_budget) == set(BUDGET_TIERS) for by_budget in tiers.values())
    # Budget 1 with logprobs: only msp (cost 1) fits; text_only: lexical_similarity costs 11.
    assert tiers["logprobs"]["1"] is not None
    assert tiers["logprobs"]["1"].method == "msp"
    assert tiers["text_only"]["1"] is None
    for by_budget in tiers.values():
        for key, choice in by_budget.items():
            assert choice is None or choice.cost <= BUDGET_TIERS[key]


def test_tier_choice_takes_the_largest_tier_within_the_budget(tmp_path: Path) -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is not None
    profile = build_stack_profile(report, selection, table, SPLIT, reason, model_id="org/m", n_boot=200)
    profile = replace(profile, tiers=fill_tiers(table, SPLIT, n_boot=200))
    loaded = load_profile(save_profile(profile, tmp_path / "m.json"))
    assert loaded.schema_version == 2
    assert tier_choice(loaded, "logprobs", budget=5) == loaded.tiers["logprobs"]["2"]
    assert tier_choice(loaded, "logprobs") == loaded.tiers["logprobs"]["inf"]
    assert tier_choice(loaded, "text_only", budget=1) is None


def test_version_1_profiles_still_load(tmp_path: Path) -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is not None
    data = asdict(build_stack_profile(report, selection, table, SPLIT, reason, model_id="org/m", n_boot=200))
    for key in ("tiers", "cost_mode", "min_auroc_low"):
        del data[key]
    data["schema_version"] = 1
    path = tmp_path / "v1.json"
    path.write_text(json.dumps(data))
    loaded = load_profile(path)
    assert loaded.schema_version == 1
    assert loaded.tiers == {}
    assert tier_choice(loaded, "logprobs") is None


def test_tier_above_its_budget_is_invalid() -> None:
    table = make_table()
    calibration, held_out = subset(table, SPLIT.calibration), subset(table, SPLIT.held_out)
    selection = select_method(calibration, n_boot=200)
    report, reason = consider_stack(selection, calibration, held_out, n_boot=200)
    assert report is not None
    profile = build_stack_profile(report, selection, table, SPLIT, reason, model_id="org/m", n_boot=200)
    profile.tiers = {"logprobs": {"1": TierChoice(method="lexical_similarity", cost=11, auroc=0.6)}}
    assert validate_profile(profile) == ["tiers[logprobs][1]: lexical_similarity costs 11, above the tier"]
