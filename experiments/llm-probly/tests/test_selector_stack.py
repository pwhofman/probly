"""Tests for choosing the stack: its parameters, the profile and the decision rule."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from selector.combine import fit_stack, stack_parameters, stack_uncertainty as sklearn_stack_uncertainty
from selector.profile import STACK, confidence, load_profile, save_profile, stack_uncertainty, validate_profile
from selector.select import build_stack_profile, consider_stack, select_method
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
    # msp (1) + p_true_zeroshot (1 extra call) + lexical_similarity (10 samples) = 12
    report, reason = consider_stack(selection, calibration, held_out, max_cost=11, n_boot=200)
    assert report is None
    assert "above the budget 11" in reason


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
    assert profile.method.cost == 12
    assert profile.method.access == "logprobs"
    assert profile.held_out_metrics is not None
    assert profile.held_out_metrics.auroc > max(profile.candidates[m].auroc for m in MEMBERS)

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
