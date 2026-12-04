"""Fallback for a model without a profile: let the benchmarked models vote (plan 4.3).

The rule, step by step:

1. Keep only the methods that are runnable with the caller's signals and fit the budget
   (``common.registry.runnable``), and that the API can compute (``api.scoring.SCORERS``).
2. If models of the same family have profiles, only they vote.
3. Otherwise every profile votes.
4. Each profile votes for its own choice at that access level and budget (its budget tier
   in schema 2, its main method in schema 1). The method with the most votes wins; ties go
   to the cheaper method, then to the name.

The result carries the evidence (which model voted for what), so the response can say
why this method was used. The score cannot be calibrated: there is no calibration data
for this model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from common.capabilities import signals_for
from common.registry import ACCESS_LEVELS, get, runnable
from selector.profile import tier_choice

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from selector.profile import Profile


@dataclass(frozen=True)
class Vote:
    """Outcome of the fallback vote.

    Attributes:
        method: The winning method.
        cost: Its cost per question.
        probability: True if ``1 - uncertainty`` is a probability (shown as an uncalibrated confidence).
        evidence: One entry per voting model, e.g. ``"qwen0.5b: likelihood_mean"``.
    """

    method: str
    cost: float
    probability: bool
    evidence: list[str]


def profile_pick(profile: Profile, access: str, budget: float | None) -> str | None:
    """The method a profile chose for this access level and budget, or None if none fits."""
    if profile.tiers:
        choice = tier_choice(profile, access, budget)
        return None if choice is None else choice.method
    method = profile.method
    within_budget = budget is None or method.cost <= budget
    within_access = ACCESS_LEVELS.index(method.access) <= ACCESS_LEVELS.index(access)
    return method.name if within_budget and within_access else None


def fallback_vote(
    profiles: list[Profile],
    access: str,
    budget: float | None = None,
    servable: Collection[str] | None = None,
    family_of: Callable[[str], str | None] | None = None,
    family: str | None = None,
) -> Vote | None:
    """Choose a method for a model without a profile by a vote of the profiled models.

    Args:
        profiles: The saved profiles (one per benchmarked model).
        access: The caller's access level.
        budget: The caller's budget; ``None`` = no limit.
        servable: Methods the API can compute; ``None`` = no restriction.
        family_of: Maps a profile's model name to its family (from ``configs/models.yaml``).
        family: The new model's family; with ``family_of``, same-family profiles vote first.

    Returns:
        The vote, or None if no profile picks an allowed method.
    """
    limit = math.inf if budget is None else budget
    allowed = {spec.name for spec in runnable(signals_for(access), max_cost=limit)}
    if servable is not None:
        allowed &= set(servable)
    voters = profiles
    if family is not None and family_of is not None:
        same_family = [p for p in profiles if family_of(p.model) == family]
        if any(profile_pick(p, access, budget) in allowed for p in same_family):
            voters = same_family
    picks = {p.model: profile_pick(p, access, budget) for p in voters}
    votes: dict[str, int] = {}
    for method in picks.values():
        if method in allowed:
            votes[method] = votes.get(method, 0) + 1
    if not votes:
        return None
    winner = min(votes, key=lambda m: (-votes[m], get(m).cost, m))
    spec = get(winner)
    evidence = [f"{model}: {method or 'no method fits'}" for model, method in picks.items()]
    return Vote(method=winner, cost=spec.cost, probability=spec.probability, evidence=evidence)
