"""FastAPI proof of concept for calibrated uncertainty."""

from __future__ import annotations

from dataclasses import replace

from common.registry import ACCESS_LEVELS
from fastapi import FastAPI, HTTPException
from selector.profile import Profile, confidence, tier_choice

from .profiles import find_profile
from .schemas import UncertaintyRequest, UncertaintyResponse
from .scoring import SCORERS, generate

app = FastAPI(
    title="llm-probly uncertainty API",
    description="Answer a question and return a calibrated confidence, using the model's saved profile.",
)


def fits(profile: Profile, budget: float | None, access: str | None) -> bool:
    """Whether the profile's main choice fits the caller's budget and access level."""
    method = profile.method
    within_budget = budget is None or method.cost <= budget
    within_access = access is None or ACCESS_LEVELS.index(method.access) <= ACCESS_LEVELS.index(access)
    return within_budget and within_access


def served_profile(profile: Profile, budget: float | None, access: str | None) -> tuple[Profile, str | None]:
    """The profile to serve: the main choice if it fits, else the budget tier that fits.

    A tier is turned into a profile with that method and its calibration, so scoring and
    ``confidence`` work the same way for both.

    Args:
        profile: The model's profile.
        budget: The caller's budget; ``None`` = no limit.
        access: The caller's access level; ``None`` = no restriction.

    Returns:
        The profile to serve and the tier key (``None`` for the main choice).

    Raises:
        HTTPException: 422 if neither the main choice nor any tier fits.
    """
    if fits(profile, budget, access):
        return profile, None
    level = access or profile.method.access
    choice = tier_choice(profile, level, budget)
    if choice is None:
        detail = f"Method '{profile.method.name}' costs {profile.method.cost:g} and needs {profile.method.access}"
        if not profile.tiers:
            detail += "; the profile has no budget tiers (schema v1)."
        else:
            detail += f"; no tier fits budget {budget} with {level} access."
        raise HTTPException(status_code=422, detail=detail)
    key = next(k for k, v in profile.tiers[level].items() if v is choice)
    method = replace(profile.method, name=choice.method, cost=choice.cost, probability=choice.probability)
    return replace(profile, method=method, calibration=choice.calibration), key


@app.post("/uncertainty", response_model=UncertaintyResponse)
def uncertainty(req: UncertaintyRequest) -> UncertaintyResponse:
    """Answer a question and return a calibrated confidence.

    Args:
        req: Question, model (short name or Hugging Face id), optional budget and access level.

    Returns:
        Answer, calibrated confidence, the method that was used and its cost. If the
        profile's main choice does not fit the budget or access level, the profile's
        budget tier is used (``tier`` in the response). If the model produces an empty
        answer, the confidence is 0.0.

    Raises:
        HTTPException: 404 if no profile exists for the model, 422 if no method of the
            profile fits the budget and access level, 501 if the API cannot compute the
            method yet, 500 if the profile file is invalid or cannot calibrate the score.
    """
    try:
        profile = find_profile(req.model)
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err)) from err
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No profile for model: {req.model}")

    profile, tier = served_profile(profile, req.budget, req.access)
    method = profile.method
    scorer = SCORERS.get(method.name)
    if scorer is None:
        raise HTTPException(
            status_code=501,
            detail=f"The API cannot compute '{method.name}' yet. Supported: {', '.join(sorted(SCORERS))}.",
        )

    gen = generate(profile.model_id, req.question)
    score = scorer(gen)
    if score is None:  # the model produced no scored tokens, so there is nothing to trust
        conf = 0.0
    else:
        try:
            conf = float(confidence(profile, score))
        except ValueError as err:
            raise HTTPException(status_code=500, detail=str(err)) from err
    return UncertaintyResponse(
        answer=gen.answer,
        confidence=min(1.0, max(0.0, conf)),
        method=method.name,
        cost=method.cost,
        uncertainty=score,
        tier=tier,
    )
