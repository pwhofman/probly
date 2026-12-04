"""FastAPI proof of concept for calibrated uncertainty."""

from __future__ import annotations

from dataclasses import replace
import re

from common.registry import ACCESS_LEVELS
from fastapi import FastAPI, HTTPException
from selector.profile import Profile, confidence, tier_choice

from .fallback import fallback_vote
from .profiles import find_profile, list_profiles
from .schemas import UncertaintyRequest, UncertaintyResponse
from .scoring import SCORERS, generate

app = FastAPI(
    title="llm-probly uncertainty API",
    description="Answer a question and return a calibrated confidence, using the model's saved profile.",
)


# Next step for a model without a profile (plan 4.3, step 5). The time estimate comes from
# ``cli plan``; a per-model estimate here needs the model size from configs/models.yaml.
RECOMMENDED_BENCHMARK = (
    "Benchmark this model for a calibrated profile: copy configs/qwen0.5b_triviaqa_200.yaml, set the model, "
    "run `uv run python -m cli plan --config <file>` for the runs and their estimated time, then "
    "`uv run python -m cli run --config <file>` and `uv run python -m selector.select --save`."
)
# Access level assumed for a model without a profile when the request gives none: the
# Hugging Face backend runs it locally, so every signal is available.
FALLBACK_ACCESS = "white_box"
# "organisation/model", as on the Hugging Face hub; no path tricks such as "../x".
HF_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")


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
        HTTPException: 404 if no profile exists and the model is not a Hugging Face id,
            422 if no method fits the budget and access level, 501 if the API cannot compute
            the method yet, 500 if the profile file is invalid or cannot calibrate the score.
    """
    try:
        profile = find_profile(req.model)
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err)) from err
    if profile is None:
        return fallback_response(req)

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


def fallback_response(req: UncertaintyRequest) -> UncertaintyResponse:
    """Answer for a model without a profile: the method the profiled models vote for.

    The score is not calibrated (there is no calibration data for this model). A probability
    method's ``1 - u`` is returned as an uncalibrated confidence, any other method gives no
    confidence, only the raw uncertainty.

    Raises:
        HTTPException: 404 if the model is not a Hugging Face id (nothing to load), 422 if no profiled
            model picks a method the API can compute within the budget and access level.
    """
    if not HF_ID.fullmatch(req.model):  # a short name or a path: nothing to load
        detail = f"No profile for model: {req.model}. Give a Hugging Face id to use the fallback vote."
        raise HTTPException(status_code=404, detail=detail)
    access = req.access or FALLBACK_ACCESS
    vote = fallback_vote(list_profiles(), access, req.budget, servable=SCORERS)
    if vote is None:
        detail = f"No profiled model picks a method the API can compute with {access} access and budget {req.budget}."
        raise HTTPException(status_code=422, detail=detail)
    gen = generate(req.model, req.question)
    score = SCORERS[vote.method](gen)
    conf = None
    if score is None:
        conf = 0.0
    elif vote.probability:
        conf = min(1.0, max(0.0, 1.0 - score))
    return UncertaintyResponse(
        answer=gen.answer,
        confidence=conf,
        method=vote.method,
        cost=vote.cost,
        uncertainty=score,
        calibrated=False,
        fallback=True,
        evidence=vote.evidence,
        recommended_benchmark=RECOMMENDED_BENCHMARK,
    )
