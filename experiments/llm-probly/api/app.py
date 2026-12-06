"""FastAPI proof of concept for calibrated uncertainty."""

from __future__ import annotations

from dataclasses import replace
import re
from typing import Annotated, cast

from common.capabilities import access_level, signals_for
from common.models import model_signals
from common.registry import ACCESS_LEVELS, runnable
from fastapi import FastAPI, HTTPException, Query
from selector.profile import Profile, confidence, tier_choice

from .fallback import fallback_vote
from .profiles import find_profile, list_profiles, registry_entry
from .schemas import (
    Access,
    MethodChoiceInfo,
    MethodInfo,
    MethodsResponse,
    UncertaintyRequest,
    UncertaintyResponse,
)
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
FALLBACK_ACCESS: Access = "white_box"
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


def family_of(model: str) -> str | None:
    """Family of a profiled model from the registry (``None`` if it is not registered)."""
    spec = registry_entry(model)
    return None if spec is None else spec.family


def fallback_target(model: str, access: Access | None) -> tuple[str | None, Access, str | None]:
    """What the fallback vote runs on for a model without a profile.

    A registered model (short name or Hugging Face id) brings its signals and family from
    ``configs/registry/models.yaml``: the access level is capped at what its backend provides
    (an openai_compat server is text_only by default), and same-family profiles vote first.
    Any other Hugging Face id is assumed to run on the local Hugging Face backend.

    Args:
        model: The requested model.
        access: The caller's access level, if given.

    Returns:
        The Hugging Face id to load (``None`` for a model without one, e.g. an Ollama model),
        the access level of the vote and the model's family (``None`` if unknown).

    Raises:
        HTTPException: 404 if the model is neither registered nor a Hugging Face id.
    """
    spec = registry_entry(model)
    if spec is None:
        if not HF_ID.fullmatch(model):  # a short name or a path: nothing to load
            detail = (
                f"No profile for model: {model}. Give a Hugging Face id or a model of configs/registry/models.yaml."
            )
            raise HTTPException(status_code=404, detail=detail)
        return model, access or FALLBACK_ACCESS, None
    provided = access_level(model_signals(spec)) or "text_only"
    wanted = access or provided
    capped = min(wanted, provided, key=ACCESS_LEVELS.index)
    return spec.hf_id, cast("Access", capped), spec.family


def fallback_response(req: UncertaintyRequest) -> UncertaintyResponse:
    """Answer for a model without a profile: the method the profiled models vote for.

    The score is not calibrated (there is no calibration data for this model). A probability
    method's ``1 - u`` is returned as an uncalibrated confidence, any other method gives no
    confidence, only the raw uncertainty.

    Raises:
        HTTPException: 404 if the model is neither registered nor a Hugging Face id, 422 if no
            profiled model picks a method the API can compute within the budget and access level,
            501 if the model has no Hugging Face id (its backend is not served by the API yet).
    """
    hf_id, access, family = fallback_target(req.model, req.access)
    vote = fallback_vote(list_profiles(), access, req.budget, servable=SCORERS, family_of=family_of, family=family)
    if vote is None:
        detail = f"No profiled model picks a method the API can compute with {access} access and budget {req.budget}."
        raise HTTPException(status_code=422, detail=detail)
    if hf_id is None:
        detail = f"{req.model} runs on a backend the API cannot call yet (only Hugging Face models)."
        raise HTTPException(status_code=501, detail=detail)
    gen = generate(hf_id, req.question)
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


@app.get("/methods", response_model=MethodsResponse)
def methods(
    model: Annotated[str, Query(min_length=1, description="Short model name or Hugging Face id")],
    access: Annotated[Access, Query(description="The caller's access level")] = FALLBACK_ACCESS,
    budget: Annotated[float | None, Query(ge=0.0, description="Highest cost per question")] = None,
) -> MethodsResponse:
    """List the methods runnable for a model, access level and budget, and the one the API would use.

    Nothing is generated; this only reads the method registry and the profiles.

    Args:
        model: Short model name or Hugging Face id.
        access: The caller's access level (default ``white_box``, the local Hugging Face backend).
        budget: Highest cost per question; ``None`` = no limit.

    Returns:
        The runnable methods (cheapest first, with what they need and whether the API can compute
        them) and the choice ``POST /uncertainty`` would make, with its tier or fallback evidence.

    Raises:
        HTTPException: 404 if the model has no profile and is neither registered nor a Hugging
            Face id, 500 if its profile file is invalid. For a registered model without a profile,
            ``access`` in the response is capped at what its backend provides.
    """
    try:
        profile = find_profile(model)
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err)) from err
    vote_access, family = access, None
    if profile is None:  # the access level is capped at what a registered model's backend provides
        _, vote_access, family = fallback_target(model, access)
    limit = float("inf") if budget is None else budget
    listed = [
        MethodInfo(
            name=spec.name,
            family=spec.family,
            cost=spec.cost,
            requires=sorted(signal.value for signal in spec.requires),
            servable=spec.name in SCORERS,
        )
        for spec in runnable(signals_for(vote_access), max_cost=limit)
    ]
    response = MethodsResponse(
        model=model, access=vote_access, budget=budget, profile=profile is not None, runnable=listed
    )
    if profile is not None:
        try:
            served, tier = served_profile(profile, budget, access)
        except HTTPException as err:
            response.reason = str(err.detail)
            return response
        response.choice = MethodChoiceInfo(method=served.method.name, cost=served.method.cost, tier=tier)
        return response
    vote = fallback_vote(list_profiles(), vote_access, budget, servable=SCORERS, family_of=family_of, family=family)
    if vote is None:
        response.reason = "No profiled model picks a method the API can compute with this access level and budget."
        return response
    response.choice = MethodChoiceInfo(
        method=vote.method, cost=vote.cost, calibrated=False, fallback=True, evidence=vote.evidence
    )
    return response
