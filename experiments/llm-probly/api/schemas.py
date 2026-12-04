"""Request and response models for the uncertainty API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Access = Literal["text_only", "logprobs", "white_box"]


class UncertaintyRequest(BaseModel):
    """Body of ``POST /uncertainty``.

    Attributes:
        question: The question to answer.
        model: Short model name (e.g. ``qwen1.5b``, the file name in
            ``profiles/``) or Hugging Face id.
        budget: Optional maximum relative cost per question (1 = greedy
            answer only, as in ``method.cost`` of the profile). If the model's
            chosen method costs more, the profile's budget tier is used instead.
        access: Optional access level of the caller (``text_only``, ``logprobs``,
            ``white_box``). If the chosen method needs more, the tier for this
            access level is used instead. ``None`` = no restriction.
    """

    question: str = Field(min_length=1)
    model: str = Field(min_length=1)
    budget: float | None = Field(default=None, ge=0.0)
    access: Access | None = None


class UncertaintyResponse(BaseModel):
    """Body returned by ``POST /uncertainty``.

    Attributes:
        answer: The model's answer.
        confidence: Confidence in [0, 1]; calibrated unless ``calibrated`` is false.
            ``None`` if there is no calibration and the score is not a probability.
        method: Name of the uncertainty method that was used.
        cost: Relative cost per question of that method, generation included.
        uncertainty: The method's raw uncertainty (higher = more uncertain).
        tier: Budget tier key of the profile that was used (``"1"``, ``"2"``, ...,
            ``"inf"``), or ``None`` for the profile's main choice.
        calibrated: False if ``confidence`` does not come from a fitted calibration.
        fallback: True if the model has no profile and the method was voted by others.
        evidence: For a fallback: which profile chose which method (``"qwen0.5b: msp"``).
        recommended_benchmark: For a fallback: how to benchmark the model for a calibrated profile.
    """

    answer: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    method: str
    cost: float
    uncertainty: float | None = None
    tier: str | None = None
    calibrated: bool = True
    fallback: bool = False
    evidence: list[str] = Field(default_factory=list)
    recommended_benchmark: str | None = None


class MethodInfo(BaseModel):
    """One method that is runnable with the requested access level and budget."""

    name: str
    family: str
    cost: float
    requires: list[str]
    servable: bool = Field(description="True if the API can compute this method today")


class MethodChoiceInfo(BaseModel):
    """The method ``POST /uncertainty`` would use for this model, access level and budget."""

    method: str
    cost: float
    tier: str | None = None
    calibrated: bool = True
    fallback: bool = False
    evidence: list[str] = Field(default_factory=list)


class MethodsResponse(BaseModel):
    """Body returned by ``GET /methods``.

    Attributes:
        model: The model as given.
        access: The access level the list is for.
        budget: The budget the list is for (``None`` = no limit).
        profile: True if the model has a profile.
        runnable: Every method that is runnable with that access level and budget, cheapest first.
        choice: What ``POST /uncertainty`` would use, or ``None`` if nothing fits.
        reason: Why there is no choice, if there is none.
    """

    model: str
    access: Access
    budget: float | None = None
    profile: bool
    runnable: list[MethodInfo]
    choice: MethodChoiceInfo | None = None
    reason: str | None = None
