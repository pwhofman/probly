"""The per-model profile, the selector's result as one JSON file.

The selector runs once per model and writes ``profiles/<model>.json``.
The API and the demo only read this file; they never run the selector.
The full field list is documented in CONTRACT.md, section "Profile".

Run from ``experiments/llm-probly`` to check a saved profile::

    uv run python -m selector.profile profiles/qwen1.5b.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

# Version 2 adds the budget tiers (``Profile.tiers``) and the selector settings.
# Version 1 files still load; they have no tiers.
SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = (1, 2)
PROFILES_ROOT = Path(__file__).resolve().parent.parent / "profiles"

Family = Literal["agreement", "self_eval", "baseline", "hybrid"]
# Same values as the method registry (common/registry.py); tests/test_registry.py checks they agree.
Access = Literal["text_only", "logprobs", "white_box"]
CalibrationType = Literal["none", "platt", "isotonic"]

FAMILIES = ("agreement", "self_eval", "baseline", "hybrid")
ACCESS_LEVELS = ("text_only", "logprobs", "white_box")
CALIBRATION_TYPES = ("none", "platt", "isotonic")
# Budgets (generation passes per question) the selector precomputes a choice for, so the API
# can serve a lower budget without rerunning it: greedy only, one extra call, samples, samples +
# NLI, + one more call, unlimited. JSON has no infinity, so the keys are strings.
BUDGET_TIERS: dict[str, float] = {"1": 1.0, "2": 2.0, "11": 11.0, "12": 12.0, "13": 13.0, "inf": math.inf}

# Name of the method combination (selector/combine.py) when the selector chooses it.
STACK = "stack"


@dataclass
class Metrics:
    """AUROC and PRR of one method on one part of the data, with 95 % bootstrap intervals."""

    auroc: float
    auroc_low: float
    auroc_high: float
    prr: float
    prr_low: float
    prr_high: float


@dataclass
class MethodChoice:
    """The method the selector chose for this model.

    Attributes:
        name: Method name, same as its plugin and result file (e.g. ``"p_true_zeroshot"``),
            or ``"stack"`` when the method combination was chosen.
        family: Method family, as declared in the plugin (CONTRACT.md).
        access: What the method needs from the model (``common/registry.py``).
        cost: Generation passes per question, greedy answer included (``common/registry.py``).
        parameters: Settings the API needs to run the method (e.g. ``{"n_samples": 10}``).
            For ``"stack"``: ``methods``, ``weights``, ``intercept`` and per method ``knots``
            (``x``, ``y``: its quantile normalization); see ``stack_uncertainty``.
        probability: True if ``1 - uncertainty`` is already a probability of being correct.
        support_level: Support level (0-3, ``docs/support.md``) of this method on this model's
            run when the profile was made; for a stack the lowest level of its members.
            ``None`` in profiles made before support levels existed.
        support_ceiling: The level it reaches once the pending checks are made (a failed check
            caps it); ``None`` like ``support_level``.
    """

    name: str
    family: Family
    access: Access
    cost: float
    parameters: dict[str, Any] = field(default_factory=dict)
    probability: bool = False
    support_level: int | None = None
    support_ceiling: int | None = None


@dataclass
class Calibration:
    """Maps the method's raw uncertainty to a confidence in [0, 1].

    Attributes:
        type: ``"none"`` (not calibrated yet), ``"platt"`` or ``"isotonic"``.
        parameters: ``platt``: ``a`` and ``b``, confidence = 1 / (1 + exp(a * u + b)).
            ``isotonic``: ``x`` (increasing uncertainties) and ``y`` (confidences),
            linear interpolation in between, constant outside.
        ece_before: ECE of the uncalibrated score on the held-out part (only for
            probability methods, otherwise None).
        ece_after: ECE after calibration on the held-out part.
    """

    type: CalibrationType = "none"
    parameters: dict[str, Any] = field(default_factory=dict)
    ece_before: float | None = None
    ece_after: float | None = None


@dataclass
class TierChoice:
    """The selector's choice for one access level and one budget tier.

    Attributes:
        method: Chosen single method.
        cost: Its cost per question (``common/registry.py``).
        auroc: Its AUROC on the calibration part.
        probability: True if ``1 - uncertainty`` is already a probability.
        calibration: Map from its raw uncertainty to a confidence, fitted like the main one.
        support_level: Support level of the method on this model (see ``MethodChoice``).
        support_ceiling: Level once the pending checks are made (see ``MethodChoice``).
    """

    method: str
    cost: float
    auroc: float
    probability: bool = False
    calibration: Calibration = field(default_factory=Calibration)
    support_level: int | None = None
    support_ceiling: int | None = None


@dataclass
class Profile:
    """Everything the API and the demo need to know about one model.

    Attributes:
        model: Short model name, as in ``data/`` and ``results/`` (e.g. ``"qwen1.5b"``).
        model_id: Hugging Face id, from the score files (e.g. ``"Qwen/Qwen2.5-1.5B-Instruct"``).
        dataset: Dataset the selector was run on (e.g. ``"triviaqa"``).
        n_questions: Number of questions in the run.
        split_seed: Seed of the calibration / held-out split (selector.split).
        calibration_size: Number of questions the selector chose and fitted on.
        method: The chosen method.
        reason: One sentence on why, shown in the demo.
        calibration_metrics: Metrics of the chosen method on the calibration part.
        held_out_metrics: Metrics of the chosen method on the held-out part (filled by ``--save``).
        calibration: How to turn the raw score into a confidence.
        candidates: Calibration-part metrics of every method that was compared.
        tiers: Per access level, per budget tier key (``BUDGET_TIERS``): the choice within
            that budget, or ``None`` if no method fits (schema 2; empty in version 1 files).
        cost_mode: Cost mode the selector ran with (``selector.select.COST_MODES``).
        min_auroc_low: Quality guard the selector ran with.
        schema_version: Version of this format, one of ``SUPPORTED_SCHEMA_VERSIONS``.
        created_at: When the profile was written (UTC, ISO 8601).
    """

    model: str
    model_id: str
    dataset: str
    n_questions: int
    split_seed: int
    calibration_size: int
    method: MethodChoice
    reason: str
    calibration_metrics: Metrics
    held_out_metrics: Metrics | None = None
    calibration: Calibration = field(default_factory=Calibration)
    candidates: dict[str, Metrics] = field(default_factory=dict)
    tiers: dict[str, dict[str, TierChoice | None]] = field(default_factory=dict)
    cost_mode: str = "aware"
    min_auroc_low: float = 0.5
    schema_version: int = SCHEMA_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


def validate_profile(profile: Profile) -> list[str]:
    """Return a list of problems; an empty list means the profile is valid."""
    problems = []
    if profile.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        problems.append(f"schema_version is {profile.schema_version}, expected one of {SUPPORTED_SCHEMA_VERSIONS}")
    if profile.method.family not in FAMILIES:
        problems.append(f"method.family must be one of {FAMILIES}, got {profile.method.family!r}")
    if profile.method.access not in ACCESS_LEVELS:
        problems.append(f"method.access must be one of {ACCESS_LEVELS}, got {profile.method.access!r}")
    if not (math.isfinite(profile.method.cost) and profile.method.cost >= 0):
        problems.append(f"method.cost must be a number >= 0, got {profile.method.cost}")
    if not 0 < profile.calibration_size < profile.n_questions:
        problems.append(f"calibration_size must be between 1 and {profile.n_questions - 1}")
    problems.extend(_calibration_problems(profile.calibration))
    if profile.method.name == STACK:
        problems.extend(_stack_problems(profile.method.parameters))
    problems.extend(_support_problems("method", profile.method.support_level, profile.method.support_ceiling))
    problems.extend(_tier_problems(profile.tiers))
    return problems


def _support_problems(where: str, level: int | None, ceiling: int | None) -> list[str]:
    """Check a support level and its ceiling: both unset, or 0 <= level <= ceiling <= 3."""
    if level is None and ceiling is None:
        return []
    if level is None or ceiling is None or not 0 <= level <= ceiling <= 3:
        return [f"{where}: support level {level} and ceiling {ceiling} must satisfy 0 <= level <= ceiling <= 3"]
    return []


def _tier_problems(tiers: dict[str, dict[str, TierChoice | None]]) -> list[str]:
    """Check the access levels, tier keys and calibrations of the budget tiers."""
    problems = []
    for access, by_budget in tiers.items():
        if access not in ACCESS_LEVELS:
            problems.append(f"tiers: unknown access level {access!r}")
        for key, choice in by_budget.items():
            if key not in BUDGET_TIERS:
                problems.append(f"tiers[{access}]: unknown budget tier {key!r}, expected one of {list(BUDGET_TIERS)}")
            elif choice is not None and choice.cost > BUDGET_TIERS[key]:
                problems.append(f"tiers[{access}][{key}]: {choice.method} costs {choice.cost:g}, above the tier")
            if choice is not None:
                problems.extend(f"tiers[{access}][{key}]: {p}" for p in _calibration_problems(choice.calibration))
                problems.extend(
                    _support_problems(f"tiers[{access}][{key}]", choice.support_level, choice.support_ceiling)
                )
    return problems


def tier_choice(profile: Profile, access: str, budget: float | None = None) -> TierChoice | None:
    """The precomputed choice for an access level and a budget (the API's lookup).

    The largest tier that fits the budget is used, e.g. budget 5 -> tier ``"2"``.

    Args:
        profile: A schema-2 profile with tiers.
        access: The access level the caller has.
        budget: Highest cost per question; ``None`` = no limit.

    Returns:
        The choice, or ``None`` if the profile has no tiers for that access level or no
        method fits the budget.
    """
    by_budget = profile.tiers.get(access, {})
    limit = math.inf if budget is None else budget
    fitting = [key for key, value in BUDGET_TIERS.items() if value <= limit and key in by_budget]
    if not fitting:
        return None
    return by_budget[max(fitting, key=lambda key: BUDGET_TIERS[key])]


def _stack_problems(parameters: dict[str, Any]) -> list[str]:
    """Check that a stack's parameters can be applied by ``stack_uncertainty``."""
    missing = {"methods", "weights", "intercept", "knots"} - parameters.keys()
    if missing:
        return [f"stack parameters miss {sorted(missing)}"]
    methods, weights, knots = parameters["methods"], parameters["weights"], parameters["knots"]
    if not methods or len(methods) != len(weights):
        return ["stack needs one weight per method"]
    if set(knots) != set(methods):
        return ["stack needs quantile knots for every method"]
    return []


def _calibration_problems(calibration: Calibration) -> list[str]:
    """Check that the calibration type and its parameters fit together."""
    params = calibration.parameters
    if calibration.type not in CALIBRATION_TYPES:
        return [f"calibration.type must be one of {CALIBRATION_TYPES}, got {calibration.type!r}"]
    if calibration.type == "platt" and not {"a", "b"} <= params.keys():
        return ["platt calibration needs parameters a and b"]
    if calibration.type == "isotonic":
        x, y = params.get("x", []), params.get("y", [])
        if not x or len(x) != len(y):
            return ["isotonic calibration needs non-empty x and y of the same length"]
        if np.any(np.diff(x) < 0):
            return ["isotonic calibration x must be increasing"]
        if min(y) < 0 or max(y) > 1:
            return ["isotonic calibration y must lie in [0, 1]"]
    return []


def save_profile(profile: Profile, path: str | Path | None = None) -> Path:
    """Check the profile and write it as JSON.

    Args:
        profile: The profile to save.
        path: Target file. Defaults to ``profiles/<model>.json``.

    Returns:
        The path that was written.

    Raises:
        ValueError: If the profile is invalid.
    """
    problems = validate_profile(profile)
    if problems:
        raise ValueError(f"{profile.model}: " + "; ".join(problems))
    path = Path(path) if path is not None else PROFILES_ROOT / f"{profile.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(profile), indent=2) + "\n")
    return path


def load_profile(path: str | Path) -> Profile:
    """Read and check a profile written by ``save_profile``.

    Raises:
        ValueError: If a field is missing, unknown or invalid, or the schema version differs.
    """
    data = json.loads(Path(path).read_text())
    try:
        fields: dict[str, Any] = {
            **data,
            "method": MethodChoice(**data["method"]),
            "calibration_metrics": Metrics(**data["calibration_metrics"]),
            "held_out_metrics": Metrics(**data["held_out_metrics"]) if data.get("held_out_metrics") else None,
            "calibration": Calibration(**data.get("calibration", {})),
            "candidates": {name: Metrics(**m) for name, m in data.get("candidates", {}).items()},
            "tiers": {
                access: {key: _tier_from_dict(choice) for key, choice in by_budget.items()}
                for access, by_budget in data.get("tiers", {}).items()
            },
        }
        profile = Profile(**fields)
    except (KeyError, TypeError) as error:
        msg = f"{path}: not a valid profile ({error})"
        raise ValueError(msg) from error
    problems = validate_profile(profile)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return profile


def stack_uncertainty(parameters: dict[str, Any], scores: Mapping[str, ArrayLike]) -> np.ndarray:
    """Uncertainty of the stack, ``1 - P(correct)``, from its members' raw uncertainties.

    Same numbers as ``selector.combine.stack_uncertainty`` on the fitted sklearn model,
    computed from the profile alone, so the API needs no sklearn object.

    Args:
        parameters: ``profile.method.parameters`` of a stack profile.
        scores: Raw uncertainty of every member method, one value or an array each.

    Returns:
        The stack's uncertainty in [0, 1]; pass it to ``confidence`` like any other method's.

    Raises:
        KeyError: If a member method's score is missing.
    """
    z = np.asarray(parameters["intercept"], dtype=float)
    for method, weight in zip(parameters["methods"], parameters["weights"], strict=True):
        knots = parameters["knots"][method]
        u = np.asarray(scores[method], dtype=float)
        z = z + weight * np.interp(u, knots["x"], knots["y"], left=0.0, right=1.0)
    return 1.0 - 1.0 / (1.0 + np.exp(-z))


def _tier_from_dict(data: dict[str, Any] | None) -> TierChoice | None:
    """Rebuild one tier entry read from JSON."""
    if data is None:
        return None
    return TierChoice(
        method=data["method"],
        cost=float(data["cost"]),
        auroc=float(data["auroc"]),
        probability=bool(data.get("probability", False)),
        calibration=Calibration(**data.get("calibration", {})),
        support_level=data.get("support_level"),
        support_ceiling=data.get("support_ceiling"),
    )


def confidence(profile: Profile, uncertainty: ArrayLike) -> np.ndarray:
    """Turn the chosen method's raw uncertainty into a confidence in [0, 1].

    This is the one function the API calls after scoring an answer.

    Args:
        profile: Profile of the model that produced the answer.
        uncertainty: Raw uncertainty (higher = more uncertain), one value or an array.
            For a stack profile: the output of ``stack_uncertainty``.

    Returns:
        Confidence that the answer is correct, same shape as ``uncertainty``.

    Raises:
        ValueError: If the profile is not calibrated and the method's score is not a probability.
    """
    u = np.asarray(uncertainty, dtype=float)
    cal = profile.calibration
    if cal.type == "platt":
        return 1.0 / (1.0 + np.exp(cal.parameters["a"] * u + cal.parameters["b"]))
    if cal.type == "isotonic":
        return np.interp(u, cal.parameters["x"], cal.parameters["y"])
    if profile.method.probability:
        return np.clip(1.0 - u, 0.0, 1.0)
    msg = f"{profile.model}: {profile.method.name} is not calibrated yet and its score is not a probability"
    raise ValueError(msg)


def main() -> None:
    """Load a profile, check it and print a short summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    profile = load_profile(args.path)
    m = profile.calibration_metrics
    print(f"{profile.model} ({profile.model_id}), schema v{profile.schema_version}")
    print(
        f"  method       {profile.method.name} ({profile.method.family}, {profile.method.access}, "
        f"cost {profile.method.cost:g})"
    )
    print(f"  reason       {profile.reason}")
    print(
        f"  AUROC        {m.auroc:.3f} [{m.auroc_low:.3f}, {m.auroc_high:.3f}] on {profile.calibration_size} "
        f"calibration questions"
    )
    print(f"  calibration  {profile.calibration.type}")
    if profile.method.support_level is not None:
        level, ceiling = profile.method.support_level, profile.method.support_ceiling
        cap = f" (reaches {ceiling} once the pending checks are made)" if ceiling != level else ""
        print(f"  support      level {level}{cap}, see docs/support.md")


if __name__ == "__main__":
    main()
