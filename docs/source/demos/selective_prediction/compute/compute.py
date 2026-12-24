"""Compute the data of the selective prediction demo: an ensemble on MNIST that may abstain.

Trains a small ensemble on few images, so that it makes some mistakes to abstain on, and writes
``../assets/data.js``. Run from the repository's root::

    uv run python docs/source/demos/selective_prediction/compute/compute.py
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import nn

from probly.method import ensemble
from probly.metrics import log_loss_per_instance
from probly.quantification import scoring_rule_decomposition
from probly.representer import representer
from probly.selective_prediction import selective_predictor, selector
from probly_benchmark.data import load_mnist

if TYPE_CHECKING:
    from collections.abc import Callable

OUT = Path(__file__).resolve().parent.parent / "assets" / "data.js"

NUM_TRAIN, NUM_CALIB, NUM_TEST, NUM_TILES = 1000, 2000, 4000, 96
NUM_MEMBERS, EPOCHS = 5, 60
DELTA = 0.1
KINDS = ("total", "aleatoric", "epistemic")
COVERAGES = [percent / 100 for percent in range(5, 101)]
RISKS = [per_mille / 1000 for per_mille in range(5, 105, 5)]


def subset(data: Any, start: int, size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401
    """Take ``size`` images and labels of a shuffled MNIST split, beginning at ``start``."""
    order = torch.randperm(len(data.data), generator=torch.Generator().manual_seed(seed))[start : start + size]
    return data.data[order].float() / 255, data.targets[order]


def train(model: Any, x: torch.Tensor, y: torch.Tensor) -> None:  # noqa: ANN401
    """Train every member on its own, in minibatches."""
    for member in model:
        optimizer = torch.optim.Adam(member.parameters(), lr=1e-3)
        member.train()
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(x)).split(64):
                optimizer.zero_grad()
                nn.functional.cross_entropy(member(x[batch]), y[batch]).backward()
                optimizer.step()
        member.eval()


def notion(kind: str) -> Callable[[Any], Any]:
    """The entropy-based uncertainty of one kind.

    The decomposition of the log loss, since the epistemic part of the zero-one loss is zero wherever all members
    predict the same class. The loss of the predictor stays the zero-one loss, which the risk rule needs.
    """
    return lambda representation: getattr(scoring_rule_decomposition(representation, log_loss_per_instance), kind)


def fit(rep: Any, kind: str, x: torch.Tensor, y: torch.Tensor | None, **rule: float) -> float | None:  # noqa: ANN401
    """Threshold of a rule fitted on calibration data, or ``None`` if no threshold can be certified."""
    predictor = selective_predictor(rep, selector=selector(**cast("Any", rule), notion=notion(kind)))
    try:
        predictor.calibrate(y, x)
    except ValueError as error:
        if "No threshold could be certified" not in str(error):
            raise
        return None
    return cast("Any", predictor).selector.threshold


def shorten(value: float) -> float:
    """Round to 7 significant digits, to keep the file small."""
    return float(f"{value:.7g}")


def main() -> None:
    """Train, calibrate, predict, and write the data."""
    torch.manual_seed(0)
    train_loader, test_loader = load_mnist()
    x_train, y_train = subset(train_loader.dataset, 0, NUM_TRAIN, seed=0)
    x_calib, y_calib = subset(test_loader.dataset, 0, NUM_CALIB, seed=1)
    x_test, y_test = subset(test_loader.dataset, NUM_CALIB, NUM_TEST, seed=1)

    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    model = ensemble(net, num_members=NUM_MEMBERS, reset_params=True, predictor_type="logit_classifier")
    train(model, x_train, y_train)
    rep = representer(model)

    kinds: dict[str, Any] = {}
    prediction = probabilities = np.empty(0)
    for kind in KINDS:
        out = selective_predictor(rep, selector=selector(threshold=math.inf, notion=notion(kind))).predict(x_test)
        prediction = out.prediction.numpy()
        probabilities = out.decision.probabilities.numpy()
        uncertainty = out.uncertainty.numpy().astype(float)
        thresholds = {
            "coverage": [fit(rep, kind, x_calib, None, coverage=target) for target in COVERAGES],
            "risk": [fit(rep, kind, x_calib, y_calib, risk=target, delta=DELTA) for target in RISKS],
        }
        rounded = np.array([shorten(value) for value in uncertainty])
        largest = float(rounded.max())
        for fitted in thresholds.values():
            for index, threshold in enumerate(fitted):
                if threshold is None:
                    continue
                short = min(shorten(threshold), largest)  # JSON has no infinity
                if not np.array_equal(rounded <= short, uncertainty <= threshold):
                    msg = f"Rounding changes what is accepted ({kind}, threshold {threshold})."
                    raise ValueError(msg)
                fitted[index] = short
        kinds[kind] = {"uncertainty": rounded.tolist(), "thresholds": thresholds}

    wrong = prediction != y_test.numpy()
    # One random image out of each of equally large steps from the most certain to the least certain.
    rng = np.random.default_rng(0)
    order = np.argsort(kinds["total"]["uncertainty"], kind="stable")
    tiles = [int(rng.choice(step)) for step in np.array_split(order, NUM_TILES)]
    pixels = (x_test[tiles] * 255).byte().numpy()
    data = {
        "sizes": {"train": NUM_TRAIN, "calib": NUM_CALIB, "test": NUM_TEST, "members": NUM_MEMBERS},
        "delta": DELTA,
        "coverages": COVERAGES,
        "risks": RISKS,
        "wrong": "".join("1" if value else "0" for value in wrong),
        "kinds": kinds,
        "tiles": {
            "index": tiles,
            "label": y_test[tiles].tolist(),
            "prediction": prediction[tiles].tolist(),
            "probabilities": [[round(float(p), 3) for p in row] for row in probabilities[tiles]],
            "pixels": base64.b64encode(pixels.tobytes()).decode(),
        },
    }
    OUT.write_text(f"window.PROBLY_DEMO_SELECTIVE = {json.dumps(data, separators=(',', ':'))};\n", encoding="utf-8")

    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")  # noqa: T201
    print(f"error without abstaining {wrong.mean():.3f}, in the gallery {wrong[tiles].mean():.3f}")  # noqa: T201
    for kind, values in kinds.items():
        uncertainty = np.array(values["uncertainty"])
        for rule, targets in (("coverage", COVERAGES), ("risk", RISKS)):
            fitted = values["thresholds"][rule]
            certified = sum(threshold is not None for threshold in fitted)
            at = targets.index(0.8 if rule == "coverage" else 0.03)
            threshold = fitted[at]
            mask = uncertainty <= (-math.inf if threshold is None else threshold)
            risk = wrong[mask].mean() if mask.any() else math.nan
            print(  # noqa: T201
                f"{kind:9} {rule} {targets[at]}: coverage {mask.mean():.4f} risk {risk:.4f}, "
                f"{certified}/{len(targets)} targets fitted"
            )


if __name__ == "__main__":
    main()
