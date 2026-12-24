"""Compute the data of the selective prediction demo: networks that classify satellite photos and may abstain.

Trains an ensemble of ResNet-18 on a few of EuroSAT's photos, without one of its classes, fits probly's selectors on
others, and writes ``../assets/data.js`` for a third part and for photos unlike those it was trained on: the class it
was never shown, and blood cells. Runs on the GPU if there is one. Run from the repository's root::

    uv run python docs/source/demos/selective_prediction/compute/compute.py
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import time
from typing import Any, cast
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.datasets import EuroSAT
from torchvision.models import ResNet18_Weights, resnet18

from probly.decider import categorical_from_mean
from probly.method.ensemble import ensemble
from probly.metrics import log_loss_per_instance
from probly.quantification import scoring_rule_decomposition
from probly.representer import representer
from probly.selective_prediction import selector
from probly_benchmark.paths import DATA_PATH

OUT = Path(__file__).resolve().parent.parent / "assets" / "data.js"

NUM_TRAIN, NUM_CALIB, NUM_TEST, NUM_TILES = 1000, 5000, 5000, 96  # few to train on, so that there are some errors
NUM_UNFAMILIAR, NUM_UNFAMILIAR_TILES = 1000, 12  # of each kind
NUM_MEMBERS, EPOCHS, TRAIN_BATCH, LEARNING_RATE = 5, 30, 64, 5e-4
HELD_OUT = "Highway"  # the class that the networks are never shown
BLOOD_URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"  # CC BY 4.0
BLOOD_MD5 = "7053d0359d879ad8a5505303e11de1dc"
DELTA = 0.1
KINDS = ("total", "aleatoric", "epistemic")
CLASSES = {  # EuroSAT's names of the classes, and the demo's
    "AnnualCrop": "annual crops",
    "Forest": "forest",
    "HerbaceousVegetation": "wild vegetation",
    "Highway": "highway",
    "Industrial": "industry",
    "Pasture": "pasture",
    "PermanentCrop": "permanent crops",
    "Residential": "housing",
    "River": "river",
    "SeaLake": "sea or lake",
}
COVERAGES = [percent / 100 for percent in range(5, 101)]
METHODS = ("learn_then_test", "sgr")  # how the risk rule finds its threshold
RISKS = [per_mille / 1000 for per_mille in range(2, 42, 2)]


def blood_cells() -> np.ndarray:
    """Photos of blood cells from BloodMNIST's test images, 28 x 28 pixels."""
    path = DATA_PATH / "bloodmnist.npz"
    if not path.exists():
        with urllib.request.urlopen(BLOOD_URL) as response:
            content = response.read()
        if hashlib.md5(content, usedforsecurity=False).hexdigest() != BLOOD_MD5:
            msg = f"{BLOOD_URL} is not the expected file."
            raise ValueError(msg)
        path.write_bytes(content)
    with np.load(path) as data:
        return data["test_images"][:NUM_UNFAMILIAR]


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Bring 8-bit images to the range the network was pretrained on."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(3, 1, 1)
    return (images.float() / 255 - mean) / std


def pretrained(num_classes: int) -> nn.Module:
    """A ResNet-18 pretrained on ImageNet, with a new last layer."""
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def train(model: Any, x: torch.Tensor, y: torch.Tensor) -> None:  # noqa: ANN401
    """Train one network on images that are flipped and turned at random."""
    steps = len(x) // TRAIN_BATCH
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=EPOCHS * steps)
    model.train()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(TRAIN_BATCH)[:steps]:
            rows = batch.to(x.device)
            images = torch.rot90(x[rows], int(torch.randint(4, ())), (2, 3))
            if torch.rand(()) < 0.5:
                images = images.flip(3)
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(normalize(images)), y[rows]).backward()
            optimizer.step()
            schedule.step()
    model.eval()


def train_ensemble(x: torch.Tensor, y: torch.Tensor, num_classes: int) -> Any:  # noqa: ANN401
    """Train an ensemble whose networks share their pretrained weights at first, but not their last layers."""
    # reset_params would reset the pretrained weights too
    model: Any = ensemble(
        pretrained(num_classes), num_members=NUM_MEMBERS, reset_params=False, predictor_type="logit_classifier"
    )
    for member in model:
        member.to(x.device)
        member.fc.reset_parameters()
        train(member, x, y)
    return model


@torch.no_grad()
def predict(rep: Any, x: torch.Tensor, batch_size: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:  # noqa: ANN401
    """The mean probabilities of every image and its uncertainty of every kind, from the same forward passes.

    The uncertainties are the decomposition of the log loss, since the epistemic part of the zero-one loss is zero
    wherever all networks predict the same class.
    """
    probabilities, uncertainties = [], {kind: [] for kind in KINDS}
    for batch in x.split(batch_size):
        sample = rep.represent(normalize(batch))
        probabilities.append(cast("Any", categorical_from_mean(sample)).probabilities.cpu().numpy())
        decomposition = scoring_rule_decomposition(sample, log_loss_per_instance)
        for kind in KINDS:
            uncertainties[kind].append(getattr(decomposition, kind).cpu().numpy())
    return np.concatenate(probabilities), {kind: np.concatenate(parts) for kind, parts in uncertainties.items()}


def fit(uncertainty: np.ndarray, wrong: np.ndarray | None, **rule: Any) -> tuple[float, float | None] | None:  # noqa: ANN401
    """Fit a rule and return its threshold and error bound, or ``None`` if no threshold can be certified."""
    fitted = cast("Any", selector(**rule))
    try:
        fitted.calibrate(uncertainty) if wrong is None else fitted.calibrate(uncertainty, wrong)
    except ValueError as error:
        if "No threshold could be certified" not in str(error):
            raise
        return None
    return fitted.threshold, getattr(fitted, "bound", None)


def shorten(value: float) -> float:
    """Round to 9 significant digits, which keep every float32 apart, to keep the file small."""
    return float(f"{value:.9g}")


def fit_all(
    calib: np.ndarray, wrong_calib: np.ndarray, test: np.ndarray, unfamiliar: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Fit every rule for every target on one kind of uncertainty, and round the values for the page."""
    fits = {"coverage": [fit(calib, None, coverage=target) for target in COVERAGES]}
    for method in METHODS:
        fits[method] = [fit(calib, wrong_calib, risk=target, delta=DELTA, method=method) for target in RISKS]
    every = np.concatenate([test, *unfamiliar.values()])
    rounded = np.array([shorten(value) for value in every])
    largest = float(rounded.max())
    thresholds: dict[str, list[float | None]] = {}
    for name, rules in fits.items():
        thresholds[name] = []
        for rule in rules:
            if rule is None:
                thresholds[name].append(None)
                continue
            short = min(shorten(rule[0]), largest)  # JSON has no infinity
            if not np.array_equal(rounded <= short, every <= rule[0]):
                msg = f"Rounding changes what is accepted ({name}, threshold {rule[0]})."
                raise ValueError(msg)
            thresholds[name].append(short)
    bounds = {method: [rule and shorten(cast("float", rule[1])) for rule in fits[method]] for method in METHODS}
    short = {name: [shorten(value) for value in values] for name, values in unfamiliar.items()}
    return {
        "uncertainty": [shorten(value) for value in test],
        "unfamiliar": short,
        "thresholds": thresholds,
        "bounds": bounds,
    }


def spread(uncertainty: list[float], size: int) -> np.ndarray:
    """One random image out of each of ``size`` equally large steps from the most to the least certain."""
    rng = np.random.default_rng(0)
    ranked = np.argsort(uncertainty, kind="stable")
    return np.array([rng.choice(step) for step in np.array_split(ranked, size)])


def jpeg(image: np.ndarray) -> str:
    """An image as a JPEG file in base64."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


def rows(probabilities: np.ndarray) -> list[list[float]]:
    """Probabilities, rounded for the page."""
    return [[round(float(p), 3) for p in row] for row in probabilities]


def report(out: dict[str, Any], wrong_test: np.ndarray, wrong_tiles: np.ndarray) -> None:
    """Print what the rules do on the test images and the unfamiliar ones."""
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")  # noqa: T201
    print(f"error without abstaining {wrong_test.mean():.4f}, in the gallery {wrong_tiles.mean():.4f}")  # noqa: T201
    for kind, values in out["kinds"].items():
        uncertainty = np.array(values["uncertainty"])
        for rule, targets in (("coverage", COVERAGES), *((method, RISKS) for method in METHODS)):
            fitted = values["thresholds"][rule]
            certified = sum(threshold is not None for threshold in fitted)
            at = targets.index(0.8 if rule == "coverage" else 0.02)
            threshold = fitted[at]
            mask = uncertainty <= (-math.inf if threshold is None else threshold)
            risk = wrong_test[mask].mean() if mask.any() else math.nan
            answered = ", ".join(
                f"{name} {np.mean(np.array(scores) <= (-math.inf if threshold is None else threshold)):.3f}"
                for name, scores in values["unfamiliar"].items()
            )
            print(  # noqa: T201
                f"{kind:9} {rule:15} {targets[at]}: coverage {mask.mean():.4f} risk {risk:.4f}, "
                f"{certified}/{len(targets)} targets fitted, answered {answered}"
            )


def main() -> None:
    """Train, predict, calibrate, and write the data."""
    parser = argparse.ArgumentParser(description="Compute the data of the selective prediction demo.")
    parser.add_argument(
        "--device", help="where to run the network, e.g. cuda or cpu (default: the GPU if there is one)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=500, help="images per pass when predicting (default: %(default)s)"
    )
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"running on {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")  # noqa: T201

    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True  # the same data from every run on one machine
    data = EuroSAT(DATA_PATH, download=True)
    names = [name for name in data.classes if name != HELD_OUT]
    targets = np.array([data.classes[target] for target in data.targets])
    order = np.random.default_rng(0).permutation(len(data))
    known = order[targets[order] != HELD_OUT][: NUM_TRAIN + NUM_CALIB + NUM_TEST]
    held_out = order[targets[order] == HELD_OUT][:NUM_UNFAMILIAR]
    labels = np.array([names.index(target) for target in targets[known]])

    def load(indices: np.ndarray) -> torch.Tensor:
        images = torch.from_numpy(np.stack([np.asarray(data[int(index)][0]) for index in indices]))
        return images.permute(0, 3, 1, 2).to(device)

    begin = time.perf_counter()
    images = load(known)
    model = train_ensemble(images[:NUM_TRAIN], torch.from_numpy(labels[:NUM_TRAIN]).to(device), len(names))
    print(f"trained {NUM_MEMBERS} networks on {NUM_TRAIN} images: {time.perf_counter() - begin:.0f} s")  # noqa: T201

    begin = time.perf_counter()
    rep = representer(model)
    test, labels = known[NUM_TRAIN + NUM_CALIB :], labels[NUM_TRAIN:]
    probabilities, uncertainties = predict(rep, images[NUM_TRAIN:], args.batch_size)
    cells = blood_cells()
    large = torch.from_numpy(cells).permute(0, 3, 1, 2).float().to(device)
    large = nn.functional.interpolate(large, images.shape[-1], mode="bilinear")
    unknown = {"held_out": load(held_out), "blood": large}
    strange = {name: predict(rep, x, args.batch_size) for name, x in unknown.items()}
    print(f"predicted: {time.perf_counter() - begin:.0f} s")  # noqa: T201

    prediction = probabilities.argmax(axis=1)
    wrong = prediction != labels
    wrong_test = wrong[NUM_CALIB:]
    kinds = {
        kind: fit_all(
            values[:NUM_CALIB],
            wrong[:NUM_CALIB].astype(float),
            values[NUM_CALIB:],
            {name: scores[kind] for name, (_, scores) in strange.items()},
        )
        for kind, values in uncertainties.items()
    }

    def photo(index: int) -> str:
        return base64.b64encode(Path(data.samples[index][0]).read_bytes()).decode()

    tiles = spread(kinds["total"]["uncertainty"], NUM_TILES)
    shown = NUM_CALIB + tiles
    unfamiliar = {}
    for name, (chances, _) in strange.items():
        chosen = spread(kinds["total"]["unfamiliar"][name], NUM_UNFAMILIAR_TILES)
        unfamiliar[name] = {
            "index": chosen.tolist(),
            "prediction": chances[chosen].argmax(axis=1).tolist(),
            "probabilities": rows(chances[chosen]),
            "photos": [jpeg(cells[index]) if name == "blood" else photo(held_out[index]) for index in chosen],
        }
    out = {
        "sizes": {
            "train": NUM_TRAIN,
            "calib": NUM_CALIB,
            "test": NUM_TEST,
            "members": NUM_MEMBERS,
            "unfamiliar": NUM_UNFAMILIAR,
        },
        "delta": DELTA,
        "classes": [CLASSES[name] for name in names],
        "coverages": COVERAGES,
        "risks": RISKS,
        "wrong": "".join("1" if value else "0" for value in wrong_test),
        "kinds": kinds,
        "tiles": {
            "index": tiles.tolist(),
            "label": labels[shown].tolist(),
            "prediction": prediction[shown].tolist(),
            "probabilities": rows(probabilities[shown]),
            "photos": [photo(index) for index in test[tiles]],
        },
        "unfamiliar": unfamiliar,
    }
    notice = "// The photos are from EuroSAT (MIT) and BloodMNIST (CC BY 4.0), see LICENSE-photos.txt.\n"
    script = f"window.PROBLY_DEMO_SELECTIVE = {json.dumps(out, separators=(',', ':'))};\n"
    OUT.write_text(notice + script, encoding="utf-8")

    report(out, wrong_test, wrong_test[tiles])


if __name__ == "__main__":
    main()
