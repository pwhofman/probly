"""Evaluate uncertainty scores against correctness labels (AUROC, AURC, PRR, ECE, bootstrap)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from probly.evaluation.selective_prediction import selective_prediction
from probly.metrics import roc_auc_score

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def _prepare(uncertainty: ArrayLike, correct: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return uncertainty as floats and ``wrong`` as booleans (True = the model was wrong)."""
    u = np.asarray(uncertainty, dtype=float)
    wrong = ~np.asarray(correct, dtype=bool)
    if u.shape != wrong.shape or u.ndim != 1:
        msg = f"uncertainty and correct must be 1-D and equally long, got {u.shape} and {wrong.shape}"
        raise ValueError(msg)
    return u, wrong


def ranking_uncertainty(uncertainty: ArrayLike, failed: ArrayLike) -> np.ndarray:
    """Uncertainty for the ranking metrics, with every failed question ranked most uncertain.

    A failed question stores the placeholder 1.0 (CONTRACT.md rule 3). On a scale
    that goes above 1 (``msp``, semantic entropy, ``eig_val_laplacian`` >= 1) the
    placeholder would rank a failed question as fairly certain. Here it is raised
    just above the largest real score; on scales up to 1 it stays 1.0, so nothing
    changes there. A score that is not finite (NaN, inf) counts as failed too, so it
    cannot pull the maximum to NaN. Use the result for AUROC, AURC, PRR and the
    bootstraps, and the stored values for ECE. The file contract is unchanged.

    Args:
        uncertainty: Stored uncertainty per question.
        failed: Whether the method failed on each question.

    Returns:
        A copy of the uncertainty with the failed and non-finite questions at the top.

    Raises:
        ValueError: If the two inputs are not 1-D and equally long.
    """
    u = np.array(uncertainty, dtype=float)
    failed_mask = np.asarray(failed, dtype=bool)
    if u.shape != failed_mask.shape or u.ndim != 1:
        msg = f"uncertainty and failed must be 1-D and equally long, got {u.shape} and {failed_mask.shape}"
        raise ValueError(msg)
    failed_mask = failed_mask | ~np.isfinite(u)  # NaN or inf counts as failed (CONTRACT.md rule 3)
    if failed_mask.any() and (~failed_mask).any():
        top = float(u[~failed_mask].max())
        u[failed_mask] = float(np.nextafter(top, np.inf)) if top >= 1.0 else 1.0
    elif failed_mask.any():  # every question failed: nothing to rank, keep the placeholder
        u[failed_mask] = 1.0
    return u


def auroc(uncertainty: ArrayLike, correct: ArrayLike) -> float:
    """AUROC of the uncertainty for detecting wrong answers (wrong = positive class).

    Uses ``probly.metrics.roc_auc_score`` (tie-aware); on all stored results it equals
    scikit-learn's ``roc_auc_score`` to within 1e-15 (``tests/test_evaluate.py``).
    """
    u, wrong = _prepare(uncertainty, correct)
    return float(roc_auc_score(wrong.astype(int), u))


def aurc(
    uncertainty: ArrayLike,
    correct: ArrayLike,
    n_bins: int = 10,
    n_tie_seeds: int = 20,
    seed: int = 0,
) -> float:
    """Area under the risk-coverage curve, ties broken randomly (lower is better).

    probly's selective_prediction breaks ties by input position. We shuffle the
    questions before each call and average over ``n_tie_seeds`` shuffles instead.
    """
    u, wrong = _prepare(uncertainty, correct)
    losses = wrong.astype(float)
    n_bins = min(n_bins, len(u))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_tie_seeds):
        perm = rng.permutation(len(u))
        value, _bin_losses = selective_prediction(u[perm], losses[perm], n_bins=n_bins)
        values.append(value)
    return float(np.mean(np.asarray(values, dtype=float)))


def _rejection_area(u: np.ndarray, quality: np.ndarray) -> float:
    """Area under the prediction-rejection curve (higher = better).

    Sort the questions from least to most uncertain. For every k, take the k
    least uncertain questions and compute their mean quality (here: accuracy).
    The area is the average of these k = 1..n accuracies. Same formula as
    lm-polygraph's ``PredictionRejectionArea`` with ``max_rejection=1``.
    """
    order = np.argsort(u, kind="stable")  # least uncertain first
    kept_quality = np.cumsum(quality[order])  # total quality of the k least uncertain
    mean_quality = kept_quality / np.arange(1, len(u) + 1)
    return float(mean_quality.mean())


def kept_accuracy_curve(
    uncertainty: ArrayLike,
    correct: ArrayLike,
    n_tie_seeds: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy of the kept questions when the most uncertain ones are rejected.

    Returns ``(rejected_fraction, accuracy)`` with one point per number of
    rejected questions (0, 1, ..., n-1), used for the plots. ``rejection_curve``
    below gives the same idea as error rates in ``n_bins`` steps. The mean of ``accuracy`` is the area
    that ``prr`` uses. Ties are broken randomly and averaged, as in ``aurc``.
    """
    u, wrong = _prepare(uncertainty, correct)
    quality = (~wrong).astype(float)
    n = len(u)
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n_tie_seeds):
        perm = rng.permutation(n)
        order = np.argsort(u[perm], kind="stable")  # least uncertain first
        kept = np.cumsum(quality[perm][order]) / np.arange(1, n + 1)  # accuracy of the k least uncertain
        curves.append(kept[::-1])  # index i = i questions rejected
    rejected = np.arange(n) / n
    return rejected, np.mean(curves, axis=0)


def prr(
    uncertainty: ArrayLike,
    correct: ArrayLike,
    n_tie_seeds: int = 20,
    seed: int = 0,
) -> float:
    """Prediction rejection ratio (higher is better): 1 = oracle, 0 = random, < 0 = worse than random.

    PRR = (area_method - area_random) / (area_oracle - area_random), as in
    lm-polygraph's ``prr_normalized``. The random area is exactly the accuracy
    (a random order keeps the accuracy at every rejection rate), so we use it
    directly instead of averaging random shuffles. Ties are broken randomly,
    averaged over ``n_tie_seeds`` shuffles, like in ``aurc``.
    """
    u, wrong = _prepare(uncertainty, correct)
    quality = (~wrong).astype(float)
    area_random = float(quality.mean())
    area_oracle = _rejection_area(-quality, quality)  # correct answers first
    if np.isclose(area_oracle, area_random):
        return float("nan")  # all answers right or all wrong: PRR is undefined
    rng = np.random.default_rng(seed)
    areas = []
    for _ in range(n_tie_seeds):
        perm = rng.permutation(len(u))
        areas.append(_rejection_area(u[perm], quality[perm]))
    return (float(np.mean(areas)) - area_random) / (area_oracle - area_random)


def ece(uncertainty: ArrayLike, correct: ArrayLike, n_bins: int = 10) -> float:
    """Expected calibration error (lower is better, 0 = perfectly calibrated).

    Only meaningful for methods whose score is a probability of being correct
    (p(True), verbalized confidence), with uncertainty = 1 - confidence.
    The confidences are put into ``n_bins`` equal-width bins; in every bin we
    compare the mean confidence with the accuracy, and average the gaps,
    weighted by how many questions fall into the bin. Same binning as
    lm-polygraph's ``ECE`` (first bin includes 0, the others are (lo, hi]).

    Not replaced by ``probly.metrics.expected_calibration_error``: that one bins the
    confidence of the winning class of a multi-class prediction, in [lo, hi) bins,
    which is a different quantity for a binary "is the answer correct" probability.
    """
    u, wrong = _prepare(uncertainty, correct)
    confidence = 1.0 - u
    if np.any((confidence < 0) | (confidence > 1)):
        msg = "ECE needs uncertainty = 1 - probability, so values in [0, 1]"
        raise ValueError(msg)
    accuracy = (~wrong).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (confidence >= lo) & (confidence <= hi) if i == 0 else (confidence > lo) & (confidence <= hi)
        if not in_bin.any():
            continue
        gap = abs(accuracy[in_bin].mean() - confidence[in_bin].mean())
        total += in_bin.mean() * gap  # in_bin.mean() = share of questions in this bin
    return float(total)


def evaluate(
    uncertainty: ArrayLike,
    correct: ArrayLike,
    n_bins: int = 10,
    n_tie_seeds: int = 20,
    seed: int = 0,
) -> dict:
    """Return AUROC, tie-broken AURC and PRR for one method."""
    return {
        "auroc": auroc(uncertainty, correct),
        "aurc": aurc(uncertainty, correct, n_bins, n_tie_seeds, seed),
        "prr": prr(uncertainty, correct, n_tie_seeds, seed),
    }


def bootstrap_auroc(
    uncertainty: ArrayLike,
    correct: ArrayLike,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap confidence interval of the AUROC by resampling the questions."""
    u, wrong = _prepare(uncertainty, correct)
    rng = np.random.default_rng(seed)
    n = len(u)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = wrong[idx]
        if sample.all() or not sample.any():
            continue  # only one class in this resample, AUROC is undefined
        values.append(float(roc_auc_score(sample.astype(int), u[idx])))
    if not values:
        msg = "all bootstrap samples contained only one class"
        raise ValueError(msg)
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# metric -> (function, True if higher is better); used by paired_bootstrap
_METRICS = {
    "auroc": (auroc, True),
    "prr": (lambda u, c: prr(u, c, n_tie_seeds=3), True),  # fewer tie shuffles inside the bootstrap
    "aurc": (lambda u, c: aurc(u, c, n_tie_seeds=3), False),
}


@dataclass(frozen=True)
class PairedDifference:
    """Result of a paired bootstrap between two methods on the same questions.

    ``diff`` is signed so that a positive value always means "A is better"
    (for AURC, where lower is better, it is ``aurc(B) - aurc(A)``).

    Attributes:
        metric: ``auroc``, ``prr`` or ``aurc``.
        value_a: Metric of method A on all questions.
        value_b: Metric of method B on all questions.
        diff: Improvement of A over B on all questions.
        ci_low: Lower end of the bootstrap interval of ``diff``.
        ci_high: Upper end of the bootstrap interval of ``diff``.
        n_boot: Resamples actually used (resamples with only one class are skipped).
    """

    metric: str
    value_a: float
    value_b: float
    diff: float
    ci_low: float
    ci_high: float
    n_boot: int

    @property
    def verdict(self) -> str:
        """``"A"`` or ``"B"`` if the interval excludes 0 (that method is better), else ``"tie"``."""
        if self.ci_low > 0:
            return "A"
        if self.ci_high < 0:
            return "B"
        return "tie"


def paired_bootstrap(
    uncertainty_a: ArrayLike,
    uncertainty_b: ArrayLike,
    correct: ArrayLike,
    metric: str = "auroc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedDifference:
    """Is method A better than method B on these questions?

    Both methods are scored on the *same* resampled questions in every bootstrap
    round, and the interval is taken over the per-round difference. Questions
    that are hard for both methods move both scores together, so the difference
    varies much less than each score alone: two separate intervals can overlap
    although one method is better in almost every resample.

    Resampling is the same as in ``bootstrap_auroc`` (same seed gives the same
    resamples), and resamples with only right or only wrong answers are skipped.

    Args:
        uncertainty_a: Uncertainty of method A per question.
        uncertainty_b: Uncertainty of method B per question (same order).
        correct: Correctness per question.
        metric: ``"auroc"`` (default), ``"prr"`` or ``"aurc"``.
        n_boot: Number of resamples.
        alpha: 1 - confidence level (0.05 gives a 95 % interval).
        seed: Random seed.

    Returns:
        The difference with its interval; ``.verdict`` says which method is better.

    Raises:
        ValueError: For an unknown metric, unequal lengths, or if every resample had one class.
    """
    if metric not in _METRICS:
        msg = f"metric must be one of {sorted(_METRICS)}, got {metric!r}"
        raise ValueError(msg)
    fn, higher_is_better = _METRICS[metric]
    a, wrong = _prepare(uncertainty_a, correct)
    b, _ = _prepare(uncertainty_b, correct)
    right = ~wrong
    sign = 1.0 if higher_is_better else -1.0

    def improvement(idx: np.ndarray | slice) -> tuple[float, float, float]:
        value_a, value_b = fn(a[idx], right[idx]), fn(b[idx], right[idx])
        return value_a, value_b, sign * (value_a - value_b)

    value_a, value_b, diff = improvement(slice(None))
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if wrong[idx].all() or not wrong[idx].any():
            continue
        diffs.append(improvement(idx)[2])
    if not diffs:
        msg = "all bootstrap samples contained only one class"
        raise ValueError(msg)
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return PairedDifference(metric, value_a, value_b, diff, float(low), float(high), len(diffs))


def rejection_curve(
    uncertainty: ArrayLike,
    correct: ArrayLike,
    n_bins: int = 10,
    n_tie_seeds: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Error rate of the kept questions after rejecting the most uncertain ones.

    Returns ``(rejected, error)``: ``rejected[i]`` is the fraction of questions
    rejected (0 to 1) and ``error[i]`` the error rate among the remaining ones.
    Ties are broken randomly, the result is averaged over ``n_tie_seeds`` runs.
    """
    u, wrong = _prepare(uncertainty, correct)
    losses = wrong.astype(float)
    n_bins = min(n_bins, len(u))
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n_tie_seeds):
        perm = rng.permutation(len(u))
        _value, bin_losses = selective_prediction(u[perm], losses[perm], n_bins=n_bins)
        curves.append(np.asarray(bin_losses, dtype=float))
    return np.linspace(0, 1, n_bins), np.mean(curves, axis=0)
