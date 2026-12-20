"""Selectors: rules that accept or reject predictions based on their uncertainty criterion."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast, overload, override
import warnings

from flextype import flexdispatch
import numpy as np
from scipy.stats import binom

from probly.lazy_types import JAX_VALUE, TORCH_VALUE

if TYPE_CHECKING:
    from probly.lazy_types import NativeArray


type RiskMethod = Literal["learn_then_test", "sgr"]
"""How the risk rule searches for its threshold."""

RISK_METHODS: tuple[RiskMethod, ...] = ("learn_then_test", "sgr")


@flexdispatch
def _to_numpy_scores(values: object) -> np.ndarray:
    """Copy per-instance values of any backend, a list or a pandas series into a float64 NumPy array."""
    return np.asarray(values, dtype=np.float64)


@flexdispatch
def _as_array(values: object) -> Any:  # noqa: ANN401
    """Turn values that are not an array of a backend, such as a list or a pandas series, into a NumPy array."""
    return np.asarray(values)


@_as_array.register((np.ndarray, *TORCH_VALUE, *JAX_VALUE))
def _(values: object) -> object:
    return values


def _check_per_instance(values: object, name: str) -> Any:  # noqa: ANN401
    """Check that the values hold one value per instance and return them as an array."""
    array = _as_array(values)
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional with one value per instance, got shape {tuple(array.shape)}."
        raise ValueError(msg)
    return array


def _calibration_scores(values: object, name: str) -> np.ndarray:
    """Copy calibration values to float64 NumPy and check that they are usable."""
    scores = _to_numpy_scores(_check_per_instance(values, name))
    if scores.shape[0] == 0:
        msg = f"{name} must contain at least one calibration instance."
        raise ValueError(msg)
    if np.isnan(scores).any():
        msg = f"{name} must not contain NaN."
        raise ValueError(msg)
    return scores


class Selector(ABC):
    """Base class for rules that accept or reject predictions based only on their uncertainty criterion.

    A selector does not see the model. It maps one uncertainty value per instance to an accept mask, so it also
    works on scores computed by hand. Higher values mean more uncertain. A prediction is accepted if its
    uncertainty is at most :attr:`threshold`, so ties with the threshold are accepted and NaN is rejected.

    Subclasses that are fitted on data override :meth:`calibrate` and set :attr:`takes_losses` if they need the
    losses of the calibration predictions.

    Attributes:
        takes_losses: Whether :meth:`calibrate` needs the losses of the calibration predictions.
        threshold: The fixed or fitted threshold on the uncertainty, or ``None`` before calibration.
    """

    takes_losses: ClassVar[bool] = False
    threshold: float | None = None

    @property
    def is_calibrated(self) -> bool:
        """Whether the selector has a threshold and can select."""
        return self.threshold is not None

    @abstractmethod
    def calibrate(self, uncertainty: object, losses: object = None) -> Self:
        """Fit the threshold on calibration data.

        Args:
            uncertainty: The uncertainty of each calibration instance, of shape ``(n,)``, without NaN: an array
                of any backend, a list or a pandas series.
            losses: The loss of each calibration prediction, of shape ``(n,)``. Only used by selectors with
                :attr:`takes_losses`.

        Returns:
            The selector itself.
        """

    @overload
    def select[A: NativeArray](self, uncertainty: A) -> A: ...

    @overload
    def select(self, uncertainty: object) -> np.ndarray: ...

    def select(self, uncertainty: object) -> Any:
        """Decide which predictions are accepted.

        Args:
            uncertainty: The uncertainty of each instance, of shape ``(n,)``: an array of any backend, a list
                or a pandas series.

        Returns:
            A boolean mask of the shape of ``uncertainty``, ``True`` where the prediction is accepted. It is an
            array of the backend of ``uncertainty``, and a NumPy array for a list or a pandas series.

        Raises:
            ValueError: If ``uncertainty`` is not one-dimensional or the selector is not calibrated.
        """
        if self.threshold is None:
            msg = f"{self!r} is not calibrated. Call calibrate() first."
            raise ValueError(msg)
        return _check_per_instance(uncertainty, "uncertainty") <= self.threshold


class ThresholdSelector(Selector):
    """Selector with a fixed threshold on the uncertainty, built by ``selector(threshold=...)``.

    The threshold is on the scale of the criterion and gives no statistical guarantee. On a classifier's own
    error probability, the total uncertainty under the zero-one loss, it is the cost of abstaining relative to
    an error :cite:`chowOptimumRecognition1970`.

    Args:
        threshold: The largest uncertainty at which a prediction is accepted.
    """

    def __init__(self, threshold: float) -> None:
        """Initialize the selector with its fixed threshold."""
        threshold = float(threshold)
        if math.isnan(threshold):
            msg = "threshold must not be NaN."
            raise ValueError(msg)
        self.threshold = threshold

    @override
    def __repr__(self) -> str:
        return f"selector(threshold={self.threshold})"

    @override
    def calibrate(self, uncertainty: object, losses: object = None) -> Self:
        """Do nothing: a fixed threshold is not fitted on data."""
        return self


class CoverageSelector(Selector):
    """Selector that accepts a target fraction of predictions, built by ``selector(coverage=...)``.

    The threshold is the split-conformal quantile of the calibration uncertainties: the
    ``ceil((n + 1) * coverage)``-th smallest of ``n`` values, which need no labels. If calibration and test
    instances are exchangeable, a new instance is accepted with probability at least ``coverage``, and at most
    ``coverage + 1 / (n + 1)`` if the uncertainties have no ties. With many ties, for example on an
    integer-valued criterion, the realized coverage can be well above the target. The risk is not controlled.

    Args:
        coverage: Target fraction of accepted predictions, in ``(0, 1]``.
    """

    coverage: float

    def __init__(self, coverage: float) -> None:
        """Initialize the selector with its target coverage."""
        coverage = float(coverage)
        if not 0.0 < coverage <= 1.0:
            msg = f"coverage must be in (0, 1], got {coverage}."
            raise ValueError(msg)
        self.coverage = coverage
        self.threshold = None

    @override
    def __repr__(self) -> str:
        return f"selector(coverage={self.coverage})"

    @override
    def calibrate(self, uncertainty: object, losses: object = None) -> Self:
        """Fit the threshold on the uncertainty of calibration instances; ``losses`` is ignored.

        With too few calibration instances for the target, fewer than ``coverage / (1 - coverage)``, calibration
        warns, the threshold is infinite and every prediction is accepted.
        """
        scores = _calibration_scores(uncertainty, "uncertainty")
        n = scores.shape[0]
        # The rank is not taken from probly.utils.quantile.calculate_quantile: that clamps the rank to n where the
        # threshold has to be infinite, and it rounds the rank in floats, which raises it by one for some n and
        # coverage, for example n=9 and coverage=0.3. The tolerance here keeps float error from raising the rank.
        rank = math.ceil((n + 1) * self.coverage - 1e-9)
        if rank > n:
            needed = (
                f"at least {math.ceil(self.coverage / (1.0 - self.coverage) - 1e-9)} are needed"
                if self.coverage < 1.0
                else "no finite number is enough"
            )
            warnings.warn(
                f"There are too few calibration instances for coverage={self.coverage}: got {n}, and {needed}. "
                "Every prediction will be accepted. Use more calibration data or a smaller coverage.",
                UserWarning,
                stacklevel=2,
            )
            self.threshold = math.inf
        else:
            self.threshold = float(np.partition(scores, rank - 1)[rank - 1])
        return self


class RiskSelector(Selector):
    """Selector with a guaranteed selective risk, built by ``selector(risk=..., delta=...)``.

    The threshold is fitted on labeled calibration data so that, with probability at least ``1 - delta`` over
    the draw of the calibration data, the error rate among accepted predictions is at most ``risk``. This holds
    for independent and identically distributed data and a zero-one loss. The coverage is not controlled.

    Two methods fit the threshold. Both test candidate thresholds with an exact binomial test and split
    ``delta`` over the tests that are not ordered in advance.

    **Learn then Test** (``method="learn_then_test"``, the default) uses fixed-sequence testing from several
    starting points :cite:`angelopoulosLearnThenTest2021`. The candidate thresholds are the distinct calibration
    uncertainties. A candidate passes if the exact
    binomial tail probability of its error count, conditional on its number of accepted instances, is small
    enough under a true risk of ``risk``. A test sequence walks the candidates upward from its starting point
    and stops at the first one that fails. A single sequence that starts at the most certain predictions is
    fragile: one early error there, for example a mislabeled instance, ends it and every prediction is
    rejected. Therefore one sequence starts at each of the accepted counts ``n0, 2 n0, 4 n0, ...``, where ``n0``
    is the smallest count that can pass without an error. ``delta`` is split evenly over the sequences, and the
    threshold is the largest candidate that passed in any of them.

    **SGR** (``method="sgr"``) is selective classification with guaranteed risk
    :cite:`geifmanSelectiveClassification2017`. It runs a binary search over the calibration uncertainties with
    ``ceil(log2(n))`` tests, each at level ``delta / ceil(log2(n))``. The search assumes that the error rate
    grows with the uncertainty; where it does not, it can settle on a smaller threshold than necessary. It tests
    at a stricter level than Learn then Test, so it usually accepts somewhat fewer predictions.

    The proofs assume candidate thresholds fixed before the data is seen. Both methods take them from the
    calibration uncertainties, which gives the tightest threshold; that the guarantee still holds for this
    choice is checked by simulation in the test suite, not by the published proofs.

    If no candidate passes, calibration warns, the threshold is ``-inf`` and every prediction is rejected.

    Args:
        risk: Target error rate among accepted predictions, in ``(0, 1)``.
        delta: Probability with which the guarantee may fail, in ``(0, 1)``.
        method: ``"learn_then_test"`` or ``"sgr"``.

    Attributes:
        min_accepted: A lower bound on the number of accepted calibration instances needed to certify the
            target: no smaller set can pass, even without an error.
    """

    takes_losses: ClassVar[bool] = True
    risk: float
    delta: float
    method: RiskMethod

    def __init__(self, risk: float, delta: float, method: RiskMethod = "learn_then_test") -> None:
        """Initialize the selector with its target risk, failure probability and method."""
        risk = float(risk)
        delta = float(delta)
        if not 0.0 < risk < 1.0:
            msg = f"risk must be in (0, 1), got {risk}."
            raise ValueError(msg)
        if not 0.0 < delta < 1.0:
            msg = f"delta must be in (0, 1), got {delta}."
            raise ValueError(msg)
        if method not in RISK_METHODS:
            msg = f"method must be 'learn_then_test' or 'sgr', got {method!r}."
            raise ValueError(msg)
        self.risk = risk
        self.delta = delta
        self.method = method
        self.threshold = None

    @override
    def __repr__(self) -> str:
        method = "" if self.method == "learn_then_test" else f", method={self.method!r}"
        return f"selector(risk={self.risk}, delta={self.delta}{method})"

    @property
    def min_accepted(self) -> int:
        """Lower bound on the number of accepted calibration instances that can certify the target risk."""
        return self._min_accepted(self.delta)

    def _min_accepted(self, level: float) -> int:
        """The smallest number of error-free instances whose binomial test passes at this level."""
        return math.ceil(math.log(level) / math.log1p(-self.risk) - 1e-9)

    def _fit_learn_then_test(self, accepted: np.ndarray, error_counts: np.ndarray, num_instances: int) -> int:
        """Return how many of the ascending candidates are certified by multi-start fixed-sequence testing."""
        # One test sequence starts at each accepted count n0, 2 n0, 4 n0, ...; delta is split over them.
        max_sequences = max(1, int(math.log2(max(num_instances / self.min_accepted, 1.0))) + 1)
        # Splitting delta moves the starting counts up; only budget for the sequences that still fit.
        while (
            max_sequences > 1
            and self._min_accepted(self.delta / max_sequences) * 2 ** (max_sequences - 1) > num_instances
        ):
            max_sequences -= 1
        level = self.delta / max_sequences
        passes = binom.cdf(error_counts, accepted, self.risk) <= level
        start_count = self._min_accepted(level)
        num_passed = 0
        for _ in range(max_sequences):
            if start_count > num_instances:
                break
            # Fixed-sequence testing: walk the candidates upward and stop at the first one that fails.
            position = int(np.searchsorted(accepted, start_count, side="left"))
            while position < len(passes) and passes[position]:
                position += 1
                num_passed = max(num_passed, position)
            start_count *= 2
        return num_passed

    def _fit_sgr(self, accepted: np.ndarray, error_counts: np.ndarray, num_instances: int) -> int:
        """Return how many of the ascending candidates are certified by the binary search of SGR."""
        steps = (num_instances - 1).bit_length()  # ceil(log2(n)), exact for every n
        level = self.delta / max(steps, 1)
        passes = binom.cdf(error_counts, accepted, self.risk) <= level
        low, high = 0, len(passes) - 1
        num_passed = 0
        # Binary search over the candidates: move up after a pass and down after a failure.
        for _ in range(max(steps, 1)):
            if low > high:
                break
            middle = (low + high) // 2
            if passes[middle]:
                num_passed = middle + 1
                low = middle + 1
            else:
                high = middle - 1
        return num_passed

    @override
    def calibrate(self, uncertainty: object, losses: object = None) -> Self:
        """Fit the threshold on the uncertainty and the zero-one losses of calibration predictions.

        Raises:
            TypeError: If ``losses`` is missing.
            ValueError: If the inputs are invalid or the losses are not all 0 or 1.
        """
        if losses is None:
            msg = f"{self!r} needs the losses of the calibration predictions."
            raise TypeError(msg)
        scores = _calibration_scores(uncertainty, "uncertainty")
        errors = _calibration_scores(losses, "losses")
        if errors.shape != scores.shape:
            msg = f"uncertainty and losses must have the same length, got {scores.shape[0]} and {errors.shape[0]}."
            raise ValueError(msg)
        if not np.isin(errors, (0.0, 1.0)).all():
            msg = (
                "The risk rule needs zero-one losses (0 or 1), since its guarantee is a binomial bound on the "
                "error rate. Use loss=zero_one_loss_per_instance, or the coverage rule for other losses."
            )
            raise ValueError(msg)

        order = np.argsort(scores, kind="stable")
        candidates, last_index = np.unique(scores[order][::-1], return_index=True)
        # Number of calibration instances at or below each candidate, and the errors among them.
        accepted = scores.shape[0] - last_index
        error_counts = np.cumsum(errors[order])[accepted - 1]
        fit = self._fit_sgr if self.method == "sgr" else self._fit_learn_then_test
        num_passed = fit(accepted, error_counts, scores.shape[0])
        if num_passed == 0:
            warnings.warn(
                f"No threshold could be certified for risk={self.risk} and delta={self.delta} with "
                f"{scores.shape[0]} calibration instances, so every prediction will be rejected. Use more "
                "calibration data, a larger risk, or a larger delta.",
                UserWarning,
                stacklevel=2,
            )
            self.threshold = -math.inf
        else:
            self.threshold = float(candidates[num_passed - 1])
        return self


def selector(
    *,
    threshold: float | None = None,
    coverage: float | None = None,
    risk: float | None = None,
    delta: float | None = None,
    method: RiskMethod | None = None,
) -> Selector:
    """Build the rule by which a selective predictor accepts or rejects predictions.

    Pass exactly one rule:

    - ``threshold``: accept where the uncertainty is at most a fixed value, see :class:`ThresholdSelector`.
    - ``coverage``: accept a target fraction of predictions, see :class:`CoverageSelector`.
    - ``risk`` with ``delta``: keep the error rate among accepted predictions below ``risk`` with probability
      ``1 - delta``, see :class:`RiskSelector`.

    A selector also works on its own, for example
    ``selector(coverage=0.9).calibrate(scores).select(new_scores)``. The fitted rules work on a float64 NumPy
    copy of the calibration values, so the threshold is the same on every backend.

    Args:
        threshold: Largest uncertainty at which a prediction is accepted.
        coverage: Target fraction of accepted predictions, in ``(0, 1]``.
        risk: Target error rate among accepted predictions, in ``(0, 1)``. Needs ``delta``.
        delta: Probability with which the risk guarantee may fail, in ``(0, 1)``. Needs ``risk``.
        method: How the risk rule searches for its threshold: ``"learn_then_test"`` (default) or ``"sgr"``.
            Only with ``risk``.

    Returns:
        The selector.

    Raises:
        TypeError: If not exactly one rule is given, or ``risk`` and ``delta`` are not given together.
        ValueError: If a value is outside its range.
    """
    if (risk is None) != (delta is None):
        msg = "risk and delta must be given together, for example risk=0.05, delta=0.1."
        raise TypeError(msg)
    given = [
        name for name, value in (("threshold", threshold), ("coverage", coverage), ("risk", risk)) if value is not None
    ]
    if len(given) != 1:
        msg = (
            "Pass exactly one rule: threshold=..., coverage=..., or risk=... with delta=...; "
            f"got {', '.join(given) if given else 'none'}."
        )
        raise TypeError(msg)
    if method is not None and risk is None:
        msg = "method chooses how the risk rule is fitted, so it needs risk=... and delta=...."
        raise TypeError(msg)
    if threshold is not None:
        return ThresholdSelector(threshold)
    if coverage is not None:
        return CoverageSelector(coverage)
    return RiskSelector(cast("float", risk), cast("float", delta), method or "learn_then_test")
