"""Classes representing prediction samples."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable, Sequence
from contextvars import ContextVar
from itertools import chain
from typing import Any, ClassVar, Literal, Protocol, Self, cast

from flextype import Flexdispatch, flexdispatch

from probly.representation.representation import Representation
from probly.utils.iterable import first_element

type SampleAxis = int | Literal["auto"]


def track_sample_axis_after_broadcast(axes: Iterable[tuple[int, int]], result_ndim: int) -> int | None:
    """Track aligned sample axes through elementwise broadcasting.

    Args:
        axes: Pairs of sample axis and dimensionality for the sample operands.
        result_ndim: The dimensionality of the broadcast result.

    Returns:
        The broadcast sample axis, or None if the operands disagree.
    """
    result_axes = {result_ndim - ndim + axis for axis, ndim in axes}
    return result_axes.pop() if len(result_axes) == 1 else None


class SampleFactory[T, S: Sample](Protocol):
    """Protocol for the creation of samples."""

    def __call__(self, samples: Iterable[T], /, *, sample_axis: SampleAxis = "auto") -> S:
        """Create a sample from the given predictions.

        Args:
            samples: The predictions to create the sample from.
            sample_axis: The dimension along which samples are organized.

        Returns:
            The created sample.
        """


class Sample[T, Members: Iterable | Representation = Iterable[T]](Representation):
    """A sample whose individual members have type ``T``.

    ``Members`` is the type returned by ``.samples`` and defaults to ``Iterable[T]``.
    For example, an array-backed sample can return a single array with the sample axis first.
    """

    @classmethod
    @abstractmethod
    def from_iterable(
        cls, samples: Iterable[T], weights: Iterable[float] | None = None, *, sample_axis: SampleAxis = "auto"
    ) -> Self:
        """Create an Sample from an iterable of samples.

        Args:
            samples: The predictions to create the sample from.
            weights: The (optional) weights for each sample.
            sample_axis: The dimension along which samples are organized.

        Returns:
            The created NumpySample.
        """
        ...

    @classmethod
    def from_sample(cls, sample: Sample[T], *, sample_axis: SampleAxis = "auto") -> Self:
        """Create a new Sample from an existing Sample.

        Args:
            sample: The sample to create the new sample from.
            sample_axis: The dimension along which samples are organized.

        Returns:
            The created Sample.
        """
        return cls.from_iterable(list(sample.samples), sample_axis=sample_axis)

    @property
    @abstractmethod
    def samples(self) -> Members:
        """Return all members in sample order."""

    @property
    @abstractmethod
    def weights(self) -> Iterable[float] | None:
        """Return an iterator over the sample weights."""

    @property
    def is_weighted(self) -> bool:
        """Return whether the samples are weighted."""
        return self.weights is not None

    @property
    def sample_size(self) -> int:
        """Return the number of samples."""
        return sum(1 for _ in self._members())

    def _members(self) -> Iterable[T]:
        # A representation can support iteration through its backend even when its abstract type omits it.
        return cast("Iterable[T]", self.samples)

    def concat(self, other: Sample[T]) -> Self:
        """Append another sample to this sample."""
        return type(self).from_iterable(samples=chain(self._members(), other.samples))

    def sample_mean(self) -> T:
        """Compute the (weighted) mean of the sample."""
        msg = "mean method not implemented."
        raise NotImplementedError(msg)

    def sample_std(self, ddof: int = 0) -> T:
        """Compute the standard deviation of the sample."""
        msg = "std method not implemented."
        raise NotImplementedError(msg)

    def sample_var(self, ddof: int = 0) -> T:
        """Compute the variance of the sample."""
        msg = "var method not implemented."
        raise NotImplementedError(msg)


class RepresentationSample[T: Representation](Sample[T, T]):
    """Sample type for samples over representation objects."""

    _running_instancehook: ClassVar[ContextVar[object]] = ContextVar(
        "RepresentationSample._running_instancehook", default=NotImplemented
    )
    sample_space: ClassVar[type[Representation]] = Representation

    @classmethod
    def __instancehook__(cls, instance: object) -> bool:
        if cls._running_instancehook.get() is instance:
            return NotImplemented
        try:
            tok = cls._running_instancehook.set(instance)
            if isinstance(instance, Sample) and isinstance(instance.samples, cls.sample_space):
                return True
        finally:
            cls._running_instancehook.reset(tok)
        return NotImplemented


class ListSample[T](list[T], Sample[T, Sequence[T]]):
    """A sample of predictions stored in a list."""

    weights: list[float] | None = None

    def __init__(self, samples: Iterable[T], weights: Iterable[float] | None = None) -> None:
        super().__init__(samples)
        if weights is not None:
            self.weights = list(weights)
            if len(self.weights) != len(self):
                msg = "Length of weights must match length of samples."
                raise ValueError(msg)

    @classmethod
    def from_iterable(
        cls,
        samples: Iterable[T],
        weights: Iterable[float] | None = None,
        *,
        sample_axis: SampleAxis = "auto",
    ) -> Self:
        """Create a ListSample from a sequence of samples.

        Args:
            samples: The predictions to create the sample from.
            weights: The (optional) weights for each sample.
            sample_axis: The axis along which samples are organized.
            kwargs: Parameters for sample creation.

        Returns:
            The created ListSample.
        """
        if sample_axis != "auto":
            msg = "List-based samples do not support a user-defined sample_dim."
            raise ValueError(msg)

        return cls(samples, weights=weights)

    @property
    def samples(self) -> Sequence[T]:
        """Return an iterator over the samples."""
        return self

    @property
    def sample_size(self) -> int:
        """Return the number of samples."""
        return len(self)

    def concat(self, other: Sample[T]) -> Self:
        """Creates a new sample by concatenating another sample to this sample."""
        other_samples = list(other.samples)

        weights = self.weights
        other_weights = other.weights

        if weights is not None or other_weights is not None:
            if weights is None:
                weights = [1.0] * len(self)
            other_weights = [1.0] * len(other_samples) if other_weights is None else list(other_weights)
            weights = weights + other_weights

        return type(self)(self + other_samples, weights=weights)


create_sample: Flexdispatch[Any, Sample] = flexdispatch(
    ListSample.from_iterable,
    dispatch_on=first_element,
)
# The dispatcher takes the name of its default implementation; under its own name it is pickled by reference,
# which representers that hold it as their sample factory rely on.
setattr(create_sample, "__name__", "create_sample")  # noqa: B010
setattr(create_sample, "__qualname__", "create_sample")  # noqa: B010


@create_sample.register(Sample)
def _(sample: Sample) -> Sample:
    return sample
