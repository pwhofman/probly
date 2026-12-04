"""The backend protocol and the values it passes around (no torch import here)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from common.capabilities import Signal
    from common.models import ModelSpec


class UnsupportedSignalError(NotImplementedError):
    """A backend was asked for a signal it does not provide (see ``capabilities()``)."""

    def __init__(self, backend: str, signal: Signal) -> None:
        """Name the backend and the missing signal."""
        super().__init__(f"{backend} does not provide {signal.value}; check capabilities() before calling")
        self.signal = signal


@dataclass(frozen=True)
class GenerationParams:
    """Every generation setting, stated explicitly (G2).

    The defaults are the project defaults. They do not read the model's own
    ``generation_config``, so two families sample the same way unless a model entry or a run
    config says otherwise. ``top_k=0`` and ``top_p=1.0`` switch those filters off.
    """

    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    max_new_tokens: int = 32
    num_samples: int = 10

    def with_overrides(self, **overrides: Any) -> GenerationParams:  # noqa: ANN401
        """A copy with the given values; ``None`` keeps the current value, unknown keys raise."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            msg = f"unknown generation parameters: {sorted(unknown)}; known: {sorted(known)}"
            raise ValueError(msg)
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def as_dict(self) -> dict[str, Any]:
        """The values as a plain dict (written to the cache meta)."""
        return asdict(self)


def generation_params(spec: ModelSpec, **run_overrides: Any) -> GenerationParams:  # noqa: ANN401
    """Resolve the parameters of a run: run config > models.yaml > project default."""
    return GenerationParams().with_overrides(**spec.generation).with_overrides(**run_overrides)


@dataclass(frozen=True)
class Generation:
    """One generated answer with per-token statistics.

    The token lists cover the scored tokens, i.e. those before the first stop token.
    ``*_raw`` come from the model's own next-token distribution (before temperature, top-k,
    top-p and repetition penalty); the others from the distribution the token was sampled from,
    as in cache v2 (G1). With all filters off and temperature 1 both are the same.
    """

    text: str
    token_logprobs: list[float]
    token_entropies: list[float]
    token_logprobs_raw: list[float]
    token_entropies_raw: list[float]

    @property
    def ll_sum(self) -> float:
        """Sum of the processed token log-probs."""
        return float(sum(self.token_logprobs))

    @property
    def ll_mean(self) -> float:
        """Mean processed token log-prob (0.0 for an empty answer, as in cache v2)."""
        return self.ll_sum / len(self.token_logprobs) if self.token_logprobs else 0.0

    @property
    def ll_sum_raw(self) -> float:
        """Sum of the raw token log-probs."""
        return float(sum(self.token_logprobs_raw))

    @property
    def ll_mean_raw(self) -> float:
        """Mean raw token log-prob (0.0 for an empty answer)."""
        return self.ll_sum_raw / len(self.token_logprobs_raw) if self.token_logprobs_raw else 0.0

    def as_dict(self) -> dict[str, Any]:
        """The fields of ``common.generation.generate_answers`` plus the raw ones."""
        return {
            "text": self.text,
            "token_logprobs": self.token_logprobs,
            "token_entropies": self.token_entropies,
            "ll_sum": self.ll_sum,
            "ll_mean": self.ll_mean,
            "token_logprobs_raw": self.token_logprobs_raw,
            "token_entropies_raw": self.token_entropies_raw,
            "ll_sum_raw": self.ll_sum_raw,
            "ll_mean_raw": self.ll_mean_raw,
        }


class ModelBackend(Protocol):
    """What the experiments need from a model, whatever runs it.

    ``capabilities()`` decides which methods can run on a model. A call that needs a signal the
    backend does not provide (``score_next_token`` needs ``FULL_DISTRIBUTION``, ``hidden_states``
    needs ``HIDDEN_STATES``) raises ``UnsupportedSignalError``. ``ignored_params`` names the
    ``GenerationParams`` fields the backend cannot apply (an API without ``top_k``, say); the cache
    meta records them next to ``generation_params``.
    """

    spec: ModelSpec
    ignored_params: frozenset[str]

    def capabilities(self) -> frozenset[Signal]:
        """Signals this backend provides (``common.capabilities.Signal``)."""
        ...

    def generate(self, prompt: str, params: GenerationParams, *, n: int, do_sample: bool) -> list[Generation]:
        """``n`` answers to one user message."""
        ...

    def chat(self, messages: list[dict[str, str]], params: GenerationParams) -> str:
        """The greedy reply to a conversation (follow-up turns, self-evaluation)."""
        ...

    def score_next_token(self, messages: list[dict[str, str]], candidates: list[str]) -> dict[str, float]:
        """Raw log-prob of each candidate as the first token of the assistant's reply."""
        ...

    def hidden_states(self, text: str) -> Any:  # noqa: ANN401
        """Declared for later methods; no backend provides it yet."""
        ...
