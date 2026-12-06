"""Generate an answer like the benchmark and compute the raw uncertainty.

Generation reuses ``common.generation`` (chat template, stop at the first
newline, only tokens before the stop are scored), with the same prompt and
settings as ``scripts/generate.py``, so the API's numbers match the cache the
profile was fitted on.

``SCORERS`` maps ``profile.method.name`` to a function that turns one
generation into a raw uncertainty (higher = more uncertain).
``selector.profile.confidence`` then calibrates it.

Supported: the token baselines, which need nothing beyond the greedy generation,
and zero-shot p(True), which needs one more forward pass of the same model
(``methods/p_true_zeroshot.py``, probly's ``HFSelfEvaluator``). Methods that
need sampled answers (semantic entropy, ...) are not served yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from common.generation import generate_answers, stop_at_newline_config
from methods import p_true_zeroshot as plugin_p_true_zeroshot
import torch

from probly.representer.sampler.huggingface import load_model

from .profiles import registry_entry

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

# Keep in sync with scripts/generate.py (TriviaQA-style prompt).
INSTRUCTION = "Answer the following question with as few words as possible."
MAX_NEW_TOKENS = 32


@dataclass
class Generation:
    """A greedy generation with per-token statistics.

    Attributes:
        answer: Decoded answer text.
        token_logprobs: Log-probability of each scored token.
        token_entropies: Entropy (nats) of the next-token distribution at each scored step.
        question: The question that was answered (needed by p(True)).
        model_id: Hugging Face id of the model that answered (needed by p(True)).
    """

    answer: str
    token_logprobs: list[float]
    token_entropies: list[float]
    question: str = ""
    model_id: str = ""


def likelihood_sum(gen: Generation) -> float:
    """Uncertainty = minus the summed log likelihood (``likelihood_sum`` in the benchmark).

    Args:
        gen: The generation.

    Returns:
        ``-sum(token_logprobs)``.
    """
    return -sum(gen.token_logprobs)


def likelihood_mean(gen: Generation) -> float | None:
    """Uncertainty = minus the mean log likelihood (``methods/likelihood_mean.py``).

    Args:
        gen: The generation.

    Returns:
        ``-mean(token_logprobs)``; None for an empty generation (as msp), so the API reports confidence 0.
    """
    n = len(gen.token_logprobs)
    return -sum(gen.token_logprobs) / n if n else None


def msp(gen: Generation) -> float | None:
    """Maximum sequence probability baseline (``methods/msp.py``).

    Args:
        gen: The generation.

    Returns:
        ``-log P(greedy answer)``, which is ``-sum(token_logprobs)``; None for an empty generation.
    """
    return -sum(gen.token_logprobs) if gen.token_logprobs else None


def mean_token_entropy(gen: Generation) -> float | None:
    """Mean token entropy baseline (``methods/mean_token_entropy.py``).

    Args:
        gen: The generation.

    Returns:
        Mean entropy of the next-token distributions; None for an empty generation.
    """
    ents = gen.token_entropies
    return sum(ents) / len(ents) if ents else None


def p_true_zeroshot(gen: Generation) -> float | None:
    """Zero-shot p(True): the same model judges its own answer (``methods/p_true_zeroshot.py``).

    Calls the benchmark plugin on the model the API already loaded, so the prompt, the
    A/B token groups and the failure rule are the ones the profile was calibrated on.

    Args:
        gen: The generation, with ``question`` and ``model_id`` filled by :func:`generate`.

    Returns:
        ``1 - p_true`` (1.0 if p(True) could not be computed, as in the plugin); None for an
        empty answer, as for the other scorers.

    Raises:
        ValueError: If the generation has no question or model id.
    """
    if not gen.answer:
        return None
    if not gen.question or not gen.model_id:
        msg = "p_true_zeroshot needs the question and the model id of the generation"
        raise ValueError(msg)
    model, tok, _ = _load(gen.model_id)
    row = {"id": 0, "model": gen.model_id, "question": gen.question, "greedy_answer": gen.answer}
    return float(plugin_p_true_zeroshot.score([row], model, tok)["uncertainty"][0])


# Every token-baseline definition below is checked against its plugin in methods/ by
# test_scorers_match_the_plugins; p_true_zeroshot calls its plugin directly.
# There is no perplexity scorer: the plugin was removed (it ranks exactly like
# likelihood_mean), so profiles use likelihood_mean instead.
SCORERS: dict[str, Callable[[Generation], float | None]] = {
    "likelihood_sum": likelihood_sum,
    "likelihood_mean": likelihood_mean,
    "msp": msp,
    "mean_token_entropy": mean_token_entropy,
    "p_true_zeroshot": p_true_zeroshot,
}


@lru_cache(maxsize=2)
def _load(model_id: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, GenerationConfig]:
    """Load and cache the model, tokenizer and newline-stop generation config.

    The precision is the model's default in ``configs/registry/models.yaml`` (e.g. float16
    for qwen7b), so the API runs the model as its cache was made; float32 if the model is
    not registered. Generation keeps the model's own config (cache v2, which the current
    profiles were fitted on) until the profiles are rebuilt on cache-v3 results.

    Args:
        model_id: Hugging Face model id.

    Returns:
        A ``(model, tokenizer, generation_config)`` tuple.
    """
    spec = registry_entry(model_id)
    precision = spec.precision if spec is not None else "float32"
    model, tok = load_model(model_id, model_kwargs={"dtype": DTYPES[precision]})
    model.eval()
    return model, tok, stop_at_newline_config(model, tok)


def generate(model_id: str, question: str) -> Generation:
    """Generate the greedy answer exactly as the benchmark does.

    Args:
        model_id: Hugging Face id of an instruct model with a chat template.
        question: The question text.

    Returns:
        The answer with per-token log-probabilities and entropies.
    """
    model, tok, config = _load(model_id)
    prompt = f"{INSTRUCTION}\nQuestion: {question}"
    result = generate_answers(
        model,
        tok,
        prompt,
        num_return_sequences=1,
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        generation_config=config,
    )[0]
    return Generation(
        answer=result["text"],
        token_logprobs=result["token_logprobs"],
        token_entropies=result["token_entropies"],
        question=question,
        model_id=model_id,
    )
