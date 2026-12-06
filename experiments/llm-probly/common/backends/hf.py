"""Hugging Face transformers backend (white box: full next-token distribution).

Fixes over the cache-v2 generation code (see docs/model_backends.md):

* G1: every generated token gets two log-probs and entropies. The raw ones come from
  ``output_logits`` (the model's own distribution, before any logits processor); the processed
  ones from ``output_scores`` (after temperature, top-k, top-p and repetition penalty), as in v2.
* G2: temperature, top-p, top-k and repetition penalty are always set from ``GenerationParams``,
  never taken over from the model's ``generation_config``.
* G3: a prompt that went through the chat template is tokenized with ``add_special_tokens=False``,
  so templates that already contain a BOS do not get a second one.
* G4: a tokenizer without a chat template gets the plain message (with a warning), and the
  model's ``chat_template_kwargs`` from models.yaml are passed to the template.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any
import warnings

import torch

from common.backends.base import Generation, GenerationParams, UnsupportedSignalError
from common.capabilities import Signal
from common.generation import stop_at_newline_config, stop_token_ids
from common.models import model_signals

if TYPE_CHECKING:
    from transformers import BatchEncoding, GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase

    from common.models import ModelSpec

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def render_prompt(
    tok: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """The text the model sees, and whether the chat template made it (G4).

    Without a chat template the message contents are joined by newlines.
    """
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **(chat_template_kwargs or {})
        )
        return str(text), True
    warnings.warn("tokenizer has no chat template; sending the plain message", stacklevel=2)
    return "\n".join(m["content"] for m in messages), False


def encode(tok: PreTrainedTokenizerBase, text: str, *, templated: bool, device: torch.device | str) -> BatchEncoding:
    """Tokenize the prompt; no special tokens after a chat template (G3)."""
    return tok([text], return_tensors="pt", padding=True, add_special_tokens=not templated).to(device)


def run_generate(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    inputs: BatchEncoding,
    config: GenerationConfig,
    stop_strings: tuple[str, ...] = (),
) -> list[Generation]:
    """Run ``model.generate`` once and return the answers with raw and processed statistics.

    An answer ends at the first stop token (EOS or newline) or, before that, at the first token
    whose decoded prefix contains one of ``stop_strings``. Only the tokens before that end are
    scored, and the text is cut there too.
    """
    config = copy.copy(config)
    config.return_dict_in_generate = True
    config.output_scores = True
    config.output_logits = True
    if tok.pad_token_id is not None:
        config.pad_token_id = tok.pad_token_id

    with torch.inference_mode():
        # ty reads PreTrainedModel.generate/compute_transition_scores as tensors (transformers' __getattr__).
        out = model.generate(**inputs, generation_config=config)  # ty: ignore[call-non-callable]
        logprobs = model.compute_transition_scores(  # ty: ignore[call-non-callable]
            out.sequences, out.scores, normalize_logits=True
        ).float()
        # one (num_return_sequences, vocab) tensor per generated step
        step_logp = torch.stack([torch.log_softmax(s.float(), dim=-1) for s in out.scores], dim=1)
        step_raw = torch.stack([torch.log_softmax(s.float(), dim=-1) for s in out.logits], dim=1)
        generated = out.sequences[:, inputs["input_ids"].shape[-1] :]
        raw_logprobs = step_raw.gather(-1, generated.unsqueeze(-1)).squeeze(-1)
        entropies = _entropy(step_logp)
        raw_entropies = _entropy(step_raw)

    stops = torch.tensor(sorted(stop_token_ids(config, tok)), device=generated.device)
    scored = torch.cumsum(torch.isin(generated, stops).long(), dim=-1) == 0
    texts = tok.batch_decode(generated.tolist(), skip_special_tokens=True)

    answers = []
    for i, decoded in enumerate(texts):
        n, text = int(scored[i].sum()), decoded
        if stop_strings:
            n, text = _cut_at_stop_string(tok, generated[i, :n].tolist(), stop_strings, n, text)
        answers.append(
            Generation(
                text=text.strip(),
                token_logprobs=logprobs[i, :n].tolist(),
                token_entropies=entropies[i, :n].tolist(),
                token_logprobs_raw=raw_logprobs[i, :n].tolist(),
                token_entropies_raw=raw_entropies[i, :n].tolist(),
            )
        )
    return answers


def _cut_at_stop_string(
    tok: PreTrainedTokenizerBase, ids: list[int], stop_strings: tuple[str, ...], n: int, text: str
) -> tuple[int, str]:
    """Number of tokens before the first stop string, and the text up to it (unchanged if none)."""
    for k in range(1, len(ids) + 1):
        prefix = str(tok.decode(ids[:k], skip_special_tokens=True))
        hits = [prefix.find(s) for s in stop_strings if s in prefix]
        if hits:
            return k - 1, prefix[: min(hits)]
    return n, text


def _entropy(step_logp: torch.Tensor) -> torch.Tensor:
    """Entropy in nats of each step's distribution; filtered tokens (-inf) contribute 0."""
    return -(step_logp.exp() * step_logp.nan_to_num(neginf=0.0)).sum(dim=-1)


class HFBackend:
    """A local transformers model."""

    ignored_params: frozenset[str] = frozenset()  # every GenerationParams field is applied

    def __init__(self, spec: ModelSpec, model: PreTrainedModel, tok: PreTrainedTokenizerBase) -> None:
        """Wrap a loaded model and tokenizer; ``load`` does the loading."""
        self.spec = spec
        self.model = model
        self.tok = tok
        self._stop_config = stop_at_newline_config(model, tok)

    @classmethod
    def load(cls, spec: ModelSpec, *, device: str = "cpu", precision: str = "float32") -> HFBackend:
        """Download (if needed) and load the model of ``spec``."""
        from probly.representer.sampler.huggingface import load_model  # noqa: PLC0415

        if spec.hf_id is None:
            msg = f"{spec.name} has no hf_id"
            raise ValueError(msg)
        remote = {"trust_remote_code": True} if spec.trust_remote_code else {}
        model, tok = load_model(
            spec.hf_id, model_kwargs={"dtype": DTYPES[precision], **remote}, tokenizer_kwargs=remote
        )
        model = model.to(device)
        model.eval()
        return cls(spec, model, tok)

    def capabilities(self) -> frozenset[Signal]:
        """The model's signals (``common.models.model_signals``): white box without hidden states by default."""
        return model_signals(self.spec)

    def generation_config(self, params: GenerationParams, *, n: int, do_sample: bool) -> GenerationConfig:
        """The stop-at-newline config with every sampling value set explicitly (G2)."""
        config = copy.deepcopy(self._stop_config)
        config.do_sample = do_sample
        config.num_return_sequences = n
        config.max_new_tokens = params.max_new_tokens
        config.repetition_penalty = params.repetition_penalty
        if do_sample:
            config.temperature = params.temperature
            config.top_p = params.top_p
            config.top_k = params.top_k
        else:
            # Greedy ignores them; transformers' own defaults keep it from warning about them.
            config.temperature, config.top_p, config.top_k = 1.0, 1.0, 50
        return config

    def generate(self, prompt: str, params: GenerationParams, *, n: int, do_sample: bool) -> list[Generation]:
        """``n`` answers to one user message (greedy when ``do_sample`` is False)."""
        return self._generate([{"role": "user", "content": prompt}], params, n=n, do_sample=do_sample)

    def chat(self, messages: list[dict[str, str]], params: GenerationParams) -> str:
        """The greedy reply to a conversation."""
        return self._generate(messages, params, n=1, do_sample=False)[0].text

    def score_next_token(self, messages: list[dict[str, str]], candidates: list[str]) -> dict[str, float]:
        """Raw log-prob of each candidate as the first token of the reply.

        The candidate's token id is taken in context: the first token where
        ``prompt + candidate`` differs from ``prompt``, so a leading space or a merge with the
        template's last characters is handled the way the tokenizer would handle it.
        """
        text, templated = render_prompt(self.tok, messages, self.spec.chat_template_kwargs)
        inputs = encode(self.tok, text, templated=templated, device=self.model.device)
        prompt_ids = inputs["input_ids"][0].tolist()
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        scores = {}
        for cand in candidates:
            ids = encode(self.tok, text + cand, templated=templated, device="cpu")["input_ids"][0].tolist()
            if ids[: len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
                msg = f"{cand!r} does not extend the prompt as a separate token for {self.spec.name}"
                raise ValueError(msg)
            scores[cand] = float(logp[ids[len(prompt_ids)]])
        return scores

    def teacher_force(
        self, prompt: str, answers: list[str], n_tokens: list[int | None] | None = None
    ) -> list[tuple[list[float], list[float]]]:
        r"""Raw token log-probs and entropies of given answers to one user message, without generating.

        Each answer is tokenized in context (prompt + answer, after the chat template) and scored
        with one forward pass: the log-prob of every answer token under the model's own
        next-token distribution, and that distribution's entropy. Used by
        ``scripts/rescore_cache.py`` to add the raw fields of cache v3 to a v2 cache.

        A stored text does not always show which tokens were scored: generation stops at the
        first token that contains a newline, and that token can carry text too (``".\n"`` ends
        the answer ``"Paris."`` without scoring the dot). When ``n_tokens`` gives the number of
        tokens generation scored and the plain text has another number, the endings that
        ``strip()`` can remove are tried (``_match_count``). If none matches, the plain text is
        scored; the caller sees the count differ.
        """
        text, templated = render_prompt(self.tok, [{"role": "user", "content": prompt}], self.spec.chat_template_kwargs)
        prompt_ids = self._ids(text, templated)
        start = len(prompt_ids)
        stops = stop_token_ids(self._stop_config, self.tok)
        rows = []
        for i, answer in enumerate(answers):
            ids = self._ids(text + answer, templated)
            if ids[:start] != prompt_ids:
                msg = f"answer {answer!r} changes the tokens of the prompt for {self.spec.name}"
                raise ValueError(msg)
            wanted = n_tokens[i] if n_tokens is not None else None
            if wanted is not None and len(ids) - start != wanted:
                ids = self._match_count(text, answer, templated, prompt_ids, stops, wanted) or ids
            rows.append(ids)

        width = max(len(ids) for ids in rows)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids in rows], device=self.model.device)
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in rows], device=self.model.device)
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids, attention_mask=mask).logits.float()
        results = []
        for i, ids in enumerate(rows):
            # the logits at position t predict token t + 1
            step = torch.log_softmax(logits[i, start - 1 : len(ids) - 1], dim=-1)
            target = torch.tensor(ids[start:], device=step.device, dtype=torch.long)
            logprobs = step.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            results.append((logprobs.tolist(), _entropy(step).tolist()))
        return results

    def _match_count(
        self, text: str, answer: str, templated: bool, prompt_ids: list[int], stops: set[int], wanted: int
    ) -> list[int] | None:
        r"""Prompt + answer ids with ``wanted`` answer tokens, from the text plus what ``strip()`` removed.

        Two endings lose tokens from the stored text: a stop token that carries text (scored up
        to the stop token of ``answer + "\n"``), and a trailing space at ``max_new_tokens``
        that ``strip()`` dropped (``answer + " "``). ``None`` if neither gives ``wanted`` tokens.
        """
        start = len(prompt_ids)
        for suffix in ("\n", " "):
            ended = self._ids(text + answer + suffix, templated)
            cut = next((j for j in range(start, len(ended)) if ended[j] in stops), len(ended))
            if ended[:start] == prompt_ids and cut - start == wanted:
                return ended[:cut]
        return None

    def answer_tokens(self, prompt: str, answer: str) -> list[str]:
        """The tokens of ``answer`` after its prompt, as the tokenizer splits it (for reports)."""
        text, templated = render_prompt(self.tok, [{"role": "user", "content": prompt}], self.spec.chat_template_kwargs)
        start = len(self._ids(text, templated))
        return [str(t) for t in self.tok.convert_ids_to_tokens(self._ids(text + answer, templated)[start:])]

    def _ids(self, text: str, templated: bool) -> list[int]:
        return encode(self.tok, text, templated=templated, device="cpu")["input_ids"][0].tolist()

    def hidden_states(self, text: str) -> Any:  # noqa: ANN401, ARG002
        """Not provided yet (declared in the protocol for later methods)."""
        raise UnsupportedSignalError(self.spec.name, Signal.HIDDEN_STATES)

    def _generate(
        self, messages: list[dict[str, str]], params: GenerationParams, *, n: int, do_sample: bool
    ) -> list[Generation]:
        text, templated = render_prompt(self.tok, messages, self.spec.chat_template_kwargs)
        inputs = encode(self.tok, text, templated=templated, device=self.model.device)
        config = self.generation_config(params, n=n, do_sample=do_sample)
        return run_generate(self.model, self.tok, inputs, config, self.spec.stop_strings)
