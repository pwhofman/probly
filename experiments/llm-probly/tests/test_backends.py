"""Tests for the model backend (common/backends): G1-G4 and cache v3, with a tiny offline model."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from common.backends import GenerationParams, UnsupportedSignalError, generation_params, load_backend  # noqa: E402
from common.backends.hf import HFBackend, encode, render_prompt  # noqa: E402
from common.capabilities import Signal, signals_for  # noqa: E402
from common.generation import generate_answers, stop_at_newline_config  # noqa: E402
from common.models import get_model  # noqa: E402
from methods import likelihood_mean, msp  # noqa: E402
from scripts.generate import cache_fields  # noqa: E402
from tests.test_generation import PROMPT, WORDS, tiny_model  # noqa: E402

SPEC = get_model("qwen0.5b")


def backend(seed: int = 1, **spec_changes: object) -> HFBackend:
    model, tok = tiny_model(seed)
    return HFBackend(dataclasses.replace(SPEC, **spec_changes), model, tok)


# The tiny model's own generation_config: repetition penalty 1.05, transformers' default top_k 50.
LEGACY = GenerationParams(temperature=0.7, top_p=1.0, top_k=50, repetition_penalty=1.05, max_new_tokens=8)


def test_greedy_matches_the_v2_code_with_the_same_parameters():
    b = backend()
    ours = b.generate(PROMPT, LEGACY, n=1, do_sample=False)[0]
    cfg = stop_at_newline_config(b.model, b.tok)
    old = generate_answers(
        b.model, b.tok, PROMPT, num_return_sequences=1, do_sample=False, max_new_tokens=8, generation_config=cfg
    )[0]
    assert ours.text == old["text"]
    assert ours.token_logprobs == pytest.approx(old["token_logprobs"], abs=1e-6)
    assert ours.token_entropies == pytest.approx(old["token_entropies"], abs=1e-6)


def test_samples_match_the_v2_code_with_the_same_parameters_and_seed():
    b = backend()
    torch.manual_seed(7)
    ours = b.generate(PROMPT, LEGACY, n=10, do_sample=True)
    cfg = stop_at_newline_config(b.model, b.tok)
    torch.manual_seed(7)
    old = generate_answers(
        b.model,
        b.tok,
        PROMPT,
        num_return_sequences=10,
        do_sample=True,
        temperature=0.7,
        max_new_tokens=8,
        generation_config=cfg,
    )
    assert [g.text for g in ours] == [a["text"] for a in old]
    assert [g.ll_sum for g in ours] == pytest.approx([a["ll_sum"] for a in old], abs=1e-6)


def test_repetition_penalty_makes_raw_differ_from_processed():
    b = backend()
    g = b.generate(PROMPT, GenerationParams(repetition_penalty=1.5, max_new_tokens=8), n=1, do_sample=False)[0]
    assert len(g.token_logprobs) == len(g.token_logprobs_raw) > 0
    assert g.token_logprobs != pytest.approx(g.token_logprobs_raw, abs=1e-4)


def test_raw_equals_processed_without_any_processor():
    b = backend()
    g = b.generate(PROMPT, GenerationParams(max_new_tokens=8), n=1, do_sample=False)[0]
    assert g.token_logprobs == pytest.approx(g.token_logprobs_raw, abs=1e-6)
    assert g.token_entropies == pytest.approx(g.token_entropies_raw, abs=1e-6)


def test_sampling_filters_change_only_the_processed_values():
    b = backend()
    torch.manual_seed(3)
    samples = b.generate(PROMPT, GenerationParams(top_k=2, max_new_tokens=8), n=10, do_sample=True)
    for g in samples:
        # top-k 2 leaves at most two tokens, so the processed entropy is at most log 2
        assert all(h <= math.log(2) + 1e-5 for h in g.token_entropies)
        assert all(0.0 <= h <= math.log(len(WORDS)) + 1e-5 for h in g.token_entropies_raw)
        assert all(r <= p + 1e-6 for r, p in zip(g.token_logprobs_raw, g.token_logprobs, strict=True))


def test_model_defaults_do_not_leak_into_sampling():
    b = backend()
    b.model.generation_config.top_k = 3
    b.model.generation_config.repetition_penalty = 2.0
    b._stop_config = stop_at_newline_config(b.model, b.tok)  # noqa: SLF001
    cfg = b.generation_config(GenerationParams(), n=10, do_sample=True)
    assert (cfg.top_k, cfg.top_p, cfg.repetition_penalty, cfg.temperature) == (0, 1.0, 1.0, 0.7)


def bos_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Word-level tokenizer that adds a BOS, with a template that already starts with one (like Llama 3)."""
    words = ["<pad>", "<eos>", "<bos>", "user", ":", "hi", "assistant"]
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="hi"))  # noqa: S106
    tk.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tk.post_processor = tokenizers.processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 2)])
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tk,
        pad_token="<pad>",  # noqa: S106
        eos_token="<eos>",  # noqa: S106
        bos_token="<bos>",  # noqa: S106
    )
    tok.chat_template = "<bos> {% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}assistant :"
    return tok


def test_template_prompt_gets_a_single_bos():
    tok = bos_tokenizer()
    text, templated = render_prompt(tok, [{"role": "user", "content": "hi"}])
    assert templated
    ids = encode(tok, text, templated=templated, device="cpu")["input_ids"][0].tolist()
    assert ids.count(2) == 1
    assert tok([text])["input_ids"][0].count(2) == 2  # the v2 code tokenized like this


def test_no_chat_template_sends_the_plain_message_with_a_warning():
    tok = bos_tokenizer()
    tok.chat_template = None
    with pytest.warns(UserWarning, match="no chat template"):
        text, templated = render_prompt(tok, [{"role": "user", "content": "hi"}])
    assert (text, templated) == ("hi", False)
    assert encode(tok, text, templated=templated, device="cpu")["input_ids"][0].tolist() == [2, 5]


def test_chat_template_kwargs_reach_the_template():
    tok = bos_tokenizer()
    tok.chat_template = "{% if enable_thinking is defined and not enable_thinking %}nothink {% endif %}x"
    assert render_prompt(tok, [{"role": "user", "content": "hi"}], {"enable_thinking": False})[0] == "nothink x"
    assert render_prompt(tok, [{"role": "user", "content": "hi"}])[0] == "x"


def test_generation_params_precedence():
    spec = dataclasses.replace(SPEC, generation={"repetition_penalty": 1.1, "top_k": 20})
    params = generation_params(spec, top_k=5, temperature=None)
    assert params == GenerationParams(repetition_penalty=1.1, top_k=5)
    assert generation_params(dataclasses.replace(SPEC, generation={})) == GenerationParams()
    assert generation_params(SPEC) == GenerationParams(top_p=0.8, top_k=20, repetition_penalty=1.1)  # Qwen 0.5B
    with pytest.raises(ValueError, match="unknown generation parameters"):
        GenerationParams().with_overrides(top_q=0.5)


def test_capabilities_and_hidden_states():
    b = backend()
    assert b.capabilities() == signals_for("white_box") - {Signal.HIDDEN_STATES}
    assert backend(signals=frozenset({Signal.TEXT})).capabilities() == {Signal.TEXT}
    assert b.ignored_params == frozenset()
    with pytest.raises(UnsupportedSignalError, match="hidden_states") as err:
        b.hidden_states("text")
    assert err.value.signal is Signal.HIDDEN_STATES
    assert isinstance(err.value, NotImplementedError)


def test_greedy_does_not_warn_about_sampling_flags(caplog):
    b = backend()
    b.model.generation_config.top_k = 20  # like Qwen's own config
    b._stop_config = stop_at_newline_config(b.model, b.tok)  # noqa: SLF001
    with caplog.at_level("WARNING"):
        b.generate(PROMPT, GenerationParams(max_new_tokens=4), n=1, do_sample=False)
    assert "generation flags are not valid" not in caplog.text


def test_score_next_token_is_the_raw_next_token_log_prob():
    b = backend()
    messages = [{"role": "user", "content": PROMPT}]
    scores = b.score_next_token(messages, ["a", "b"])
    text, templated = render_prompt(b.tok, messages)
    inputs = encode(b.tok, text, templated=templated, device="cpu")
    with torch.inference_mode():
        logp = torch.log_softmax(b.model(**inputs).logits[0, -1], dim=-1)
    assert scores == pytest.approx({"a": float(logp[WORDS.index("a")]), "b": float(logp[WORDS.index("b")])})


def test_chat_returns_the_greedy_text():
    b = backend()
    params = GenerationParams(max_new_tokens=8)
    assert (
        b.chat([{"role": "user", "content": PROMPT}], params)
        == b.generate(PROMPT, params, n=1, do_sample=False)[0].text
    )


def test_unimplemented_backend_is_refused():
    with pytest.raises(ValueError, match="not implemented"):
        load_backend(dataclasses.replace(SPEC, backend="openai_compat"))


def test_v3_rows_keep_the_v2_fields_and_the_baselines_read_them():
    b = backend()
    params = GenerationParams(repetition_penalty=1.5, max_new_tokens=8)
    greedy = b.generate(PROMPT, params, n=1, do_sample=False)[0]
    samples = b.generate(PROMPT, params, n=3, do_sample=True)
    row: dict[str, Any] = {"id": 0, "model": "tiny", "correct": True, **cache_fields(greedy, samples)}
    v2_keys = {"greedy_answer", "greedy_ll_sum", "greedy_ll_mean", "greedy_token_logprobs", "greedy_token_entropies"}
    assert v2_keys | {"samples", "samples_ll_mean", "samples_ll_sum"} <= set(row)
    assert row["greedy_ll_sum"] == pytest.approx(sum(row["greedy_token_logprobs"]))
    assert row["greedy_ll_sum_raw"] == pytest.approx(sum(row["greedy_token_logprobs_raw"]))
    # A baseline may read the raw or the processed fields of a v3 row (it records which);
    # a v2 row without raw fields must still work and give the processed value.
    for plugin, key in ((msp, "greedy_ll_sum"), (likelihood_mean, "greedy_ll_mean")):
        result = plugin.score([row])
        source_key = f"{key}_raw" if result.get("logprob_source") == "raw" else key
        assert result["uncertainty"][0] == pytest.approx(-row[source_key])
        v2_row = {k: v for k, v in row.items() if not k.endswith("_raw")}
        assert plugin.score([v2_row])["uncertainty"][0] == pytest.approx(-v2_row[key])


def test_stop_strings_cut_the_answer_and_its_scores():
    b = backend()
    params = GenerationParams(max_new_tokens=8)
    full = b.generate(PROMPT, params, n=1, do_sample=False)[0]
    words = full.text.split()
    assert len(words) >= 2, "the tiny model's greedy answer should have at least two words"
    cut = backend(stop_strings=(words[1],)).generate(PROMPT, params, n=1, do_sample=False)[0]
    assert cut.text == full.text[: full.text.index(words[1])].strip()
    k = len(cut.token_logprobs)
    assert k < len(full.token_logprobs)
    assert cut.token_logprobs == pytest.approx(full.token_logprobs[:k])
    assert cut.token_logprobs_raw == pytest.approx(full.token_logprobs_raw[:k])
