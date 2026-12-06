"""Tests for scripts/rescore_cache.py: teacher forcing gives the raw values of generation, with a tiny offline model."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from common import data, io  # noqa: E402
from common.backends import generation_params  # noqa: E402
from common.backends.hf import HFBackend  # noqa: E402
from common.models import get_model  # noqa: E402
from common.support import load_records  # noqa: E402
from tests.test_generation import PROMPT, tiny_model  # noqa: E402

from scripts import generate, rescore_cache  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

SPEC = get_model("qwen0.5b")
PARAMS = dataclasses.replace(generation_params(SPEC), max_new_tokens=6)


def backend(seed: int = 1) -> HFBackend:
    model, tok = tiny_model(seed)
    return HFBackend(dataclasses.replace(SPEC, generation=PARAMS.as_dict()), model, tok)


def test_teacher_forcing_gives_the_raw_values_of_generation():
    compared = 0
    for seed in range(3):
        b = backend(seed)
        torch.manual_seed(seed)
        answers = [*b.generate(PROMPT, PARAMS, n=1, do_sample=False), *b.generate(PROMPT, PARAMS, n=6, do_sample=True)]
        forced = b.teacher_force(PROMPT, [g.text for g in answers], [len(g.token_logprobs_raw) for g in answers])
        for g, (logprobs, entropies) in zip(answers, forced, strict=True):
            # the word-level test tokenizer does not always give back the generated tokens from the text
            if len(logprobs) != len(g.token_logprobs_raw) or not logprobs:
                continue
            compared += 1
            assert logprobs == pytest.approx(g.token_logprobs_raw, abs=1e-5)
            assert entropies == pytest.approx(g.token_entropies_raw, abs=1e-5)
    assert compared >= 5


def test_a_stop_token_with_text_is_not_scored():
    """An answer ended by a stop token that carries text (a dot plus newline) is scored without that token."""
    b = backend()
    b.tok.backend_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Split(" ", "removed")
    plain, ended = b.teacher_force(PROMPT, ["Paris .", "Paris ."], [None, 1])
    assert len(plain[0]) == 2
    assert ended[0] == pytest.approx(plain[0][:1])
    unmatched = b.teacher_force(PROMPT, ["Paris ."], [5])[0]
    assert unmatched == plain  # no way to reach 5 tokens: the plain text is scored


def test_a_trailing_space_dropped_by_strip_is_scored():
    """An answer cut at max_new_tokens after a space token: the stored text lost that token."""
    b = backend()
    b.tok.backend_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Split(" ", "isolated")
    plain, cut = b.teacher_force(PROMPT, ["Paris", "Paris"], [None, 2])
    assert len(plain[0]) == 1
    assert len(cut[0]) == 2
    assert cut[0][0] == pytest.approx(plain[0][0])


def test_scored_counts_come_from_the_stored_sums_and_means():
    row = {
        "greedy_token_logprobs": [-1.0, -2.0],
        "samples": ["a b c", "", "Japan", "x y z"],
        "samples_ll_sum": [-3.0, 0.0, 0.0, -0.9],
        "samples_ll_mean": [-1.0, 0.0, 0.0, -0.3],
    }
    # "Japan" with log-prob 0: every step was the only token top-k/top-p kept, so the count is unknown
    assert rescore_cache.scored_counts(row) == [2, 3, 0, None, 3]


def write_v2_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, b: HFBackend, n: int = 3) -> Path:
    """A v2 cache of ``n`` questions made with the tiny model, and every path redirected to ``tmp_path``."""
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(io, "RESULTS_ROOT", tmp_path / "results")
    questions = [{"id": i, "question": "the Paris", "aliases": ["Paris"]} for i in range(n)]
    monkeypatch.setattr(rescore_cache, "load_questions", lambda *_a, **_k: questions)
    monkeypatch.setattr(rescore_cache, "load_backend", lambda *_a, **_k: b)
    monkeypatch.setattr(rescore_cache, "build_prompt", lambda _q: PROMPT)
    v2_meta = {
        "settings": {
            "cache_version": 2,
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "dataset": "triviaqa",
            "n": n,
            "seed": 42,
            "precision": "float32",
            "temperature": 0.7,
            "max_new_tokens": 32,
            "num_samples": 10,
        },
        "environment": {"model_generation_config": {"top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1}},
        "finished": "2026-11-13T14:20:45+00:00",
    }
    rows = []
    for q in questions:
        torch.manual_seed(q["id"])
        greedy = b.generate(PROMPT, PARAMS, n=1, do_sample=False)[0]
        samples = b.generate(PROMPT, PARAMS, n=4, do_sample=True)
        v3 = generate.cache_fields(greedy, samples)
        v2 = {k: v for k, v in v3.items() if not k.endswith("_raw")}
        rows.append({**q, **v2, "model": v2_meta["settings"]["model"], "correct": True})
    path = data.cache_path("qwen0.5b", n)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    data.cache_path("qwen0.5b", n, suffix=".meta.json").write_text(json.dumps(v2_meta))
    return path


def test_rescoring_adds_the_raw_fields_and_a_v3_meta(tmp_path, monkeypatch):
    b = backend()
    path = write_v2_cache(tmp_path, monkeypatch, b)
    before = data.load_jsonl(path)
    rescore_cache.main(["--model", "qwen0.5b", "--n", "3", "--verify", "2"])

    after = data.load_jsonl(path)
    for old, new in zip(before, after, strict=True):
        assert {k: new[k] for k in old} == old  # every v2 field (and the labels) unchanged
        forced = b.teacher_force(PROMPT, [old["greedy_answer"], *old["samples"]])
        assert new == old | rescore_cache.raw_fields(forced[0], forced[1:])

    meta = json.loads(data.cache_path("qwen0.5b", 3, suffix=".meta.json").read_text())
    assert meta["settings"]["cache_version"] == generate.CACHE_VERSION
    assert meta["settings"]["logprob_source"] == rescore_cache.LOGPROB_SOURCE
    assert meta["settings"]["generation_params"] == generation_params(get_model("qwen0.5b")).as_dict()
    assert meta["settings"]["model_registry_entry"] == "qwen0.5b"
    assert meta["rescored"]["from_cache_version"] == 2
    assert meta["finished"] == "2026-11-13T14:20:45+00:00"  # the old run's entries are kept

    report = json.loads(data.cache_path("qwen0.5b", 3, suffix=".rescore.json").read_text())
    assert report["rows"] == 3
    assert report["greedy_token_count_mismatch"] == 0
    examples = report["token_count_mismatch_examples"]  # the word-level test tokenizer has some
    assert len(examples) == report["greedy_token_count_mismatch"] + report["sample_token_count_mismatch"]
    assert all(len(e["tokens"]) == e["teacher_forced"] for e in examples)
    assert report["logprob_agreement"]["compared"] == 2
    assert report["logprob_agreement"]["passed"] is True
    record = load_records("qwen0.5b")["logprob_agreement"]
    assert record["passed"] is True
    assert record["source"] == "scripts/rescore_cache.py"


def test_rescored_rows_have_every_v3_field(tmp_path, monkeypatch):
    b = backend()
    path = write_v2_cache(tmp_path, monkeypatch, b, n=2)
    rescore_cache.main(["--model", "qwen0.5b", "--n", "2", "--verify", "0"])
    g = b.generate(PROMPT, PARAMS, n=1, do_sample=False)[0]
    v3_keys = set(generate.cache_fields(g, [g]))
    assert all(v3_keys <= set(row) for row in data.load_jsonl(path))
    assert "logprob_agreement" not in load_records("qwen0.5b")


def test_a_rescored_cache_is_not_rescored_again(tmp_path, monkeypatch):
    write_v2_cache(tmp_path, monkeypatch, backend(), n=2)
    rescore_cache.main(["--model", "qwen0.5b", "--n", "2", "--verify", "0"])
    with pytest.raises(SystemExit, match="already has raw log-probs"):
        rescore_cache.main(["--model", "qwen0.5b", "--n", "2", "--verify", "0"])


def test_a_cache_sampled_with_other_settings_is_refused(tmp_path, monkeypatch):
    write_v2_cache(tmp_path, monkeypatch, backend(), n=2)
    meta_path = data.cache_path("qwen0.5b", 2, suffix=".meta.json")
    meta = json.loads(meta_path.read_text())
    meta["environment"]["model_generation_config"]["top_k"] = 50
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="other settings"):
        rescore_cache.main(["--model", "qwen0.5b", "--n", "2", "--verify", "0"])
    rescore_cache.main(["--model", "qwen0.5b", "--n", "2", "--verify", "0", "--force"])
    meta = json.loads(meta_path.read_text())
    assert meta["settings"]["generation_params"]["top_k"] == 50  # the meta records what was really used


def test_disagreeing_raw_values_fail_the_agreement_check(monkeypatch):
    b = backend()
    real = b.teacher_force
    monkeypatch.setattr(
        b, "teacher_force", lambda p, a, n=None: [([x + 1e-3 for x in lp], e) for lp, e in real(p, a, n)]
    )
    row = {"id": 0, "greedy_answer": ""}
    check = rescore_cache.verify(b, [row], {0: PROMPT}, k=1)
    assert check["passed"] is False
    assert check["max_abs_diff"] == pytest.approx(1e-3, abs=1e-6)


def test_diff_report_compares_raw_with_processed():
    row = {
        "greedy_ll_mean": -1.0,
        "greedy_ll_sum": -2.0,
        "greedy_token_logprobs": [-1.5, -0.5],
        "greedy_token_entropies": [1.0, 1.0],
        "samples_ll_mean": [-1.0, -2.0],
        "samples_ll_sum": [-1.0, -2.0],
        "samples": ["a", "b"],
    } | rescore_cache.raw_fields(([-2.0, -1.0], [2.0, 1.0]), [([-1.0], []), ([-3.0], [])])
    report = rescore_cache.diff_report([row])
    assert report["greedy_ll_mean"]["mean_raw_minus_processed"] == pytest.approx(-0.5)
    assert report["greedy_mean_token_entropy"]["max_abs_diff"] == pytest.approx(0.5)
    assert report["samples_ll_mean"]["n"] == 2
    assert report["samples_ll_mean"]["spearman"] == pytest.approx(1.0)
