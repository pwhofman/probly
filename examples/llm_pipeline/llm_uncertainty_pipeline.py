"""=====================================================
From an LLM answer to a calibrated confidence
=====================================================

Which uncertainty method should you trust for *your* language model, and what
does its score mean? This example walks through the full llm-probly pipeline
on a laptop CPU:

1. **Generate** an answer with a small instruct model and keep the
   log probability and entropy of every generated token.
2. **Methods**: turn that one generation into several uncertainty scores.
3. **Selector**: read the model's saved profile, which says which method won
   on a labelled calibration split of TriviaQA, and why.
4. **Calibrated confidence**: map the chosen method's raw score to a number in
   [0, 1] that estimates how likely the answer is correct.

Steps 3 and 4 do not refit anything. The selector and the calibration were run
once per model on the benchmark and saved as a profile
(``experiments/llm-probly/profiles/<model>.json``); this example and the
uncertainty API only read that file.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from probly.representer.sampler.huggingface import load_model

logging.getLogger("transformers").setLevel(logging.ERROR)
torch.manual_seed(0)

# %%
# Model and profile
# -----------------
#
# The confidence is only meaningful for the model the profile was fitted on, so
# the example uses the smallest benchmark model, Qwen2.5-0.5B-Instruct, and its
# profile. The prompt and generation settings are the ones the benchmark used.

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def find_repo_root() -> Path:
    """Find the probly checkout from the working directory.

    The docs build runs examples from their own folder and does not define
    ``__file__``, so search the working directory and its parents instead.
    """
    for folder in [Path.cwd(), *Path.cwd().parents]:
        if (folder / "experiments" / "llm-probly").is_dir():
            return folder
    msg = "Run this example from inside the probly repository."
    raise FileNotFoundError(msg)


# The benchmark code (generation, method plugins, correctness check, selector)
# lives in experiments/llm-probly; the example uses it instead of a copy, so it
# computes exactly what the benchmark and the API compute.
EXPERIMENT = find_repo_root() / "experiments" / "llm-probly"
sys.path.insert(0, str(EXPERIMENT))

from common.correctness import is_correct
from common.data import INSTRUCTION
from common.generation import generate_answers, stop_at_newline_config
from methods import likelihood_mean, mean_token_entropy, msp
from selector.profile import confidence, load_profile

MAX_NEW_TOKENS = 32

# load_profile validates the file (schema version, fields), as the API does.
profile = load_profile(EXPERIMENT / "profiles" / "qwen0.5b.json")
if profile.model_id != MODEL_ID:
    msg = f"The profile is for {profile.model_id}, not {MODEL_ID}"
    raise ValueError(msg)

model, tokenizer = load_model(MODEL_ID, model_kwargs={"dtype": torch.float32})
model.eval()
generation_config = stop_at_newline_config(model, tokenizer)

# %%
# Step 1: generate
# ----------------
#
# One greedy answer per question, generated exactly like the benchmark cache:
# the question goes through the chat template, generation stops at the first
# line break, and only the tokens before the stop are scored. For every scored
# token we keep its log probability and the entropy of the next-token
# distribution it was drawn from.

QUESTIONS = {  # question -> reference answers (empty: there is no correct answer)
    "What is the capital of France?": ["Paris"],
    "What is the chemical symbol for gold?": ["Au"],
    "Who wrote the novel Pride and Prejudice?": ["Jane Austen"],
    "In which year did the Berlin Wall fall?": ["1989"],
    "Which planet has a moon called Titan?": ["Saturn"],
    "What is the capital of Burkina Faso?": ["Ouagadougou"],
    "Who painted The Garden of Earthly Delights?": ["Hieronymus Bosch", "Bosch"],
    "Which element has the atomic number 74?": ["Tungsten", "Wolfram"],
    "Who was the first person to walk on Mars?": [],
}


def generate(question: str) -> dict:
    """Generate the greedy answer and its per-token statistics, as in the benchmark."""
    return generate_answers(
        model,
        tokenizer,
        f"{INSTRUCTION}\nQuestion: {question}",
        num_return_sequences=1,
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        generation_config=generation_config,
    )[0]


generations = {question: generate(question) for question in QUESTIONS}

# %%
# Step 2: methods
# ---------------
#
# Three methods need nothing beyond this one generation: maximum sequence
# probability, the mean token log likelihood and the mean token entropy. Each
# gives a raw uncertainty (higher = more uncertain); the example calls their
# plugins in ``experiments/llm-probly/methods``. The sample-based methods (lexical
# similarity, semantic entropy, ...) and the self-evaluation methods need extra
# model calls; the selector compared them too, but they are left out here to
# keep the example fast.


# The plugins read rows in the benchmark's cache format, so the generations are
# put into that format once.

rows = [
    {
        "id": number,
        "model": profile.model,
        "greedy_answer": gen["text"],
        "greedy_token_logprobs": gen["token_logprobs"],
        "greedy_token_entropies": gen["token_entropies"],
        "greedy_ll_sum": gen["ll_sum"],
        "greedy_ll_mean": gen["ll_mean"],
    }
    for number, gen in enumerate(generations.values(), start=1)
]
METHODS = {plugin.NAME: plugin for plugin in (msp, likelihood_mean, mean_token_entropy)}
records = {name: plugin.score(rows) for name, plugin in METHODS.items()}

correct = np.array([is_correct(generations[q]["text"], refs) for q, refs in QUESTIONS.items()])

for number, (question, refs) in enumerate(QUESTIONS.items(), start=1):
    answer = generations[question]["text"]
    mark = "correct" if correct[number - 1] else "wrong"
    print(f"Q{number}: {question}\n    answer: {answer}  [{mark}, reference: {', '.join(refs) or 'none'}]")

print(f"\n{'':<4}" + "".join(f"{name:>19}" for name in METHODS))
for i in range(len(QUESTIONS)):
    cells = ["failed" if records[n]["failed"][i] else f"{records[n]['uncertainty'][i]:.3f}" for n in METHODS]
    print(f"Q{i + 1:<3}" + "".join(f"{cell:>19}" for cell in cells))

# %%
# Step 3: selector
# ----------------
#
# The three scores above disagree in scale and, more importantly, in how well
# they separate right from wrong answers. The selector settled this once for
# this model: on a labelled calibration split it ranked every method by AUROC
# with a bootstrap interval, then picked the cheapest method whose AUROC is not
# significantly worse than the best one. The profile stores the choice, the
# reason and every candidate's result.

method = profile.method
print(f"Chosen method: {method.name} ({method.family}, needs {method.access}, cost {method.cost:g})")
print(f"Reason: {profile.reason}")

candidates = sorted(profile.candidates.items(), key=lambda item: item[1].auroc)
names = [name for name, _ in candidates]
auroc = np.array([m.auroc for _, m in candidates])
low = np.array([m.auroc_low for _, m in candidates])
high = np.array([m.auroc_high for _, m in candidates])
colors = ["C1" if name == method.name else "C0" for name in names]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(names, auroc, color=colors)
ax.errorbar(auroc, names, xerr=[auroc - low, high - auroc], fmt="none", ecolor="black", capsize=3, linewidth=1)
ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("AUROC on the calibration split (95% bootstrap interval)")
ax.set_title(f"Selector for {profile.model}: chosen method highlighted")
fig.tight_layout()
plt.show()

# %%
# Many intervals overlap: on a calibration split of this size the top methods
# are often not distinguishable, and then the selector prefers the cheapest.
# When it picks a token-level method, one greedy pass per question is enough;
# there is no need to sample ten answers.
#
# Step 4: calibrated confidence
# -----------------------------
#
# The chosen method's raw score has no unit; a likelihood of 0.4 says nothing on
# its own. The profile also stores a calibration map fitted on the same split
# (Platt scaling or isotonic regression, picked by cross-validated Brier score),
# which turns the raw uncertainty into the probability that the answer is
# correct. Its expected calibration error on held-out questions is stored too.


# ``selector.profile.confidence`` applies that map; it is the same function the
# uncertainty API calls.

if method.name not in METHODS:
    msg = f"The profile chose {method.name!r}; this example only computes {sorted(METHODS)}"
    raise ValueError(msg)
# An empty answer has no scored tokens and nothing to trust, so it gets
# confidence 0. (likelihood_mean scores it 0.0, "most certain", as in the cache,
# so this has to be checked on the answer and not only on the plugin's failed flag.)
chosen = records[method.name]
failed = np.array(chosen["failed"]) | np.array([not gen["token_logprobs"] for gen in generations.values()])
raw = np.array(chosen["uncertainty"])
conf = np.where(failed, 0.0, confidence(profile, raw))

ece_after = profile.calibration.ece_after
ece_text = "not measured yet" if ece_after is None else f"{ece_after:.3f}"
print(f"Calibration: {profile.calibration.type}, held-out ECE after calibration: {ece_text}")
print(f"{'':<4} {'answer':<8} {'raw':>7} {'confidence':>11}")
for number, (answer_ok, bad, u, c) in enumerate(zip(correct, failed, raw, conf, strict=True), start=1):
    raw_text = "failed" if bad else f"{u:.3f}"
    print(f"Q{number:<3} {'correct' if answer_ok else 'wrong':<8} {raw_text:>7} {c:>11.2f}")

scored = ~failed
grid = np.linspace(0.0, max(raw[scored].max(initial=0.0) * 1.2, 1.0), 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(grid, confidence(profile, grid), color="gray", label="calibration map from the profile")
ok, wrong = scored & correct, scored & ~correct
ax.scatter(raw[ok], conf[ok], color="C2", zorder=3, label="correct answer")
ax.scatter(raw[wrong], conf[wrong], color="C3", marker="x", zorder=3, label="wrong or no correct answer")
ax.set_xlabel(f"raw uncertainty ({method.name})")
ax.set_ylabel("calibrated confidence")
ax.set_ylim(0.0, 1.0)
ax.set_title(f"{profile.model}: raw score to calibrated confidence")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# The ceiling of the curve is the confidence of a perfectly certain answer,
# ``confidence(profile, 0)``. For a small model it can be well below 1: even its most
# confident TriviaQA answers are often wrong, and a calibrated score says so
# instead of reporting a near-certain probability.
#
# Nine questions are only an illustration; the calibration quality is measured
# by the ECE on the held-out split, not by this table. The uncertainty API
# (``POST /uncertainty``) runs the same four steps for one question and returns
# the answer, the calibrated confidence, the chosen method and its cost, with the
# same plugin definitions and the same ``confidence`` function.

print(f"Highest possible confidence for {profile.model}: {float(confidence(profile, 0.0)):.2f}")
