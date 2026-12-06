# Model backends and generation

Design and status of the model interface (plan section 4.1, issues G1 to G4). Built so far: the model
registry (`configs/registry/models.yaml`, `common/models.py`), the backend protocol and the Hugging Face backend
(`common/backends/`), and cache v3 in `scripts/generate.py`.

## Why

Today every model-facing script loads the model itself and keeps its own list of model ids
(`scripts/generate.py`, `scripts/bench_self_eval.py`, `scripts/c4_verbalized_prompt.py`, `api/scoring.py`).
Generation also has four problems that matter as soon as we add other model families:

| ID | Problem | Where |
|---|---|---|
| G1 | Token log-probs and entropies come from the processed scores (after temperature, top-k, top-p and repetition penalty), not from the model's own distribution. | `common/generation.py` (`compute_transition_scores(..., normalize_logits=True)` on `out.scores`) |
| G2 | Only the temperature is set. top-p, top-k and the repetition penalty come from each model's `generation_config`, so Qwen samples with top_p 0.8, top_k 20, penalty 1.1 and SmolLM2 with none. Scores are not comparable across families. | `common/generation.py` `stop_at_newline_config` |
| G3 | The chat-template string is tokenized again with special tokens, which adds a second BOS for templates that already contain one (Llama 3, Gemma). No effect on Qwen. | `common/generation.py` (`tok([text])`), `src/probly/representer/sampler/huggingface.py` |
| G4 | No fallback for tokenizers without a chat template, and no way to pass template options such as Qwen3's `enable_thinking`. | `common/generation.py`, `common/verbalized.py`, `HFSelfEvaluator` |

## What LM-Polygraph does

Checked in `IINemo/lm-polygraph` at `1b24f22`:

- `WhiteboxModel` and `BlackboxModel` (`src/lm_polygraph/utils/model.py`) hide the model behind one
  class. Estimators name their inputs (`stats_dependencies`) and stat calculators produce them.
- `GenerationParametersFactory` (`utils/generation_parameters.py`) merges generation parameters as
  config > model-native > default, and the defaults are explicit (`top_p` 1.0, `repetition_penalty` 1.0).
- `WhiteboxModel.generate` adds a `_ScoresProcessor` to the logits processors and replaces
  `generation.scores` with what it recorded ("original scores").
- `WhiteboxModel.tokenize` applies the chat template and then tokenizes with `add_special_tokens=False`.

One detail matters for us. In transformers 5.7 (`GenerationMixin._get_logits_processor`) custom
logits processors are merged after the built-in ones such as the repetition penalty, and before the
sampling warpers (temperature, top-k, top-p). So LM-Polygraph's "original" scores still include the
repetition penalty. `generate(..., output_logits=True)` returns the logits before any processor, so we
use those for the raw values instead of a logits processor.

We take three ideas (explicit generation parameters, raw scores, `add_special_tokens=False`) but not
the stat-calculator graph: our JSONL cache already plays the role of the stats store.

## Model registry

`configs/registry/models.yaml` holds one entry per model; it sits in a subfolder because config v2 reads
every `configs/*.yaml` as a run config. Keys: family, size label, status (`benchmarked` or
`candidate`), gated flag, licence, default precision, backend, and

- the id the backend needs: `hf_id` for `hf`; `model_id` (and `endpoint`) for `openai_compat`, so a
  model without Hugging Face weights, such as Ollama's `qwen2.5:0.5b`, fits the same format;
- `chat_template_kwargs`, `stop_strings` (extra stop strings of a family, filled from the Day 4 smoke
  runs; the HF backend cuts the answer and its scored tokens before the first one), `trust_remote_code`;
- `generation`: overrides of the project's generation defaults;
- `signals`: the signals the model provides, when they differ from its backend's default (`hf`: white
  box without hidden states; `openai_compat`: text only, since servers differ in whether they return
  log-probs). `common.models.model_signals(spec)` gives the result, for `cli methods --model`.

`common/models.py` reads it (`get_model`, `model_names`, `hf_ids`, `model_signals`) and rejects unknown
keys and values, so a typo fails loudly. Family differences live in this file as data, not as code
branches.

`scripts/generate.py` accepts every hf model of the registry (`MODELS`), benchmarked or candidate, so
the new-family runs need no code change.
Moving the other lists (`MODEL_ORDER`, `SIZE_LABEL`, the scripts' own `MODELS`) is part of the
pipeline and method work (plan, persons B and E).

## Signals and access levels

A backend declares which signals it provides; a method declares which it needs
(`common/capabilities.py`, person D). The access levels stay as named bundles:

| Access level | Signals |
|---|---|
| text_only | TEXT, SAMPLE_TEXT, CHAT |
| logprobs | + TOKEN_LOGPROBS, TOP_LOGPROBS(k) |
| white_box | + FULL_DISTRIBUTION, PROMPT_SCORING, HIDDEN_STATES (declared, not provided yet) |

## Backend protocol

`common/backends/base.py` (no torch import); `load_backend("qwen0.5b", device=..., precision=...)`
picks the class from the model's `backend` field:

```python
class ModelBackend(Protocol):
    spec: ModelSpec

    def capabilities(self) -> frozenset[Signal]: ...  # Signal from common.capabilities
    def generate(self, prompt: str, params: GenerationParams, *, n: int, do_sample: bool) -> list[Generation]: ...
    def chat(self, messages: list[dict], params: GenerationParams) -> str: ...
    def score_next_token(self, messages: list[dict], candidates: list[str]) -> dict[str, float]: ...
    def hidden_states(self, text: str) -> Any: ...  # raises NotImplementedError for now
```

- `GenerationParams` lists every value explicitly: temperature (0.7), top_p (1.0), top_k (0 = off),
  repetition_penalty (1.0), max_new_tokens (32) and num_samples (10). `generation_params(spec, **run)`
  resolves them as run config > `models.yaml` > project default. They never come from the model's own
  `generation_config` (G2). The seed and the newline stop rule stay in `scripts/generate.py`.
- `Generation` carries the text and, per scored token, the raw log-prob and entropy (from
  `output_logits`) and the processed ones (from `output_scores`) (G1).
- `backends/hf.py` applies the chat template with `chat_template_kwargs`, tokenizes with
  `add_special_tokens=False` (G3), and falls back to the plain prompt with a warning when the tokenizer
  has no chat template (G4).
- `capabilities()` returns `model_signals(spec)` and decides which methods run. A call that needs a
  signal the backend lacks raises `UnsupportedSignalError` (a `NotImplementedError`) naming the signal:
  a text-only backend raises it from `score_next_token` and `hidden_states`, the HF backend from
  `hidden_states`.
- `ignored_params` names the `GenerationParams` fields a backend cannot apply (an API without `top_k`,
  say). The cache meta records them as `ignored_generation_params` next to `generation_params`, so a
  reader sees which values really shaped the samples. The HF backend applies all of them.
- Greedy decoding resets temperature, top-p and top-k to transformers' own defaults (it ignores them
  anyway), so transformers no longer warns about invalid generation flags.
- `score_next_token` is what p(True) needs: the probability of each candidate token after the chat.
  Option token ids are taken in context (`encode(prompt + "A")` minus `encode(prompt)`), which the
  self-evaluation fixes (person B) build on.

## Cache v3

v3 keeps every v2 field, so all methods keep reading old caches. New:

- rows: `greedy_token_logprobs_raw`, `greedy_token_entropies_raw`, `greedy_ll_sum_raw`,
  `greedy_ll_mean_raw`, `samples_ll_sum_raw`, `samples_ll_mean_raw` (`scripts.generate.cache_fields`). The v2 fields keep the processed
  values, so old and new caches mean the same thing for the same field name.
- `.meta.json` settings: `cache_version: 3`, `backend`, `logprob_source` (`raw_and_processed`), and
  `generation_params` with every value used. The model's own sampling defaults stay in
  `environment.model_generation_config` for reference.

`common.generation.generate_answers` (used by the API and the semantic demo) now returns the raw
fields too, but keeps the v2 tokenization until those callers move to the backend.

## Rescoring v2 caches

`scripts/rescore_cache.py` turns a v2 cache into v3 without generating anything: every stored answer
(greedy and samples) is put after its prompt and scored with one forward pass
(`HFBackend.teacher_force`). The v2 fields and labels stay untouched, so results computed from them do
not change.

    uv run python -m scripts.rescore_cache --model qwen0.5b --n 200
    uv run python -m scripts.rescore_cache --model qwen0.5b --n 200 --dataset mmlu

- A text does not always show which tokens generation scored: the answer stops at the first token
  with a newline, and that token can carry text (`".\n"` ends `"Paris."` without scoring the dot).
  The number of scored tokens is known from the cache (greedy: the token list; samples:
  `ll_sum / ll_mean`), so a text whose plain tokenization gives another count is scored up to the
  stop token of `text + "\n"` instead. Answers that match neither are counted in the report.
- The cache must have been sampled with the settings of the model's `models.yaml` entry (see below),
  because the v3 meta records those as `generation_params`. Otherwise the script stops; `--force`
  rescores anyway and records the cache's real settings.
- The meta becomes a v3 meta with `logprob_source: processed_generated_raw_teacher_forced` and a
  `rescored` entry (date, device, versions); the old environment and run times are kept.
- `<cache>.rescore.json` is the diff report: mean and largest |raw - processed| of `greedy_ll_mean`,
  `greedy_ll_sum`, the mean token entropy and `samples_ll_mean`, their Spearman correlation, and the
  token count mismatches.
- `--verify K` (default 5) generates the greedy answer of the first K questions again and compares
  its raw log-probs from generation with teacher forcing of the same text. The largest difference is
  recorded as `logprob_agreement` in `results/validation/<model>.json` (`common.support`, passes at
  most 1e-4).

## Reproducing v2 caches

The v2 caches were sampled with each model's own `generation_config`: Qwen 0.5B and 1.5B with
top_p 0.8, top_k 20, repetition_penalty 1.1, Qwen 3B and 7B with penalty 1.05, and SmolLM2-1.7B with
transformers' default top_k 50 (its config sets none). Those values are the models' `generation:`
entries in `models.yaml`, so a run without overrides samples like the stored cache: same file name, no
tag, and `rescore_cache.py` can record the real settings without a mismatch.
`tests/test_models.py` checks every stored `data/*/*.meta.json` against the registry.

    uv run python -m scripts.generate --model qwen0.5b --n 5

reproduces `data/qwen0.5b/triviaqa_5.jsonl` (same answers; log-likelihoods within 3.3e-4 across
macOS and Windows). `tests/test_backends.py` checks the same on a tiny offline model.

New families get the project defaults (top_p 1.0, top_k 0, repetition_penalty 1.0) unless their entry
says otherwise. Comparing a new family with Qwen under the same sampling needs a Qwen run with
overrides, which `cache_tag` keeps apart from the default cache.

## Family quirks

Filled in on Day 4 from 5-question smoke runs.

| Model | Chat template | BOS | Stop | Option tokens | Notes |
|---|---|---|---|---|---|
| qwen3-1.7b | | | | | `enable_thinking: false` |
| llama3.2-1b / 3b | | | | | gated, access pending (4 Dec) |
| gemma3-1b | | | | | gated, access accepted; bfloat16 |
| phi4-mini | | | | | built into transformers; `trust_remote_code` only if loading fails |
| olmo2-1b | | | | | fallback if a gated family has no access |
| ollama-qwen0.5b | | | | | `openai_compat`, text only |
