# Model backends and generation

Design for the model interface (plan section 4.1, issues G1 to G4). Status: draft. Day 1 adds
`configs/models.yaml` and `common/models.py`; the backend code follows on Day 2.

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

## Model registry (Day 1)

`configs/models.yaml` holds one entry per model: Hugging Face id, family, size label, status
(`benchmarked` or `candidate`), gated flag, licence, default precision, backend and
`chat_template_kwargs`. `common/models.py` reads it (`get_model`, `model_names`, `hf_ids`) and rejects
unknown keys, so a typo fails loudly. Family differences live in this file as data, not as code
branches.

`scripts/generate.py` takes `MODELS` from the registry (benchmarked models only, the same six ids as
before). Candidate families become runnable once the backend applies `chat_template_kwargs` (Day 2).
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

## Backend protocol (Day 2)

`common/backends/base.py`:

```python
class ModelBackend(Protocol):
    spec: ModelSpec

    def capabilities(self) -> set[Signal]: ...
    def generate(self, prompt: str, params: GenerationParams, n: int) -> list[Generation]: ...
    def score_next_token(self, chat: list[dict], candidates: list[str]) -> dict[str, float]: ...
    def chat(self, messages: list[dict], params: GenerationParams) -> str: ...
    def hidden_states(self, text: str) -> Any: ...  # raises NotImplementedError for now
```

- `GenerationParams` lists every value explicitly: temperature, top_p, top_k, repetition_penalty,
  max_new_tokens, number of samples, seed and stop rule. Precedence as in LM-Polygraph: run config >
  `models.yaml` > project default. The project default does not read the model's own
  `generation_config` (G2).
- `Generation` carries the text and, per scored token, the raw log-prob and entropy (from
  `output_logits`) and the processed ones (from `output_scores`) (G1).
- `backends/hf.py` applies the chat template with `chat_template_kwargs`, tokenizes with
  `add_special_tokens=False` (G3), and falls back to the plain prompt with a warning when the tokenizer
  has no chat template (G4).
- `score_next_token` is what p(True) needs: the probability of each candidate token after the chat.
  Option token ids are taken in context (`encode(prompt + "A")` minus `encode(prompt)`), which the
  self-evaluation fixes (person B) build on.

## Cache v3

v3 keeps every v2 field, so all methods keep reading old caches. New:

- rows: `greedy_token_logprobs_raw`, `greedy_token_entropies_raw`, `greedy_ll_sum_raw`,
  `greedy_ll_mean_raw`, `samples_ll_sum_raw`, `samples_ll_mean_raw`. The v2 fields keep the processed
  values, so old and new caches mean the same thing for the same field name.
- `.meta.json`: `cache_version: 3`, `backend`, `logprob_source` (`raw_and_processed`), and
  `generation_params` with every value used, including the ones that came from the model.

`scripts/rescore_cache.py` (Day 3) adds the raw fields to v2 caches by teacher forcing the stored
answers, without generating again.

## Reproducing v2 caches

The new project defaults (top_p 1.0, top_k 0, repetition_penalty 1.0) give different Qwen samples
from today's caches, which used Qwen's own top_p 0.8, top_k 20 and penalty 1.1. Passing those values
explicitly must reproduce `data/qwen0.5b/triviaqa_5.jsonl` exactly; that is the regression test for
the backend.

Open decision for the team: new runs use the explicit defaults, so the existing Qwen results and
new-family results come from the same sampling setup only after a Qwen rerun (planned for
Qwen2.5-1.5B, person F, Day 4).

## Family quirks

Filled in on Day 4 from 5-question smoke runs.

| Model | Chat template | BOS | Stop | Option tokens | Notes |
|---|---|---|---|---|---|
| qwen3-1.7b | | | | | `enable_thinking: false` |
| llama3.2-1b | | | | | gated |
| gemma3-1b | | | | | gated, bfloat16 |
| phi4-mini | | | | | |
| olmo2-1b | | | | | fallback if a gated family has no access |
