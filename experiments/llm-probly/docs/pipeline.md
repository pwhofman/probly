# Pipeline & evaluation

*Describes the code in `cli.py`, `common/registry.py`, `scripts/run_benchmark.py`, `scripts/compare_models.py`,
`scripts/plot_results.py`, `common/evaluate.py` and `common/summary.py`.*

## One command per run

    uv run python -m cli run --config configs/qwen1.5b_triviaqa_200.yaml

`cli.py` is the one entry point for everything (`uv run python -m cli --help`):

| Command | What it does |
|---|---|
| `run --config <yaml>` | the five steps below for one config |
| `plan --config <yaml>` | the runs a config describes (sweeps), without running them |
| `methods [--access text_only] [--max-cost 11] [--json]` | the method registry: family, access, cost |
| `generate`, `label` | one data step on its own (same options as `scripts/generate.py`, `scripts/label.py`) |
| `compare`, `plot` | methods x models table and plots (`scripts/compare_models.py`, `scripts/plot_results.py`) |
| `check-prefix --model m --small 200 --large 1000` | the first rows of a larger cache are the smaller cache |
| `diff`, `compare-methods` | paired bootstrap between two methods / between every pair of several methods |
| `support [--explain model:method] [--readme]` | support level 0-3 of every method-model pair ([support.md](support.md)) |

`python -m scripts.<name>` still works the same.

The runner does five steps. Each step is skipped if its output already exists, so an
interrupted run continues where it stopped.

| Step | What happens | Output |
|---|---|---|
| 1. generate | answers + 10 samples per question (`scripts/generate.py`) | `data/<model>/<dataset>_<n>.jsonl` + `.meta.json` |
| 2. label | right/wrong per answer (`scripts/label.py`) | adds `correct` to the cache |
| 3. methods | every method in `common/registry.py` computes an uncertainty per question | `results/<model>/<dataset>_<n>/<method>.json` |
| 4. evaluate | metrics per method (below) | |
| 5. table | one row per method, with family, access and cost from the registry | `results/<model>/<dataset>_<n>/summary.md` |

Options:

    --methods p_true_zeroshot,likelihood_mean   run only these methods
    --skip-model-methods                        skip methods that need the LLM
    --force                                     recompute results that already exist

## Configs

One YAML file per run (or per sweep) in `configs/`. Only `model`, `dataset` and `n` are required; every other
key has a default (`DEFAULTS` in `common/config.py`), and the defaults reproduce the runs made before config v2:

```yaml
model: qwen1.5b            # short name from scripts/generate.py
dataset: triviaqa          # any dataset in common/data.py (triviaqa, mmlu)
n: 200                     # number of questions
precision: float32         # float32 | float16 | bfloat16 (default float32)
device: cpu                # cpu | mps | cuda, only used when a method loads the model (default cpu)
methods: all               # "all" or a list of method names (default all)
semantic_backend: nli      # nli | embedding: how the semantic methods compare answers (default nli)
nli_model: deberta-large   # NLI model of the semantic methods (deberta-base, deberta-large or a HF name)
nli_use_question: false    # put the question in front of each answer before NLI (default false)
embedding_model: sentence-transformers/all-mpnet-base-v2  # model of the embedding backend (default)
embedding_threshold: 0.9   # cosine threshold of the embedding backend (default 0.9)
temperature: 0.5           # generation settings: temperature, top_p, top_k, repetition_penalty,
top_k: 20                  #   max_new_tokens, num_samples; left out = the model's default (models.yaml,
                           #   then the project defaults in common/backends/base.py)
seed: 42                   # question sample and sampling seed (default 42)
max_hours: 2               # stop before starting if the estimated time of all runs is longer (default 2)
max_runs: 20               # stop before starting if the config describes more runs (default 20)
```

A misspelled key is an error, not a silent default. `--semantic-backend` on the command line overrides
`semantic_backend`. The `nli_*` defaults come from `common/nli_matrix.py` and are explained in
`docs/methods.md` ("NLI setup"). SE and discrete SE write the setup they used into their record (`"nli"`).

**Sweeps.** Any key except `methods` may hold a list of values; the config then describes one run per
combination (Cartesian product). A list under `methods` is a method selection, not a sweep.

```yaml
model: [qwen0.5b, qwen1.5b]
dataset: triviaqa
n: 200
semantic_backend: [nli, embedding]   # 2 x 2 = 4 runs
```

`uv run python -m cli run --config <yaml>` runs them one after the other; runs that need the same generation
cache or NLI cache share it, so a sweep over `semantic_backend` on an existing cache makes no generation call.
`uv run python -m cli plan --config <yaml>` prints the same runs without running anything: their results
folders, the swept values, whether the generation cache exists (and whether its precision matches), and the
time estimate below. Results folders are keyed by the semantic setup (`results_run_name` in
`common/nli_matrix.py`): the default NLI setup keeps `<model>/<dataset>_<n>`, the default embedding setup
`..._embedding`, and every other setup gets its own suffix (`..._deberta-base`, `..._deberta-large+question`,
`..._embedding-<model>@<threshold>`), so sweeps over `nli_model`, `nli_use_question`, `embedding_model` or
`embedding_threshold` work. A sweep whose runs would still share a folder is rejected, for example two
`embedding_threshold` values with the NLI backend, which ignores the threshold.

**Generation settings.** A generation setting the config leaves out keeps the model's default
(models.yaml, then the project defaults). A run whose settings or seed differ from those defaults gets
a generation tag, both in its cache file and its results folder: `temperature: 0.5, top_k: 20` writes
`data/<model>/triviaqa_200_gen-t0.5-k20.jsonl` and `results/<model>/triviaqa_200_gen-t0.5-k20/`, so it
never reuses or overwrites the default answers. Values equal to the default add no tag. The runner passes
the settings to `scripts.generate` and stops if a v3 cache records other settings than the config
resolves to. Caches older than v3 do not record their generation settings (the Qwen caches were made
with the model's own generation config, top_p 0.8, top_k 20, repetition penalty 1.1), so they cannot be
checked here; `cli support` marks them until they are rescored. `scripts.generate` refuses to replace a
finished cache whose recorded settings differ or are not recorded (`--overwrite` forces it). `cli plan` prints
the resolved settings.

**Time estimate and limits.** Before any work, `cli run` (and `cli plan`) estimates the time of all runs from
timings that earlier runs stored (`common/estimate.py`):

| Part | Timing used | Free when |
|---|---|---|
| generation | `seconds_per_question_last_run` in `data/<model>/*.meta.json` (same dataset, device, precision first) | the cache exists, or an earlier run of the sweep makes it |
| NLI | `seconds_per_question` in `data/*/*.nli.<tag>.npz` (same setup; same model first) | no method uses NLI, or all questions are cached |
| methods | `seconds_per_question` in `results/<model>/*/<method>.json` (same model, else the slowest other model) | the result file exists (unless `--force`) |

A method that never ran and does not call the model counts as 0 (it only reads the cache); loading the model
is not included. The run stops before any work if the estimate is above `max_hours` (default 2), the sweep
has more than `max_runs` runs (default 20), or a needed timing is missing (estimate "unknown").
`--max-hours` / `--max-runs` override the config, `--no-limit` starts anyway.

**NLI cache.** SE and discrete SE read and update `data/<model>/<dataset>_<n>.nli.<tag>.npz`. The runner
prints how many questions are already cached (`cache data/... (200/200 questions cached)`); with all of them
cached a `--force` rerun of SE / DSE sends nothing to the NLI model. Changed answers or another NLI setup are
detected and recomputed (see `docs/methods.md`, "Persistent NLI cache").

**Precision must match the cache.** The runner reads the precision from the cache's
`.meta.json` and stops if the config asks for another one. Precision changes the answers
(bfloat16 → float32 changed 9 of 50 answers on 0.5B), so a table must never mix them
silently.

**Memory.** Methods with `needs_model=True` load the model once per run. In float32,
1.5B needs about 6–7 GB of RAM; on an 8 GB laptop it swaps and becomes unusably slow,
so 1.5B and larger run on a machine with more memory.

## Adding a method

One file in `methods/` and one line in `common/registry.py`:

```python
# methods/my_method.py
NAME = "my_method"  # also the file name and the result file name


def score(rows, model=None, tok=None) -> dict: ...  # return a score record (CONTRACT.md); do not save or load anything


# common/registry.py, in _SPECS
MethodSpec("my_method", "self_eval", "logprobs", GREEDY + 1, needs_model=True, probability=True, note="...")
```

The fields are explained in CONTRACT.md. `probability=True` means uncertainty = 1 − probability
of being correct, so ECE is computed. Template: `methods/dummy_random.py`.

## Metrics

| Metric | Question it answers | Range |
|---|---|---|
| **AUROC** | Does the method give wrong answers a higher uncertainty than right ones? | 0.5 = random, 1 = perfect |
| **AURC** | Average error rate when the most uncertain answers are rejected | lower is better; depends on the model's accuracy |
| **PRR** | Share of the perfect method's improvement when rejecting the most uncertain answers | 0 = random, 1 = perfect; fair across model sizes |
| **ECE** | Does a stated confidence match the real accuracy? (probability methods only) | 0 = perfectly calibrated |

AUROC comes with a 95 % bootstrap interval. Ties in the uncertainty are broken randomly
and averaged over 20 orders (AURC, PRR, rejection curves). PRR and ECE are checked against
lm-polygraph's implementations in `tests/test_evaluate.py`. AUROC comes from
`probly.metrics.roc_auc_score`, which equals scikit-learn's on every stored result; AURC and
PRR are pinned on a fixed input, so a change in probly's `selective_prediction` shows up as a
failing test. ECE stays our own: `probly.metrics.expected_calibration_error` bins the winning
class of a multi-class prediction, which is a different quantity.

**Failed questions.** A failed question stores uncertainty 1.0 (CONTRACT.md rule 3). On scales
that go above 1 (`msp`, semantic entropy, `eig_val_laplacian`) that placeholder would rank it as
fairly certain, so the ranking metrics (AUROC, AURC, PRR, the bootstraps, `diff`,
`compare-methods`) first move failed questions just above the largest real score
(`common.evaluate.ranking_uncertainty`). On scales up to 1 nothing changes, and ECE uses the
stored values. The result files themselves are unchanged.

Why PRR next to AURC: a bigger model is right more often, which alone improves AURC.
PRR divides that out, so it shows whether the *ranking* got better.

## The report

    uv run python -m cli report            # writes results/report.md and results/report.html

One command, no model needed: it reads every `results/<model>/<dataset>_<n>/` that has a data cache
(runs under 100 questions are skipped) and writes

1. **Runs**: model, dataset, questions, accuracy, precision and device, and two picks per run:
   - **pick**: the cheapest method that is best or *tied* with the best (paired bootstrap below);
   - **pick via API**: the same among methods that need only text or log-probabilities.
   The random reference is never a pick. If it is itself tied with the best method, the run says
   "none (no method beats random)", as for 0.5B and 1.5B on MMLU.
2. **Methods x models** on TriviaQA 200: AUROC per model next to family, access and cost.
3. **One table per run**: AUROC with its interval, best / tied / worse with the paired difference,
   AURC, PRR, ECE, method seconds per question and the registry cost.

The HTML page is self-contained (one file, no scripts) and marks the best row, the tied rows and
the pick. `--n-boot 200` gives a quick draft; the default 1000 takes about two minutes.

## Is method X better than method Y? (paired bootstrap)

Two separate 95 % AUROC intervals often overlap even when one method is better on
almost every resample, because both methods find the same questions hard. The
paired bootstrap resamples the questions once per round, scores *both* methods on
that resample and keeps the difference. Its interval is much narrower.

Example, qwen0.5b on TriviaQA 1000: likelihood_mean 0.712 [0.672, 0.747] and
mean_token_entropy 0.696 [0.656, 0.735] overlap almost completely, yet the paired
difference is +0.016 [+0.003, +0.028]: likelihood_mean is better, by a little.

    uv run python -m cli diff --run qwen0.5b/triviaqa_1000 likelihood_mean mean_token_entropy
    # On qwen0.5b/triviaqa_1000, likelihood_mean is better than mean_token_entropy: AUROC 0.712 vs 0.696, ...

`--metric prr` or `--metric aurc` compare another metric. In code:
`common.evaluate.paired_bootstrap(u_a, u_b, correct)` returns the difference, its
interval and `.verdict` (`"A"`, `"B"` or `"tie"`).

Every `summary.md` compares each method with the best one of the run:

| column | meaning |
|---|---|
| `vs_best` | `best`; `tied` = the interval of the difference contains 0, the data cannot tell it apart from the best; `worse` |
| `d_auroc` | AUROC minus the best AUROC |
| `d_ci_low`, `d_ci_high` | paired 95 % interval of `d_auroc` |

"Tied" is the same test the selector uses before it picks the cheapest of the
tied methods.

**Several methods at once.** `compare-methods` prints the metrics of the chosen methods (AUROC with
its interval, PRR, AURC, ECE, failed questions) and a pairwise table: the cell in row A and column B is
the paired improvement of A over B with its 95 % interval, `*` when it excludes 0. Any results folder
works, also `<run>_embedding`.

    uv run python -m cli compare-methods --run qwen0.5b/triviaqa_200 --methods msp,semantic_entropy,p_true_zeroshot
    uv run python -m cli compare-methods --run qwen1.5b/triviaqa_200_embedding --metric prr --out results/cmp.md

## Comparing models and plots

After the runner has run for each model:

    uv run python -m scripts.compare_models --dataset triviaqa --n 200
    uv run python -m scripts.plot_results --dataset triviaqa --n 200 --curves-model qwen1.5b

- `results/comparison_<dataset>_<n>.md`: one table per metric, methods × model sizes
- `results/plots/<dataset>_<n>_auroc_vs_size.png`, `..._prr_vs_size.png`: one line per method
- `results/plots/<dataset>_<n>_<model>_rejection.png`: accuracy of the kept answers vs share rejected,
  with the perfect (oracle) and random reference

Each method keeps the same colour and marker in every plot.
