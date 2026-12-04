# Decision log

One line per scope or design decision: what we decided, why, and where it happened. Details stay in
the linked PR or doc; this page is the index. Add new decisions at the top of their section, with the
PR that carries them. PR numbers refer to this fork (`elifkaracaa/probly`).

## Methods (which scores exist)

| date | decision | why | where |
|---|---|---|---|
| 28 Nov | Drop `likelihood_sum` and `scripts/baseline_likelihood.py`. | Same formula as `msp` (`-sum(greedy_token_logprobs)` = `-greedy_ll_sum`, equal on all 200 rows of qwen0.5b/triviaqa_200); no plugin, only a week-1 file on 50 questions. Nothing is lost: it is in every table as `msp`. | #98 |
| 28 Nov | The hybrid scores (`cocoa_msp`, `cocoa_p_true`) stay in the table as family `hybrid`, but are not preferred. | They win only on 1.5B (within noise) and lose to p(True) from 3B on; the product is about 0 when the samples agree or p(True) is about 1. The selector rerun changes no pick. | #82, #96, [methods.md](methods.md#hybrid-scores-cocoa) |
| 30 Nov | The main table keeps the week-1 0-100 prompt for `verbalized_2s`; the anchored 0-10 prompt is a size-dependent result, not the new default. | On 7B the anchored prompt is worse than the week-1 prompt (0.667 vs 0.734, paired difference -0.066 [-0.116, -0.021]), while it helps on 1.5B and 3B. | #124, [methods.md](methods.md#verbalized-confidence-prompt) |
| 28 Nov | Verbalized confidence stays a method; the anchored 0-10 prompt is the better prompt. | The rule for the new verbalized-confidence prompt (baseline only if AUROC < 0.65 on 1.5B and 3B) is not met: anchored gives 0.644 (1.5B) and 0.804 (3B), +0.107 / +0.091 over the week-1 prompt (paired intervals above 0). The main table keeps the week-1 prompt until all sizes are rerun. | #76, [methods.md](methods.md#verbalized-confidence-prompt) |
| 20 Nov | Drop `perplexity`. | `perplexity = exp(likelihood_mean)` keeps the order, so AUROC, AURC and PRR are identical on all four sizes; the selector would get the same method twice. | #47 |
| 9 Nov | p(True) uses the `plain_ab` prompt (no chat template, next token A vs B). | Chosen by the week-1 sanity comparison against `chat_groups` (`notebooks/p_true_prompt_modes.ipynb`). | #6 |

## Semantic methods and NLI

| date | decision | why | where |
|---|---|---|---|
| 28 Nov | Headline table shows three agreement methods: `semantic_entropy` (reference), `eig_val_laplacian` (best AUROC of the family at 1.5B, 0.784; PRR within 0.002 of the best) and `lexical_similarity` (cheapest, no NLI); the other six are in the full generated report. | All nine agreement methods are within 0.74-0.78 AUROC on TriviaQA-200 and tied at 0.5B; discrete SE is almost identical to SE. README table picked by hand; a headline list in the report scripts is "later". | group chat |
| 28 Nov | MMLU "best" labels among the agreement methods are not reported as results. | One-letter answers make most samples agree, so most questions tie (eccentricity: 198 of 200 at 1.5B); all agreement AUROCs are 0.49-0.55 and `dummy_random` is "best" on qwen1.5b/mmlu_200 (0.553). Found by Elçin in the #102 review. | #102 |
| 28 Nov | For qwen1.5b/triviaqa_200, only `deg_mat` is regenerated from the NLI cache; the other NLI methods keep their files. | The committed run computed NLI live (differences up to 4e-7). Only `deg_mat` has different scores; re-running the others would only set their NLI timing to ~0 s and lose the real cost used in the README. | #123 (#112) |
| 28 Nov | `eig_val_laplacian` and `eccentricity` are rounded to 9 decimals (`SPECTRAL_DECIMALS`). | Many questions tie exactly (all answers agree, or c separated groups), and ~1e-15 eigensolver noise decided their order, so AUROC changed between machines (0.750 -> 0.754). Rounding makes ties stay ties. | #102 |
| 23 Nov | No answer normalization (case, punctuation) before deduplication. | The NLI model already treats such pairs as the same meaning: 1-3 % fewer NLI pairs, no SE/DSE score changes on 0.5B/1.5B; normalization would join "3.5"/"35". | #64, [methods.md](methods.md) |
| 23 Nov | Default NLI setup: deberta-large on the answers only (probly's library default stays deberta-base). | Best agreement with 80 hand-labelled pairs (0.971, second labeller 20/20); same SE AUROC as the other setups; the extra time is paid once per cache. The question in front doubles the time with no consistent gain. | #56, [methods.md](methods.md#nli-setup) |

## Self-evaluation code

| date | decision | why | where |
|---|---|---|---|
| 30 Nov | `p_true_empirical` now uses the library code on all four sizes (3B and 7B rerun on the 24 GB machine). | Same implementation everywhere; AUROC 0.830 -> 0.842 (3B) and 0.824 -> 0.835 (7B), a sampling difference. The selector rerun changes no pick. | #124 |
| 28 Nov | Keep `common/reflexive.py` and `scripts/r3_methods.py` as the week-1 reference, typed and linted; one verbalized implementation (`common/verbalized.py`). | The equivalence test of the self-evaluation representer, the bench script and the week-1 notebooks use them; deleting them would break those. | #80 |
| 28 Nov | Rerun `p_true_empirical` with the library code on 0.5B and 1.5B; 3B and 7B keep the week-2 run until the 24 GB machine reruns them. | The batched empirical p(True) sampling draws different random numbers, so the stored week-2 scores were not reproducible. New AUROC 0.512 / 0.765 (sampling difference only). 3B float32 does not fit on a 16 GB Mac. | #81 |
| 27 Nov | Empirical p(True) samples one question per `generate` call by default. | Several questions per call were 3-5x slower on CPU; the batch size stays a parameter for a GPU. | #75 |

## Data and runs

| date | decision | why | where |
|---|---|---|---|
| 3 Dec | Runs are limited by an estimated time (`max_hours`, default 2) and a run count (`max_runs`, default 20) from stored timings (`common/estimate.py`); an unknown estimate also stops the run; `--no-limit` overrides. Seconds are reported, but budgets in the selector keep the generation-pass unit. | A sweep can multiply runs quickly; stored seconds depend on the machine, so they guard a run but are not a method cost. Stopping on an unknown estimate is the safe default for new models. | #137, [pipeline.md](pipeline.md#configs) |
| 3 Dec | Config v2 stays a flat YAML mapping: only `model`, `dataset`, `n` are required, every other key has a default (`common/config.py` `DEFAULTS`), and a list value on any key except `methods` expands into one run per combination. Unknown keys are errors, and two runs that would write to the same results folder are rejected. Generation parameters are not config keys yet. | All existing configs parse unchanged and give the same run; a typo no longer falls back to a default silently; until results are keyed by the semantic setup, a sweep over e.g. `nli_model` would overwrite its own results. Generation keys come with the explicit generation settings of the model backend, so a config never claims a setting the generator ignores. | #137, [pipeline.md](pipeline.md#configs) |
| 23 Nov | Qwen2.5-7B on MMLU is dropped for this week. | mps runs out of memory on the long MMLU prompts, cpu bfloat16 is too slow, mps batches of 2 give NaN logits; all 7B TriviaQA results are complete. | #65, [benchmark_caches.md](benchmark_caches.md) |

## Repository and process

| date | decision | why | where |
|---|---|---|---|
| 28 Nov | Before an incremental docs build, CI removes generated gallery folders whose source folder in `examples/` has no README (sphinx-gallery never builds those, so they can only be leftovers). | The docs cache is restored from earlier runs and saved even after a failed build; a moved or removed example folder left stale pages there, which failed the strict build again on every rerun (#77). | #77 (`.github/workflows/_docs-build.yml`) |
| 28 Nov | `main` is protected by a ruleset: merging needs a PR with 1 approval and green `Code Quality Checks`, `Experiment Tests (ubuntu, py3.13)` and `Test Documentation Build / build`; no force pushes or deletion; only the repository admin can bypass, and only for pull requests. | It enforces the team rule that every PR is merged only after its reviewer approved it and the checks pass, instead of relying on everyone remembering it. | Repository settings (Rulesets) |
| 28 Nov | Deploy Docs is disabled on the fork (GitHub Actions setting, reversible). | It is upstream's deployment to pwhofman.github.io and needs a release asset the fork does not have, so it failed on every push to main. | Actions settings |
| 28 Nov | Docstring examples that need a model download are literal blocks (`::`), not `>>>` with `# doctest: +SKIP`. | sphinx-codeautolink cannot match the trimmed doctest flags, and the strict docs build (`-W`) turned that into a failure on every PR. | #85 |
| 28 Nov | Alexandru's week-3 f-branch PRs (#42, #45, #50, #55) are continued in #74, #77, #79 (his work kept or credited; #42's text goes into the README rewrite) and closed with a link once those are merged and he agrees. | The old branches conflict with main and would bring back problems already fixed (model download in the docs build, outdated positioning page, dead links). | #74, #77, #79 |
| 27 Nov | Erim's remaining self-evaluation tasks (self-evaluation representer in probly, batched empirical p(True), coverage column, new verbalized-confidence prompt, hybrid scores) are taken over by Elif; his commits stay unchanged, fixes go on top. | This work was not in main at the end of week 3. | #46, #75, #54, #76, #82 |

## Demo, docs and README

| date | decision | why | where |
|---|---|---|---|
| 28 Nov | One demo generator: `demo/build_demo.py` builds the README block, demo page and cards from the profiles; the animation script moves into `demo/` and `build_demo.py --animation-run` calls it. | Two generators did different things (animation vs. selector view); one tool in one folder, with tests, and the profiles read through `selector.profile.load_profile` (one parser). | #79, #87, #121 |
| 28 Nov | The LLM pipeline example is shown in the docs gallery but not executed, in its own folder `examples/llm_pipeline/`. | Executing it would download Qwen2.5-0.5B in every docs build; a README in upstream's `examples/llm/` would turn upstream's scripts into a gallery section. | #77 |
| 28 Nov | The text-only backend (f2) is not merged; it is presented as a next step. | 1626 lines on an old base, conflicts in `_se_common.py`, and new methods in another task's area. | #41 |
| 28 Nov | Notebook outputs are kept; only local `/Users/` paths are removed. Notebooks get descriptive names; the codes in their text stay as part of the record, the titles link `docs/names.md`. | The outputs are the only record of the week-1 results; re-running needs the models and data. | #93 |
| 28 Nov | `archive/` is deleted. | Superseded week-1 scripts; git keeps the history; removes 51 role codes and two lint exclusions. | #78 |
| 28 Nov | Role codes are replaced by descriptive names; `docs/names.md` is the one glossary. | Codes meant nothing to outside readers and some changed meaning between weeks. | #84, #86, #126, #127 |
| 28 Nov | The README becomes quickstart -> results -> methods -> how to add a method; details move into docs/. | 318 lines, partly outdated; the selector is the centerpiece and leads. | #116 |

## Evaluation and comparison

| date | decision | why | where |
|---|---|---|---|
| 3 Dec | Failed questions are ranked most uncertain in the ranking metrics (just above the largest real score); the stored placeholder 1.0 and the file contract stay. | 1.0 lies inside or below the range of unbounded scores (`msp`, SE, `eig_val_laplacian` >= 1), so a failed question looked certain there. Tables change only where such a method failed (none today). | evaluation PR, [pipeline.md](pipeline.md#metrics) |
| 3 Dec | AUROC uses `probly.metrics.roc_auc_score`; ECE keeps our binary-probability definition; AURC/PRR are pinned by a test. | probly's AUROC equals scikit-learn's on all 174 stored result files (max difference 2e-16); probly's ECE measures the winning-class confidence of a multi-class prediction; open upstream PR #688 may change `selective_prediction`. | evaluation PR |

## Config and results folders

| date | decision | why | where |
|---|---|---|---|
| 4 Dec | `run_name` of a config calls `results_run_name` (Person C), and `embedding_model` is a config key. Sweeps over any semantic setting now work; only runs that are really the same (e.g. NLI backend with two embedding thresholds) are rejected. | Before, every NLI setup and every embedding threshold shared one folder (G6), so the config had to reject those sweeps. | config-run-name PR, [pipeline.md](pipeline.md#configs) |
| 4 Dec | Generation settings (temperature, top_p, top_k, repetition_penalty, max_new_tokens, num_samples, seed) are config keys; unset = the model's default (#141). Settings that differ from the defaults go into the cache file and results folder name as a generation tag (`_gen-t0.5-k20`); a v3 cache with other recorded settings stops the run. | Different settings give different answers, so they must never share a cache or a results folder (plan 4.6); a tag that lists only the changed values keeps today's paths for the defaults. v2 caches record no settings and cannot be checked; support levels mark them for rescoring. | config-generation PR, [pipeline.md](pipeline.md#configs) |

## Support levels

| date | decision | why | where |
|---|---|---|---|
| 3 Dec | Support level 0-3 per method-model pair from automated checks only (`common/support.py`); every check is pass, fail or pending; the level counts passes only, the bracketed ceiling shows what pending checks hold back; README claim and report section are generated from it. | A level is a claim; "not implemented yet" must neither downgrade a full run silently nor count as validated (plan 4.5). | PR 3, [support.md](support.md) |
| 3 Dec | Checks that need a model are recorded in `results/validation/<model>.json` (`record_check`); the existing sanity runs count as records. Semantic-model probe checks are LLM-independent: one shared file `semantic_models.json`, looked up with the tag each score record stores in `"nli"` (review #144). Log-prob agreement applies to every method that reads log-probs (not only the baselines); MMLU labels count as checked (exact letter). | One file format lets every person add their check without touching support.py; a method that reads log-probs depends on them as much as a baseline does. | PR 3 |

## Model order and labels

| date | decision | why | where |
|---|---|---|---|
| 4 Dec | `MODEL_ORDER` (common/summary.py) and `SIZE_LABEL` (scripts/plot_results.py) come from the model registry (#141): the main family (Qwen2.5) first, then the others in registry order. | They were hand-written and out of date (`smollm135m` instead of `smollm2`, no label for `smollm2-1.7b`); new families need no code change. | model-order PR |
