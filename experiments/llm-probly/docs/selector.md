# Method selector

Which uncertainty method should I use for my model, with my access and my budget? The selector answers this
per model and turns the chosen method's score into a calibrated confidence in [0, 1]. The result is one profile
per model (`profiles/<model>.json`, format in [`CONTRACT.md`](../CONTRACT.md#profile)) that the API and the demo read.

How it decides, per model (`selector/`):
1. Split the questions into a calibration half (100) and a held-out half (100), stratified by correctness.
2. On the calibration half, rank every method by AUROC and PRR with 95 % bootstrap intervals.
3. Keep only the methods the user can run: their required signals (`common/capabilities.py`) must be offered by
   the access level, and their cost must fit the budget (`common/registry.py`). Methods that failed on more than
   5 % of the questions are left out.
4. Compare every method with the best one in a paired bootstrap. The **cost mode** decides among the methods that
   are not significantly worse: `aware` (default) chooses the cheapest, `budget` the same within `--max-cost`,
   `ignore` the best.
5. **Quality guard**: a method can only be chosen if the lower end of its AUROC interval is above 0.5, i.e. it is
   better than random. If no method passes, the model gets no pick (`no method is better than random`).
6. Calibrate the chosen score with probly's Platt or isotonic calibration (chosen by 5-fold CV).
7. **Budget tiers**: steps 3-6 are repeated for every access level and budget (1, 2, 11, 12, 13, unlimited), so
   the API can serve a lower budget or a weaker access level from the profile alone.
8. The profile records the **support level** of the chosen method on that model ([support.md](support.md)).

Optional, `--stack`: all candidates above the guard are combined in a logistic regression on their
quantile-normalized scores (`selector/combine.py`). The stack replaces the single method only if its held-out
AUROC gain has a 95 % interval above 0 and its combined cost (shared samples and NLI counted once,
`common.registry.combined_cost`) fits the budget.

Run it (from `experiments/llm-probly`):

    uv run python -m selector.select --save        # choose, calibrate, fill the tiers, write profiles/<model>.json
    uv run python -m selector.select --access text_only --max-cost 2 --cost-mode budget
    uv run python -m selector.evaluate --splits 10 --out results/selector_held_out.md   # selector vs fixed methods
    uv run python -m selector.profile profiles/qwen1.5b.json                            # print a profile
    uv run python -m cli methods --model ollama-qwen0.5b                                # methods a model can run

**Choice per model** (TriviaQA-200, split seed 0, `profiles/`):

| model | chosen | why | calibration | held-out ECE | support |
|---|---|---|---|---|---|
| qwen0.5b | likelihood_mean | tied with the best (eccentricity), 12x cheaper | Platt | 0.091 | 0 |
| qwen1.5b | likelihood_mean | tied with the best (cocoa_p_true), 13x cheaper | Platt | 0.095 | 0 |
| qwen3b | p_true_zeroshot | best; every cheaper method is significantly worse | isotonic | 0.219 → 0.103 | 0 |
| qwen7b | mean_token_entropy | tied with the best (p_true_zeroshot), 2x cheaper | Platt | 0.126 | 0 |
| smollm2-1.7b | msp | best on the calibration half | isotonic | 0.077 | 0 |

Support is level 0 everywhere for now: the caches are version 2, and level 1 needs version 3 (`rescore_cache.py`).
The profiles are rewritten after the rescored results are merged.

**Held-out check** over 10 random splits ([`results/selector_held_out.md`](../results/selector_held_out.md)).
Which questions land in the calibration half changes the choice:

| model | chosen method (number of splits out of 10) |
|---|---|
| qwen0.5b | likelihood_mean (9), mean_token_entropy (1) |
| qwen1.5b | mean_token_entropy (9), likelihood_mean (1) |
| qwen3b | mean_token_entropy (8), p_true_zeroshot (2) |
| qwen7b | mean_token_entropy (8), msp (2) |
| smollm2-1.7b | likelihood_mean (4), mean_token_entropy (3), msp (3) |

| strategy | mean AUROC over models (sd over splits) | selector minus strategy, mean [min, max] | cost |
|---|---|---|---|
| **selector (per model)** | **0.809** (0.012) | | mostly 1 |
| always mean_token_entropy | 0.811 (0.015) | −0.003 [−0.017, +0.009] | 1 |
| always likelihood_mean | 0.803 (0.012) | +0.006 [−0.003, +0.012] | 1 |
| always p_true_zeroshot | 0.779 (0.019) | +0.030 [−0.003, +0.061] | 2 |
| always semantic_entropy | 0.757 (0.014) | +0.051 [+0.032, +0.063] | 12 |
| always greedy_cluster_share | 0.755 (0.014) | +0.053 [+0.041, +0.071] | 12 |
| always largest_cluster_share | 0.754 (0.014) | +0.055 [+0.037, +0.068] | 12 |

**Stack** (`--stack`, split seed 0, held-out stack minus best single method): qwen0.5b +0.067 [+0.016, +0.130]
(chosen, cost 15); qwen1.5b +0.047 [−0.003, +0.101]; qwen3b +0.020 [−0.017, +0.060]; qwen7b +0.026 [−0.009, +0.067];
smollm2-1.7b +0.039 [−0.010, +0.097]. The API cannot compute a stack yet, so the saved profiles do not use it.

**Takeaways**
1. Over 10 splits the selector is on par with the best fixed method (within ±0.01 AUROC of always using
   mean_token_entropy) and about 0.05 better than the semantic methods, which cost 12x more.
2. With 100 calibration questions most methods are statistically tied, so the cheapest tied method depends on the
   split (qwen1.5b and qwen3b choose mean_token_entropy on most splits, not the seed-0 pick). More calibration
   questions (TriviaQA-1000) would let the selector separate them.
3. The quality guard matters for weak access levels: with `text_only` access on qwen0.5b, verbalized confidence
   (AUROC interval [0.488, 0.710]) would otherwise be chosen because it is tied and cheap; on MMLU, qwen0.5b and
   qwen1.5b get no pick at all.
4. Calibration makes the score usable as a confidence: zero-shot p(True) on 3B is overconfident (ECE 0.219) and
   calibration halves that (0.103).
5. Failed questions are ranked most uncertain (`common.evaluate.ranking_uncertainty`), as in the summary tables;
   methods that failed on more than 5 % of the questions are excluded (only p_true_empirical on 7B, 6 %).
