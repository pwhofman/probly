# Support levels

Every method-model pair gets a **support level** from 0 to 3. A level is a claim
("this method works on this model"), so it is reached only through automated
checks in `common/support.py`, and the README and the report never state more
than the level the checks prove.

    uv run python -m cli support                                  # matrix for triviaqa_200
    uv run python -m cli support --run mmlu_200                   # another run
    uv run python -m cli support --explain qwen0.5b:p_true_empirical  # every check of one pair
    uv run python -m cli support --readme                         # rewrite the README's generated claim

`python -m cli report` adds the same matrix as a section.

## Levels

| level | name | the checks |
|---|---|---|
| 0 | not run | no result file (or the file breaks CONTRACT.md) |
| 1 | runs | at least 20 questions; at most 5 % failed; finite values (CONTRACT.md); the generation cache has meta version 3 |
| 2 | validated | level 1 + the method's correctness checks on that model (below) |
| 3 | benchmarked | level 2 + at least 200 questions, checked labels, and a row in the run's `summary.md` (bootstrap intervals) |

Correctness checks of level 2 (section 4.5 of the 6-day plan):

| methods | check | source |
|---|---|---|
| `p_true_zeroshot`, `p_true_brainstorm`, `cocoa_p_true` | mean coverage P(A)+P(B) >= 0.9 | the result file |
| same | sanity AUROC > 0.8 (`common/sanity.py`) | `results/sanity/<method>_<model>.json` or a record |
| `p_true_empirical`, `verbalized_2s` | parse rate >= 0.95 | the result file (`parsed_fraction`, else 1 - failed share) |
| every method that uses the semantic model | the probe checks of the semantic model the record names in `"nli"` (`semantic_probe:<tag>`) | the shared record file |
| every method that reads token log-probs or the full distribution | raw and teacher-forced log-probs agree within 1e-4 (`logprob_agreement`) | a record |
| a method with none of these (`lexical_similarity`, `dummy_random`) | none defined yet | stays pending |

Labels: MMLU labels are exact (the answer letter). TriviaQA labels need a hand check
recorded as `label_check:triviaqa` for that model.

## Pass, fail, pending

Every check ends as `pass`, `fail` or `pending`. **Pending** means the check cannot be
made yet: it is not implemented (meta version 3 comes with the model backend) or
nobody has recorded it. Pending is not a failure, and it is not a pass:

- the **level** is the highest level whose checks all pass;
- the **ceiling** (in brackets in the matrix) is the level the pair reaches once the
  pending checks pass; a failed check caps it.

So `0 (3)` reads "a full benchmark run exists, validation pending", and `0 (1)` reads
"a check of level 2 failed". Only the first number is claimed. When meta version 3
exists, an older cache turns its pending check into a failure ("rescore the cache").

## Recording a check

Checks that need a model run write their outcome into `results/validation/<model>.json`. The
probe checks of a semantic model do not depend on the LLM, so they go into one shared file,
`results/validation/semantic_models.json`, keyed by the semantic tag that score records store
in `"nli"` (`deberta-large`, `embedding-all-mpnet-base-v2@0.9`, ...):

```python
from common.support import record_check, record_semantic_probe

record_check("qwen0.5b", "logprob_agreement", passed=True, value=3e-5, source="scripts/rescore_cache.py")
record_check("qwen0.5b", "label_check:triviaqa", passed=True, value=0.025, source="docs/data_and_labelling.md")
record_semantic_probe("deberta-large", passed=True, source="common/semantic_checks.py")
```

Each file holds `{"model": ..., "checks": {name: {"passed", "value", "source", "date"}}}`; a
later record with the same name replaces the earlier one. A recorded `sanity_auroc:<method>`
wins over the file in `results/sanity/`.

## Today (3 Dec, TriviaQA-200)

95 pairs have a result (19 methods x 5 models; `decomposed_semantic_entropy` is opt-in and
never ran). None is proved at level 1 yet, because meta version 3 does not exist. Three pairs
already have a failed check: `p_true_empirical` on qwen0.5b and smollm2-1.7b (parse rate
0.933 and 0.948, needs 0.95) and on qwen7b (6.5 % failed questions).
