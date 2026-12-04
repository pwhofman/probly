# Semantic uncertainty methods

The semantic methods ask a model the same question several times and measure
how much the sampled answers **agree in meaning**. If the model knows the answer,
the samples say the same thing ("Paris", "It is Paris", "Paris, France"). If it
is guessing, they spread out ("Paris", "Lyon", "Marseille"). Every score below is
an **uncertainty**: higher means the samples agree less.

Two answers agree in meaning when an NLI model (the benchmark's setup,
`microsoft/deberta-large-mnli` by default, see `common.nli_matrix.nli_settings`)
finds that neither contradicts the other. The NLI model is run **once per
question** on all pairs of answers (one shared matrix), and every score reads
that matrix, so asking for all seven scores costs the same as asking for one.

## Quick start (laptop CPU)

Run from `experiments/llm-probly`:

```bash
uv run python -m scripts.semantic_demo
```

This is the whole script. It samples 10 answers from SmolLM2-135M and scores them:

```python
import logging

from common.generation import generate_answers, stop_at_newline_config
from common.semantic_scores import semantic_scores
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

logging.basicConfig(format="%(message)s")
logging.getLogger("common.semantic_scores").setLevel(logging.INFO)  # progress messages of the helper only
torch.manual_seed(0)

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = PreTrainedTokenizerFast.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

question = "What is the capital of France?"
prompt = f"Answer the following question with as few words as possible.\nQuestion: {question}"
samples = generate_answers(
    model,
    tok,
    prompt,
    num_return_sequences=10,
    do_sample=True,
    temperature=0.7,
    max_new_tokens=32,
    generation_config=stop_at_newline_config(model, tok),
)
samples = [s for s in samples if s["text"]]  # tiny models sometimes return an empty answer

scores = semantic_scores(
    [s["text"] for s in samples],
    sample_log_likelihoods=[s["ll_mean"] for s in samples],
)
print("samples: ", [s["text"] for s in samples])
print("clusters:", scores["clusters"])
for name in ("semantic_entropy", "discrete_semantic_entropy", "num_semantic_sets", "eig_val_laplacian"):
    print(f"{name:>26}: {scores[name]:.3f}")
```

The first run downloads SmolLM2-135M-Instruct (~270 MB) and the NLI model (~1.6 GB).
Output of a run on a MacBook (Apple silicon) with both models already downloaded
(SmolLM on the CPU, the NLI model on the GPU if there is one):

```text
loading the NLI model microsoft/deberta-large-mnli (first call only)
NLI model ready in 2.6 s
scored 1/1 questions (0.51 s per question, about 0 s left)
samples:  ['The capital of France is Paris.', 'The capital of France is Paris.', ...]
clusters: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
          semantic_entropy: 0.000
 discrete_semantic_entropy: 0.000
         num_semantic_sets: 1.000
         eig_val_laplacian: 1.290
```

All 10 answers fall into one cluster, so the cluster-based scores are 0 (or 1 for the
cluster count). `eig_val_laplacian` is a bit above 1 because the NLI model gives
paraphrases ("Paris." vs "Paris, a city known for ...") an entailment probability
below 1: the graph scores see *how strongly* the answers agree, not only whether.

If you load the NLI model yourself, transformers may print a long red traceback ending in
`KeyError: 'event_id'` while it loads. It is a background attempt to convert the model file to
safetensors and does not affect the scores; the helper switches it off
(`DISABLE_SAFETENSORS_CONVERSION=1`), so you can also set that variable yourself.

Already have answers from another model or an API? Skip the generation:

```python
from common.semantic_scores import semantic_scores

scores = semantic_scores(["Paris", "Paris", "It is Paris.", "Lyon"])
scores["num_semantic_sets"]  # e.g. 2.0 if the NLI model groups {Paris, Paris, It is Paris.} and {Lyon}
scores["semantic_entropy"]  # nan: needs sample_log_likelihoods
```

Short answers like "1969" or "Lyon" can be hard to compare without the question. With
`use_question=True` the question is put in front of every answer before NLI (the benchmark's
`nli_use_question` setting; by default the helper follows that setting, which is off):

```python
scores = semantic_scores(["1969", "In 1969.", "1972"], question="When did Apollo 11 land?", use_question=True)
```

In the NLI setup study (`docs/methods.md`) this did not change the AUROC clearly and doubled the NLI time, so it is off by default.
`semantic_scores_many` takes `question` in each item and the same `use_question` argument.

## The scores

| Score | Idea | All samples agree | Needs |
|---|---|---|---|
| `semantic_entropy` | Entropy of the meaning clusters, each weighted by how likely the model found its samples (Kuhn et al., 2023) | 0 | sample log-likelihoods (`logprobs` access) |
| `discrete_semantic_entropy` | Same, every sample counts equally | 0 | text only |
| `lexical_similarity` | Minus the mean word overlap (ROUGE-L) between samples; no NLI | -1 | text only |
| `num_semantic_sets` | Number of meaning clusters (Lin et al., 2024) | 1 | text only |
| `eig_val_laplacian` | Continuous cluster count from the eigenvalues of the samples' similarity graph | 1 | text only |
| `deg_mat` | 1 minus how strongly, on average, each sample agrees with the others | 0 | text only |
| `eccentricity` | How far the samples lie from their centre in the graph's spectral embedding | 0 | text only |

`scores["clusters"]` gives the cluster of every sample, e.g. `[0, 0, 0, 1]`.

Which one to use? On TriviaQA (200 questions, Qwen2.5 0.5B and 1.5B) semantic entropy,
discrete SE, `eig_val_laplacian` and `deg_mat` are statistically tied (AUROC 0.74-0.79);
`eig_val_laplacian` had the best PRR on both models. `num_semantic_sets` is a whole
number, so many questions tie. Without log-likelihoods (an API without `logprobs`), use
`discrete_semantic_entropy` or `eig_val_laplacian`. Full numbers: `results/*/triviaqa_200/summary.md`.

## Many questions

`semantic_scores_many` scores a list of questions; the NLI pairs of 16 questions
share model batches, and progress is logged:

```python
from common.semantic_scores import semantic_scores_many

items = [
    {"samples": ["Paris", "Paris", "Lyon"], "sample_log_likelihoods": [-0.1, -0.2, -1.5]},
    {"samples": ["1969", "1969", "1969"]},  # no log-likelihoods: semantic_entropy is nan
]
results = semantic_scores_many(items)
```

Example log (times differ by machine):

```text
loading the NLI model microsoft/deberta-large-mnli (first call only)
NLI model ready in 3.2 s
scored 2/2 questions (0.41 s per question, about 0 s left)
```

## Cheaper: the embedding backend

Instead of the NLI model, the answers can be compared with sentence embeddings
(`sentence-transformers/all-mpnet-base-v2`, cosine similarity above 0.9 counts as the
same meaning). It is about 11-33x faster than the deberta-large NLI model (measured on
20 questions; 26-33x in the first measurement, 11-20x when re-measured on a MacBook Air, so
the factor depends on the machine). On TriviaQA its AUROC was on par with NLI on Qwen 0.5B, where the threshold
was chosen (SE 0.745 vs 0.744), and about 0.03 lower on the held-out Qwen 1.5B (SE 0.744 vs
0.776, EigVal 0.759 vs 0.784) (`results/*/triviaqa_200/analysis/embedding_backend.md`). The clusterer is
`probly.representer.semantic_clustering.huggingface.HFEmbeddingSemanticClusterer`,
a drop-in for the NLI clusterer:

```python
from common.semantic_scores import semantic_scores

from probly.representer.semantic_clustering.huggingface import HFEmbeddingSemanticClusterer

scores = semantic_scores(samples, clusterer=HFEmbeddingSemanticClusterer.from_model_name())
```

In the benchmark, one argument switches SE, discrete SE and the graph measures
(results go to `results/<model>/<dataset>_<n>_embedding/`, next to the NLI ones):

```bash
uv run python -m cli run --config configs/qwen0.5b_triviaqa_200.yaml --semantic-backend embedding
```

The backend is part of the NLI settings (`NliSettings(backend="embedding", threshold=0.9)`,
also settable with `set_nli_settings(backend=...)`). It goes into the setup's tag and into every
matrix fingerprint, so embedding matrices get their own cache file
(`data/<model>/<dataset>_<n>.nli.embedding-all-mpnet-base-v2@0.9.npz`) and can never be read
as NLI matrices, or the other way round.

## Why uncertain? Decomposed semantic entropy

`decomposed_semantic_entropy` (Hou et al., 2024) asks *why* the answers disagree.
The model rephrases the question 3 times and answers each rephrasing 5 times; all 15
answers are clustered together and the entropy splits into

- **aleatoric**: the answers change with the reading of the question, so the question
  is ambiguous ("Who won the World Cup?" without a year);
- **epistemic**: the answers disagree even for one reading, so the model does not know.

total = aleatoric + epistemic. It costs about 20 generation passes per question, so a
normal benchmark run skips it (opt-in in the registry). Run it on 50 questions:

```bash
uv run python -m scripts.decomposed_example --model qwen0.5b --questions 50
```

or on a whole run with `--methods decomposed_semantic_entropy`. The record has
`aleatoric`, `epistemic` and the clarifications, answers and clusters per question.
Results: `results/qwen0.5b/triviaqa_200/analysis/decomposed_se.md`.
On the first 50 TriviaQA questions of Qwen 0.5B (8 answered correctly) the AUROC was 0.71 for
the total, 0.72 for the epistemic and 0.57 for the aleatoric part, against 0.86 for plain
semantic entropy on the same questions. With only 8 correct answers these numbers move by
several points between runs (an earlier run with deberta-base gave 0.76 for the total), so the
split is for explaining *why* an answer is uncertain, not a better error detector.

## How many samples?

10 samples are the benchmark default. With 5 the AUROC of semantic entropy drops by
about 0.01-0.02, with 2-3 clearly more (see `results/*/triviaqa_200/analysis/sample_count.md`).

## Errors

Inputs are checked before the NLI model is loaded, and the message says how to fix them:

| Message starts with | Fix |
|---|---|
| `samples must be a list of answers, got one string` | pass `["answer 1", "answer 2", ...]` |
| `need at least 2 sampled answers` | sample the model several times (`do_sample=True`) |
| `sample 3 is empty` | drop empty answers or allow more new tokens |
| `sample 1 is int, not text` | decode the generated tokens first |
| `got 10 samples but 9 log-likelihoods` | one log-likelihood per sample, same order |
| `log-likelihood 2 is nan` | use finite numbers, e.g. the mean token log-prob |
| `question 4: ...` (`semantic_scores_many`) | the same checks, with the question's position |

All of them are `SemanticInputError`, a `ValueError`.

## Limits

- The NLI model compares the answers without the question. Very short answers
  ("1969" vs "1970") are judged as text only; adding the question was tested in the NLI setup study.
- The clusters come from probly's greedy clusterer: a sample joins the first
  cluster whose first member it does not contradict (and is not neutral to in
  both directions).
- The graph scores follow LM-Polygraph's NLI versions with two documented
  differences (see `common/graph_measures.py`).

## Validation spec (draft)

Status: draft for the 6-day plan (Person C). Checks marked **Day 2** are implemented in
`common/semantic_checks.py` and run when a semantic model is loaded; the two problems found
below are fixed, with tests in `tests/test_semantic_validation.py`.

### Method check against the references

Every formula was compared with its reference and recomputed by hand on a small example
(3 samples; samples 1 and 2 agree, sample 3 differs; log-likelihoods -1, -1, -3).

| Method | Reference | Result | Hand check |
|---|---|---|---|
| `semantic_entropy` | Farquhar et al. 2024, Kuhn et al. 2023 | matches: cluster mass = sum of the sample likelihoods, normalized; entropy over clusters | 0.236165 (code and by hand) |
| `discrete_semantic_entropy` | Farquhar et al. 2024 (discrete variant) | matches: every sample counts equally | 0.636514 = H(2/3, 1/3) |
| clustering | probly `HFGreedySemanticClusterer` | as documented under Limits: no contradiction in either direction and not neutral in both; compared with the first member of each cluster only | - |
| `eig_val_laplacian` | Lin et al. 2024, LM-Polygraph `EigValLaplacian` | matches | two separate groups give 2.0 |
| `deg_mat` | Lin et al. 2024, LM-Polygraph `DegMat` | matches | same graph: 1 - 5/9 = 0.4444 |
| `eccentricity` | Lin et al. 2024, LM-Polygraph `Eccentricity` | matches | all samples agree gives 0.0 |
| `num_semantic_sets` | Lin et al. 2024 | counts probly's clusters (documented difference) | - |
| `cocoa_msp`, `cocoa_p_true` | Vashurin et al. 2025 | matches: u(greedy) x (1 - mean similarity of greedy to samples); NLI entailment instead of a cross-encoder (documented) | - |

No method computes a wrong formula. The two problems were in the inputs (below).

### Problems found (fixed)

1. **Embedding similarity scale.** Under the embedding backend the matrix holds
   `s / (s + threshold)` (`cosine_to_nli_probabilities`), at most about 0.53 for two different
   texts, but exactly 1.0 for two identical texts (`expand_unique_nli`). The graph measures and
   CoCoA read the entailment entry as a similarity, so a near-identical paraphrase (cosine 0.99,
   value 0.524) looks almost as far away as an unrelated answer (cosine 0.5, value 0.357).
   **Fix:** `common.nli_matrix.agreement` recovers the cosine `s = t * e / (1 - e)` from the stored
   value (identical texts keep 1), so the graph measures and CoCoA read the cosine under embeddings
   and the entailment probability under NLI. The cache files do not change. On the six embedding
   runs the TriviaQA AUROC of `deg_mat`, `eig_val_laplacian` and `eccentricity` moved by -0.020 to
   +0.024 (mostly up by 0.01-0.02; e.g. `deg_mat` on qwen1.5b/triviaqa_1000 0.759 -> 0.775).
2. **Rows without likelihoods.** On a text-only row (`samples_ll_mean: None`) both
   `semantic_entropy` and `discrete_semantic_entropy` are failed, because both go through
  `se_and_dse`. SE failing is correct (it needs the likelihoods; in a benchmark record it must
   be `failed`, never NaN; the `semantic_scores` helper above still returns NaN).
   Discrete SE only counts clusters and must work.
   **Fix:** `compute_se` and `compute_dse` in `methods/_se_common.py` are separate; SE is failed
   when the likelihoods are missing, too few or not finite (NaN gave a NaN score before), and
   discrete SE never reads them.

### Probe pairs (any NLI model, Day 2)

Run once when a semantic model is loaded, before any matrix is built. A model that fails a probe
is rejected with a message naming the probe. A run that finds every matrix in its cache file does
not load the model, so the probes do not run there; every cached matrix still goes through the
matrix invariants below (all 6405 matrices in the repo's cache files pass them, checked once on
2026-12-04).

| Probe | Pair | Expected |
|---|---|---|
| label mapping | the model's `id2label` | contradiction, neutral and entailment each found exactly once |
| identical | "The capital of France is Paris." / the same text | entailment in both directions |
| paraphrase | "Paris" / "The capital is Paris." | not contradiction in either direction |
| contradiction | "The capital of France is Paris." / "The capital of France is Lyon." | contradiction in at least one direction |

A model with permuted labels fails the identical probe (entailment would be read as another label).

### Matrix invariants (every question matrix, Day 2)

- Shape `(K+1, K+1, 3)`, greedy answer at index 0, last axis in `NLI_LABELS` order
  (contradiction, neutral, entailment).
- Off-diagonal entries are probabilities: finite, in [0, 1], each triple sums to 1 (tolerance 1e-4).
- The diagonal is ignored (NaN allowed).
- Two identical texts are entailment `[0, 0, 1]` in both directions.

### Embedding invariants (embedding backend, Day 2)

- Every embedding is finite and has unit length (tolerance 1e-4); a non-normalized embedder is rejected.
  The clusterer normalizes again, so today's cosines would not change; the check makes sure the
  embedder is configured like the validated one (`normalize_embeddings=True`, as in
  `HFEmbeddingSemanticClusterer.from_model_name`), so code that reads its vectors directly gets
  cosines from dot products, and the threshold 0.9 keeps its meaning.
- Cosine of identical texts is 1; all cosines lie in [-1, 1].
- Two texts are in the same cluster exactly when their cosine is above the threshold.
- The similarity read by the graph measures and CoCoA is the cosine (identical = 1); under both
  backends it falls from identical over paraphrase to unrelated.

### Clustering and score invariants

- Cluster ids are `0, 1, ...` in order of first appearance; identical texts share a cluster.
- `num_semantic_sets` = number of distinct ids, in [1, K].
- `semantic_entropy` and `discrete_semantic_entropy` lie in [0, log K] and are 0 exactly when
  there is one cluster.
- Similarity matrix `W` of the graph measures: symmetric, in [0, 1], diagonal 1.
- `eig_val_laplacian` in [1, K], exactly c for c disconnected groups of fully agreeing samples;
  `deg_mat` in [0, 1), 0 when all similarities are 1; `eccentricity` 0 when all samples agree.
- CoCoA inconsistency in [0, 1].
- Failure semantics (benchmark records): a method that cannot be computed on a row marks it `failed`; it never
  returns NaN or infinity.
