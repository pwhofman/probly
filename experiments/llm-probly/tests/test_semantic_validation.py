"""Tests for two problems of the semantic methods found in the validation (``docs/semantic_methods.md``).

1. Under the embedding backend the graph measures and CoCoA read the cosine similarity (identical
   texts 1), not the stored ``s / (s + threshold)``.
2. Semantic entropy needs likelihoods and fails without them; discrete SE does not and still works.

Both were first added as failing tests and are fixed now.
"""

from __future__ import annotations

import math

from common.graph_measures import similarity_matrix
from common.hybrid import greedy_similarities
from common.nli_matrix import NliSettings
from methods import _se_common
import pytest
import torch

from probly.representer.embedder.huggingface import HFTextEmbedder
from probly.representer.semantic_clustering.huggingface import HFEmbeddingSemanticClusterer

PARIS = [1.0, 0.0]
PARAPHRASE = [0.95, 0.312]  # cosine with PARIS: 0.95
LYON = [0.0, 1.0]  # cosine with PARIS: 0.0
VECTORS = {"Paris": PARIS, "It is Paris.": PARAPHRASE, "Lyon": LYON}


class FakeEmbeddingModel:
    """Sentence-transformer stand-in that looks up fixed vectors, so no model is downloaded."""

    def encode(self, sentences: list[str], **kwargs: object) -> torch.Tensor:
        return torch.tensor([VECTORS[s] for s in sentences], dtype=torch.float32)


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors."""
    va, vb = torch.tensor(a), torch.tensor(b)
    return float(va @ vb / (va.norm() * vb.norm()))


EMBEDDING = NliSettings(backend="embedding", threshold=0.9)


def test_embedding_similarity_is_the_cosine_for_graph_measures_and_cocoa():
    """Under the embedding backend, the similarity the graph measures and CoCoA read is the cosine.

    The matrix holds s / (s + threshold) for two different texts (at most about 0.53) but 1.0 for two
    identical texts; read directly, a near-identical paraphrase looked almost as far away as an
    unrelated answer. Expected: identical texts 1.0, every other pair its cosine similarity.
    """
    clusterer = HFEmbeddingSemanticClusterer(HFTextEmbedder(FakeEmbeddingModel()), threshold=0.9)
    greedy, samples = "Paris", ["Paris", "Paris", "It is Paris.", "Lyon"]
    matrix = clusterer.pairwise_nli([greedy, *samples])

    similarity = similarity_matrix(matrix, settings=EMBEDDING)  # what eig_val_laplacian, deg_mat and eccentricity read
    assert similarity[0, 1] == pytest.approx(1.0)  # "Paris" vs "Paris"
    assert similarity[0, 2] == pytest.approx(cosine(PARIS, PARAPHRASE), abs=1e-3)  # 0.95
    assert similarity[0, 3] == pytest.approx(cosine(PARIS, LYON), abs=1e-3)  # 0.0

    to_greedy = greedy_similarities(matrix, EMBEDDING)  # what cocoa_msp and cocoa_p_true read
    assert to_greedy[2] == pytest.approx(cosine(PARIS, PARAPHRASE), abs=1e-3)


@pytest.fixture
def two_cluster_row(monkeypatch):
    """A text-only row (no likelihoods) whose matrix is put in memory: samples 1 and 2 agree, 3 differs."""
    monkeypatch.setattr(_se_common, "_matrices", {})
    monkeypatch.setattr(_se_common, "_nli_seconds", {})
    row = {
        "id": 0,
        "model": "fake",
        "question": "Capital of France?",
        "greedy_answer": "Paris",
        "samples": ["Paris", "It is Paris.", "Lyon"],
        "samples_ll_mean": None,  # how text-only caches store missing likelihoods
    }
    matrix = torch.zeros(4, 4, 3)
    matrix[..., 0] = 1.0  # contradiction everywhere ...
    for i in (1, 2):
        for j in (1, 2):
            matrix[i, j] = torch.tensor([0.0, 0.0, 1.0])  # ... except between samples 1 and 2
    key = _se_common.matrix_key(row)
    _se_common._matrices[key] = matrix  # noqa: SLF001
    _se_common._nli_seconds[key] = 0.0  # noqa: SLF001
    return row


def test_semantic_entropy_fails_without_likelihoods(two_cluster_row):
    """SE weights the clusters by likelihood, so a row without likelihoods is failed, not NaN."""
    record = _se_common.score_rows([two_cluster_row], "semantic_entropy", which=0)
    assert record["failed"] == [True]


def test_discrete_semantic_entropy_works_without_likelihoods(two_cluster_row):
    """Discrete SE only counts the clusters, so it is a text-only method and must work without likelihoods."""
    record = _se_common.score_rows([two_cluster_row], "discrete_semantic_entropy", which=1)
    assert record["failed"] == [False]
    expected = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))  # clusters of size 2 and 1
    assert record["uncertainty"][0] == pytest.approx(expected)


@pytest.mark.parametrize("likelihoods", [[float("nan")] * 3, [-0.1, None, -0.3], [-0.1, -0.2]])
def test_semantic_entropy_fails_on_unusable_likelihoods(two_cluster_row, likelihoods):
    """NaN, missing or too few likelihoods make SE failed, never NaN; discrete SE is unaffected."""
    row = {**two_cluster_row, "samples_ll_mean": likelihoods}  # same matrix: the key ignores likelihoods
    se = _se_common.score_rows([row], "semantic_entropy", which=0)
    dse = _se_common.score_rows([row], "discrete_semantic_entropy", which=1)
    assert se["failed"] == [True]
    assert dse["failed"] == [False]


def nli_fake_matrix(texts: list[str]) -> torch.Tensor:
    """NLI matrix of a fake model: identical 1, paraphrase 0.8, unrelated 0.05 entailment."""
    entail = {("Paris", "Paris"): 1.0, ("Paris", "It is Paris."): 0.8, ("It is Paris.", "Paris"): 0.8}
    matrix = torch.zeros(len(texts), len(texts), 3)
    for i, a in enumerate(texts):
        for j, b in enumerate(texts):
            e = entail.get((a, b), 0.05)
            matrix[i, j] = torch.tensor([1.0 - e, 0.0, e])
    return matrix


@pytest.mark.parametrize("backend", ["nli", "embedding"])
def test_similarity_falls_from_identical_over_paraphrase_to_unrelated(backend):
    """Under both backends: identical > paraphrase > unrelated, for the graph measures and for CoCoA."""
    texts = ["Paris", "Paris", "Paris", "It is Paris.", "Lyon"]  # greedy, then 4 samples
    if backend == "embedding":
        clusterer = HFEmbeddingSemanticClusterer(HFTextEmbedder(FakeEmbeddingModel()), threshold=0.9)
        matrix, settings = clusterer.pairwise_nli(texts), EMBEDDING
    else:
        matrix, settings = nli_fake_matrix(texts), NliSettings()
    graph = similarity_matrix(matrix, settings=settings)  # samples: Paris, Paris, It is Paris., Lyon
    assert graph[0, 1] > graph[0, 2] > graph[0, 3]
    cocoa = greedy_similarities(matrix, settings)
    assert cocoa[1] > cocoa[2] > cocoa[3]
    assert cocoa[1] == pytest.approx(1.0)


def test_reading_a_matrix_without_its_semantic_setup_is_an_error():
    """The backend is never taken from a global default, so an embedding matrix cannot be read as NLI."""
    matrix = nli_fake_matrix(["Paris", "Paris", "Lyon"])
    with pytest.raises(TypeError):
        similarity_matrix(matrix)  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        greedy_similarities(matrix)  # ty: ignore[missing-argument]
