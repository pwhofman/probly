"""Failing tests for two known problems of the semantic methods (Day 1 of the validation work).

Both are marked ``xfail(strict=True)``: they are expected to fail until the fix lands. When a fix
makes one pass, pytest reports it as an error (XPASS strict), so the marker has to be removed in the
same PR as the fix. The validation spec is in ``docs/semantic_methods.md``.
"""

from __future__ import annotations

import math

from common.graph_measures import similarity_matrix
from common.hybrid import greedy_similarities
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

    def encode(self, sentences: list[str], **kwargs: object) -> torch.Tensor:  # noqa: ARG002
        return torch.tensor([VECTORS[s] for s in sentences], dtype=torch.float32)


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors."""
    va, vb = torch.tensor(a), torch.tensor(b)
    return float(va @ vb / (va.norm() * vb.norm()))


@pytest.mark.xfail(strict=True, reason="embedding similarity scale (fix on Day 3, Person C PR 2)")
def test_embedding_similarity_is_the_cosine_for_graph_measures_and_cocoa():
    """Under the embedding backend, the similarity the graph measures and CoCoA read is the cosine.

    Today the matrix holds s / (s + threshold) for two different texts (at most about 0.53) but 1.0
    for two identical texts, so a near-identical paraphrase looks almost as far away as an unrelated
    answer. Expected: identical texts 1.0, every other pair its cosine similarity.
    """
    clusterer = HFEmbeddingSemanticClusterer(HFTextEmbedder(FakeEmbeddingModel()), threshold=0.9)
    greedy, samples = "Paris", ["Paris", "Paris", "It is Paris.", "Lyon"]
    matrix = clusterer.pairwise_nli([greedy, *samples])

    similarity = similarity_matrix(matrix)  # what eig_val_laplacian, deg_mat and eccentricity read
    assert similarity[0, 1] == pytest.approx(1.0)  # "Paris" vs "Paris"
    assert similarity[0, 2] == pytest.approx(cosine(PARIS, PARAPHRASE), abs=1e-3)  # 0.95
    assert similarity[0, 3] == pytest.approx(cosine(PARIS, LYON), abs=1e-3)  # 0.0

    to_greedy = greedy_similarities(matrix)  # what cocoa_msp and cocoa_p_true read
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


@pytest.mark.xfail(strict=True, reason="discrete SE shares se_and_dse and fails without likelihoods (fix on Day 3)")
def test_discrete_semantic_entropy_works_without_likelihoods(two_cluster_row):
    """Discrete SE only counts the clusters, so it is a text-only method and must work without likelihoods."""
    record = _se_common.score_rows([two_cluster_row], "discrete_semantic_entropy", which=1)
    assert record["failed"] == [False]
    expected = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))  # clusters of size 2 and 1
    assert record["uncertainty"][0] == pytest.approx(expected)