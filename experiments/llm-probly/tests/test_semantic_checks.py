"""Tests for the semantic model checks (``common/semantic_checks.py``).

Fake models stand in for real ones, so nothing is downloaded: a rule-based NLI clusterer (also
with permuted or unnamed labels) and fixed embedding vectors (also not normalized).
"""

from __future__ import annotations

from types import SimpleNamespace

from common.nli_matrix import nli_settings, set_nli_settings
from common.semantic_checks import (
    EMBEDDING_PROBES,
    SENTENCE,
    SemanticModelError,
    check_embedder,
    check_label_mapping,
    check_matrix,
    check_nli_probes,
    check_semantic_model,
)
from methods import _se_common
import pytest
import torch

from probly.representer.embedder.huggingface import HFTextEmbedder
from probly.representer.semantic_clustering.huggingface import HFEmbeddingSemanticClusterer

NAMED = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
CONTRADICTION, NEUTRAL, ENTAILMENT = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def rule_nli(a: str, b: str) -> list[float]:
    """Tiny NLI 'model': same text entails, Paris vs Lyon contradicts, everything else is neutral."""
    if a == b:
        return ENTAILMENT
    if ("Lyon" in a) != ("Lyon" in b):
        return CONTRADICTION
    return NEUTRAL


class FakeNliClusterer:
    """Stand-in for ``HFGreedySemanticClusterer``: ``model.config.id2label`` and ``pairwise_nli``."""

    def __init__(self, id2label: dict[int, str] | None = None, *, permute: bool = False) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=id2label or NAMED), to=lambda _device: None)
        self.permute = permute

    def pairwise_nli(self, texts: list[str], *, deduplicate: bool = True) -> torch.Tensor:
        matrix = torch.tensor([[rule_nli(a, b) for b in texts] for a in texts])
        return matrix.flip(-1) if self.permute else matrix  # permuted: entailment read as contradiction


def embedding_clusterer(vectors: dict[str, list[float]]) -> HFEmbeddingSemanticClusterer:
    class Model:
        def encode(self, sentences: list[str], **kwargs: object) -> torch.Tensor:
            return torch.tensor([vectors[s] for s in sentences], dtype=torch.float32)

    return HFEmbeddingSemanticClusterer(HFTextEmbedder(Model()), threshold=0.9)


GOOD_VECTORS = {
    SENTENCE: [1.0, 0.0],
    EMBEDDING_PROBES["paraphrase"][1]: [0.95, 0.3122499],
    EMBEDDING_PROBES["unrelated"][1]: [0.0, 1.0],
}


def test_a_correct_nli_model_passes():
    check_semantic_model(FakeNliClusterer())


def test_permuted_labels_are_rejected_by_the_probes():
    with pytest.raises(SemanticModelError, match="identical"):
        check_nli_probes(FakeNliClusterer(permute=True))


@pytest.mark.parametrize(
    "id2label",
    [
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},  # names missing: the order would be a guess
        {0: "entailment", 1: "neutral", 2: "entailment"},  # contradiction missing, entailment twice
    ],
)
def test_label_names_must_cover_each_label_once(id2label):
    with pytest.raises(SemanticModelError, match="label mapping"):
        check_label_mapping(FakeNliClusterer(id2label).model)


def test_label_names_in_any_order_and_case_are_accepted():
    check_label_mapping(FakeNliClusterer({0: "entailment", 1: "Neutral", 2: "CONTRADICTION"}).model)


def test_a_normalized_embedder_passes():
    check_semantic_model(embedding_clusterer(GOOD_VECTORS))


def test_a_non_normalized_embedder_is_rejected():
    doubled = {text: [2 * x for x in vector] for text, vector in GOOD_VECTORS.items()}
    with pytest.raises(SemanticModelError, match="unit-length"):
        check_embedder(embedding_clusterer(doubled))


def test_an_embedder_that_ranks_unrelated_text_closer_is_rejected():
    swapped = {**GOOD_VECTORS, EMBEDDING_PROBES["unrelated"][1]: [0.99, 0.1410674]}
    with pytest.raises(SemanticModelError, match="paraphrase"):
        check_embedder(embedding_clusterer(swapped))


def test_matrix_check_accepts_probabilities_and_ignores_the_diagonal():
    matrix = torch.tensor([[ENTAILMENT, NEUTRAL], [CONTRADICTION, ENTAILMENT]])
    matrix[0, 0] = float("nan")
    check_matrix(matrix)


@pytest.mark.parametrize(
    ("entry", "match"),
    [([0.5, 0.5, 0.5], "sum to 1"), ([float("nan"), 0.5, 0.5], "finite"), ([1.5, -0.5, 0.0], r"\[0, 1\]")],
)
def test_matrix_check_rejects_bad_entries(entry, match):
    matrix = torch.tensor([[ENTAILMENT, entry], [NEUTRAL, ENTAILMENT]])
    with pytest.raises(SemanticModelError, match=match):
        check_matrix(matrix)


def test_matrix_check_rejects_a_wrong_shape():
    with pytest.raises(SemanticModelError, match="shape"):
        check_matrix(torch.zeros(3, 3, 2))


def test_embedding_matrices_pass_the_matrix_check():
    clusterer = embedding_clusterer(GOOD_VECTORS)
    check_matrix(clusterer.pairwise_nli([SENTENCE, SENTENCE, *(b for _, b in EMBEDDING_PROBES.values())]))


@pytest.fixture
def loader(monkeypatch):
    """Let get_clusterer load the fake NLI clusterer given to the returned function; settings restored afterwards."""
    monkeypatch.setattr(_se_common, "_clusterers", {})
    old = nli_settings()
    set_nli_settings("fake/nli-model", backend="nli")

    def use(clusterer: FakeNliClusterer) -> None:
        monkeypatch.setattr(
            _se_common.HFGreedySemanticClusterer, "from_model_name", classmethod(lambda _cls, _name: clusterer)
        )

    yield use
    set_nli_settings(old.model, use_question=old.use_question, backend=old.backend, threshold=old.threshold)


def test_the_pipeline_checks_a_model_when_it_loads(loader):
    loader(FakeNliClusterer())
    assert isinstance(_se_common.get_clusterer(), FakeNliClusterer)


def test_the_pipeline_rejects_a_model_with_permuted_labels_and_does_not_keep_it(loader):
    loader(FakeNliClusterer(permute=True))
    with pytest.raises(SemanticModelError, match="fake/nli-model failed identical"):
        _se_common.get_clusterer()
    assert "fake/nli-model" not in _se_common._clusterers  # noqa: SLF001


def test_cached_matrices_are_checked_too(monkeypatch, tmp_path):
    """A broken matrix read from the cache file is rejected like a computed one."""
    row = {"id": 0, "model": "fake", "question": "q", "greedy_answer": "a", "samples": ["a", "b"]}
    key = _se_common.matrix_key(row)
    broken = torch.full((3, 3, 3), 0.5)  # triples sum to 1.5
    monkeypatch.setattr(_se_common, "_matrices", {})
    monkeypatch.setattr(_se_common, "nli_cache_file", lambda: tmp_path / "x.npz")
    monkeypatch.setattr(_se_common, "_disk_entries", lambda _path: {0: (key, broken)})
    monkeypatch.setattr(_se_common, "cached_nli_seconds", lambda _path: 0.0)
    with pytest.raises(SemanticModelError, match="sum to 1"):
        _se_common.prepare_matrices([row])
