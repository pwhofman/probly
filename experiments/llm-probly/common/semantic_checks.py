"""Checks that a semantic model (NLI or sentence embeddings) can be trusted by the semantic methods.

The semantic methods read one matrix per question: for every ordered pair of answers the
probabilities of contradiction, neutral and entailment (``NLI_LABELS`` order). Any Hugging Face
NLI model or sentence-transformers model can build it, but a wrong model gives wrong scores
without any error: an NLI model whose labels come in another order makes every answer
"contradict" every other one, and an embedder that does not return unit vectors breaks the
cosine scale. These checks catch such models before any matrix is built.

The rules are in ``docs/semantic_methods.md`` (section "Validation spec"):

- :func:`check_label_mapping`: the model's ``id2label`` names contradiction, neutral and entailment
  exactly once each. Without that, probly falls back to the order (0, 1, 2) silently.
- :func:`check_nli_probes`: three probe pairs (identical, paraphrase, contradiction).
- :func:`check_embedder`: unit-length, finite embeddings; identical texts have cosine 1;
  a paraphrase is closer than an unrelated text.
- :func:`check_matrix`: shape and probabilities of a question matrix.

:func:`check_semantic_model` runs the right checks for a clusterer and raises
:class:`SemanticModelError` with the name of the failed check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from probly.representation.embedding.torch import TorchEmbedding
from probly.representation.text_generation.torch import TorchTextGeneration
from probly.representer.semantic_clustering.huggingface import NLI_LABELS, HFEmbeddingSemanticClusterer

if TYPE_CHECKING:
    from collections.abc import Sequence

CONTRADICTION = NLI_LABELS.index("contradiction")
NEUTRAL = NLI_LABELS.index("neutral")
ENTAILMENT = NLI_LABELS.index("entailment")
TOLERANCE = 1e-4
"""Tolerance for sums of probabilities and lengths of embeddings."""

SENTENCE = "The capital of France is Paris."
PROBES = {
    "identical": (SENTENCE, SENTENCE),
    "paraphrase": ("Paris", "The capital is Paris."),
    "contradiction": (SENTENCE, "The capital of France is Lyon."),
}
"""Probe pairs for NLI models (``docs/semantic_methods.md``)."""

EMBEDDING_PROBES = {
    "paraphrase": (SENTENCE, "Paris is the capital of France."),
    "unrelated": (SENTENCE, "Bananas are rich in potassium."),
}
"""A paraphrase must be closer to ``SENTENCE`` than an unrelated text."""


class SemanticModelError(ValueError):
    """A semantic model failed a check; the message names the check and how it failed."""


def _canonical(label: object) -> int | None:
    """Index in ``NLI_LABELS`` of a label name such as ``ENTAILMENT`` or ``contradiction``, else None."""
    name = str(label).lower()
    for index, wanted in enumerate(NLI_LABELS):
        if name.startswith(wanted[:6]):  # "contra", "neutra", "entail"
            return index
    return None


def check_label_mapping(model: Any, name: str = "the NLI model") -> None:  # noqa: ANN401 - any HF model
    """Check that the model's ``id2label`` names each NLI label exactly once.

    Args:
        model: Hugging Face sequence classification model (``model.config.id2label``).
        name: Model name for the error message.

    Raises:
        SemanticModelError: If a label is missing or named twice, e.g. ``LABEL_0, LABEL_1, LABEL_2``.
    """
    id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
    found = [_canonical(label) for label in id2label.values()]
    counts = {label: found.count(index) for index, label in enumerate(NLI_LABELS)}
    if any(count != 1 for count in counts.values()):
        msg = (
            f"label mapping: {name} must name contradiction, neutral and entailment once each in "
            f"config.id2label, got {dict(id2label)}. Without the names the label order is a guess."
        )
        raise SemanticModelError(msg)


def _probe_matrix(clusterer: Any, pairs: dict[str, tuple[str, str]]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:  # noqa: ANN401
    """NLI probabilities of every probe pair in both directions: ``{probe: (a -> b, b -> a)}``."""
    texts: list[str] = []
    for a, b in pairs.values():
        texts += [a, b]
    matrix = clusterer.pairwise_nli(texts, deduplicate=False)  # identical texts must go through the model
    return {probe: (matrix[2 * i, 2 * i + 1], matrix[2 * i + 1, 2 * i]) for i, probe in enumerate(pairs)}


def check_nli_probes(clusterer: Any, name: str = "the NLI model") -> None:  # noqa: ANN401 - any NLI clusterer
    """Run the probe pairs through the clusterer and check the predicted labels.

    Args:
        clusterer: An NLI clusterer with ``pairwise_nli`` (e.g. ``HFGreedySemanticClusterer``).
        name: Model name for the error message.

    Raises:
        SemanticModelError: If a probe gets the wrong label; the message shows the probabilities.
    """
    results = _probe_matrix(clusterer, PROBES)
    labels = {probe: (int(ab.argmax()), int(ba.argmax())) for probe, (ab, ba) in results.items()}
    failed = []
    if labels["identical"] != (ENTAILMENT, ENTAILMENT):
        failed.append("identical (expected entailment in both directions)")
    if CONTRADICTION in labels["paraphrase"]:
        failed.append("paraphrase (expected no contradiction)")
    if CONTRADICTION not in labels["contradiction"]:
        failed.append("contradiction (expected contradiction in at least one direction)")
    if failed:
        shown = {probe: [[round(float(p), 3) for p in d] for d in results[probe]] for probe in results}
        msg = (
            f"NLI probes: {name} failed {', '.join(failed)}. Probabilities {list(NLI_LABELS)} "
            f"a->b and b->a: {shown}. A model with permuted labels fails the identical probe."
        )
        raise SemanticModelError(msg)


def _raw_embeddings(clusterer: HFEmbeddingSemanticClusterer, texts: Sequence[str]) -> torch.Tensor:
    """Embeddings as the embedder returns them (``clusterer.embed`` normalizes them again)."""
    generation = TorchTextGeneration(log_likelihood=torch.zeros(len(texts)), text=np.asarray(texts, dtype=object))
    embedding = clusterer.embedder.represent(generation)
    if not isinstance(embedding, TorchEmbedding):
        msg = f"embedder: expected one embedding per text, got {type(embedding).__name__}."
        raise SemanticModelError(msg)
    return embedding.embeddings.float().cpu()


def check_embedder(clusterer: HFEmbeddingSemanticClusterer, name: str = "the embedding model") -> None:
    """Check the embeddings of a few probe texts.

    Args:
        clusterer: The embedding clusterer.
        name: Model name for the error message.

    Raises:
        SemanticModelError: For embeddings that are not finite or not unit length, identical texts
            with cosine below 1, or a paraphrase that is not closer than an unrelated text.
    """
    texts = [SENTENCE, SENTENCE, EMBEDDING_PROBES["paraphrase"][1], EMBEDDING_PROBES["unrelated"][1]]
    vectors = _raw_embeddings(clusterer, texts)
    if not torch.isfinite(vectors).all():
        msg = f"embeddings: {name} returned non-finite values."
        raise SemanticModelError(msg)
    norms = vectors.norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=TOLERANCE):
        msg = (
            f"embeddings: {name} must return unit-length vectors (normalize_embeddings=True), "
            f"got lengths {[round(float(n), 4) for n in norms]}."
        )
        raise SemanticModelError(msg)
    cosine = vectors @ vectors.T
    identical, paraphrase, unrelated = float(cosine[0, 1]), float(cosine[0, 2]), float(cosine[0, 3])
    if abs(identical - 1.0) > TOLERANCE:
        msg = f"embeddings: {name} gives identical texts cosine {identical:.4f}, expected 1."
        raise SemanticModelError(msg)
    if not paraphrase > unrelated:
        msg = (
            f"embeddings: {name} puts a paraphrase (cosine {paraphrase:.3f}) no closer than an "
            f"unrelated text (cosine {unrelated:.3f})."
        )
        raise SemanticModelError(msg)


def check_semantic_model(clusterer: Any, name: str | None = None) -> None:  # noqa: ANN401 - NLI or embedding clusterer
    """Run every check that fits the clusterer (embedding or NLI).

    Args:
        clusterer: ``HFEmbeddingSemanticClusterer`` or an NLI clusterer such as ``HFGreedySemanticClusterer``.
        name: Model name for the error messages.

    Raises:
        SemanticModelError: If any check fails.
    """
    if isinstance(clusterer, HFEmbeddingSemanticClusterer):
        check_embedder(clusterer, name or "the embedding model")
        return
    check_label_mapping(clusterer.model, name or "the NLI model")
    check_nli_probes(clusterer, name or "the NLI model")


def check_matrix(matrix: torch.Tensor) -> None:
    """Check one question matrix: shape ``(n, n, 3)`` and a probability triple off the diagonal.

    Args:
        matrix: NLI matrix of one question (greedy answer first), last axis in ``NLI_LABELS`` order.

    Raises:
        SemanticModelError: For a wrong shape, or entries that are not finite, outside [0, 1], or
            do not sum to 1. The diagonal is ignored.
    """
    if matrix.ndim != 3 or matrix.shape[0] != matrix.shape[1] or matrix.shape[2] != len(NLI_LABELS):
        msg = f"matrix: expected shape (n, n, {len(NLI_LABELS)}), got {tuple(matrix.shape)}."
        raise SemanticModelError(msg)
    n = matrix.shape[0]
    off = matrix[~torch.eye(n, dtype=torch.bool)].double()
    if not torch.isfinite(off).all():
        msg = "matrix: off-diagonal entries must be finite."
        raise SemanticModelError(msg)
    if (off < -TOLERANCE).any() or (off > 1 + TOLERANCE).any():
        msg = "matrix: off-diagonal entries must lie in [0, 1]."
        raise SemanticModelError(msg)
    sums = off.sum(dim=-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=TOLERANCE):
        low, high = float(sums.min()), float(sums.max())
        msg = f"matrix: each off-diagonal triple must sum to 1, got sums from {low:.4f} to {high:.4f}."
        raise SemanticModelError(msg)
