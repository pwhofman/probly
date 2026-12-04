"""Tests for ``results_run_name``: results folders keyed by the semantic setup (bug G6 of the plan)."""

from __future__ import annotations

from common.nli_matrix import NliSettings, results_run_name, set_nli_settings
import pytest

RUN = "qwen0.5b/triviaqa_200"


@pytest.mark.parametrize(
    ("settings", "folder"),
    [
        (NliSettings(), RUN),  # default NLI setup: today's path
        (NliSettings(model="microsoft/deberta-large-mnli"), RUN),  # same model by its HF name
        (NliSettings(threshold=0.8), RUN),  # the threshold does not change NLI matrices
        (NliSettings(backend="embedding"), f"{RUN}_embedding"),  # default embedding setup: today's path
    ],
)
def test_the_setups_with_results_today_keep_their_folders(settings, folder):
    assert results_run_name(RUN, settings) == folder


@pytest.mark.parametrize(
    ("settings", "folder"),
    [
        (NliSettings(model="deberta-base"), f"{RUN}_deberta-base"),
        (NliSettings(use_question=True), f"{RUN}_deberta-large+question"),
        (NliSettings(model="cross-encoder/nli_deberta-v3-small"), f"{RUN}_cross-encoder-nli-deberta-v3-small"),
        (NliSettings(backend="embedding", threshold=0.8), f"{RUN}_embedding-all-mpnet-base-v2@0.8"),
        (
            NliSettings(backend="embedding", embedding_model="sentence-transformers/all-MiniLM-L6-v2"),
            f"{RUN}_embedding-sentence-transformers-all-MiniLM-L6-v2@0.9",
        ),
    ],
)
def test_every_other_setup_gets_its_own_folder(settings, folder):
    assert results_run_name(RUN, settings) == folder


def test_two_setups_never_share_a_folder():
    setups = [
        NliSettings(),
        NliSettings(model="deberta-base"),
        NliSettings(use_question=True),
        NliSettings(backend="embedding"),
        NliSettings(backend="embedding", threshold=0.8),
    ]
    folders = [results_run_name(RUN, s) for s in setups]
    assert len(set(folders)) == len(folders)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (NliSettings(model="org-a/nli-base"), NliSettings(model="org-b/nli-base")),
        (
            NliSettings(backend="embedding", embedding_model="org-a/mini"),
            NliSettings(backend="embedding", embedding_model="org-b/mini"),
        ),
    ],
)
def test_models_with_the_same_name_from_two_organisations_get_two_folders(a, b):
    assert a.tag == b.tag  # the tag (cache file names, records) keeps the short name
    assert results_run_name(RUN, a) != results_run_name(RUN, b)


def test_the_suffix_has_no_underscore_so_the_folder_splits_as_dataset_n_suffix():
    folder = results_run_name(RUN, NliSettings(model="cross-encoder/nli_deberta-v3-small"))
    suffix = folder.removeprefix(f"{RUN}_")
    assert "_" not in suffix  # scripts.diff_methods.parse_run (PR #138) splits <dataset>_<n>_<suffix> at "_"


def test_any_sentence_transformers_model_can_be_set():
    old = set_nli_settings()
    try:
        settings = set_nli_settings(backend="embedding", embedding_model="sentence-transformers/all-MiniLM-L6-v2")
        assert settings.hf_name == "sentence-transformers/all-MiniLM-L6-v2"
    finally:
        set_nli_settings(old.model, backend=old.backend, embedding_model=old.embedding_model)
