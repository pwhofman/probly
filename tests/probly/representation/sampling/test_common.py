"""Backend-agnostic tests for samples."""

from __future__ import annotations

import pickle

from probly.representation.sample import create_sample


def test_create_sample_is_pickled_by_reference() -> None:
    assert pickle.loads(pickle.dumps(create_sample)) is create_sample  # noqa: S301
