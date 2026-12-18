"""Backend-agnostic tests for the selective prediction task."""

from __future__ import annotations

import pytest

from probly.evaluation.selective_prediction import selective_prediction


def test_selective_prediction_unregistered_type_raises() -> None:
    with pytest.raises(NotImplementedError, match="selective_prediction"):
        selective_prediction(object(), object())


def test_evaluate_selective_prediction_unknown_metric_raises() -> None:
    import numpy as np  # noqa: PLC0415

    from probly.evaluation.selective_prediction import evaluate_selective_prediction  # noqa: PLC0415

    with pytest.raises(ValueError, match="Unknown selective prediction metric"):
        evaluate_selective_prediction(np.array([0.1, 0.2]), np.array([0.0, 1.0]), metrics="accuracy")
    with pytest.raises(ValueError, match="Unknown selective prediction metric"):
        evaluate_selective_prediction(np.array([0.1, 0.2]), np.array([0.0, 1.0]), metrics=["risk@abc"])
    for name in ("risk", "risk@", "risk@nan", "risk@0.5@0.6", "fpr@0.9"):
        with pytest.raises(ValueError, match="Unknown selective prediction metric"):
            evaluate_selective_prediction(np.array([0.1, 0.2]), np.array([0.0, 1.0]), metrics=[name])


def test_parse_metric_spec() -> None:
    from probly.evaluation._metric_spec import parse_metric_spec  # noqa: PLC0415

    assert parse_metric_spec("fpr@0.8") == ("fpr", 0.8)
    assert parse_metric_spec(" Risk @ 80% ") == ("risk", 0.8)
    assert parse_metric_spec("fpr", default=0.95) == ("fpr", 0.95)
    for spec in ("fpr", "fpr@", "fpr@abc", "fpr@0.1@0.2", "fpr@nan"):
        with pytest.raises(ValueError, match=r"."):
            parse_metric_spec(spec)
