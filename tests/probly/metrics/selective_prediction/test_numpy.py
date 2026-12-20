"""NumPy backend tests for the selective prediction metrics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from ._suite import ALL_CHECKS


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda check: check.__name__)
def test_numpy_selective_prediction_metrics(check: Callable[[Any], None]) -> None:
    check(np.asarray)
