"""PyTorch tests for ``probly.plot.selective_prediction``."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from probly.metrics.selective_prediction import risk_coverage_curve  # noqa: E402
from probly.plot import plot_risk_coverage_curve  # noqa: E402


@pytest.mark.usefixtures("_close_figures")
def test_torch_inputs_are_drawn_like_numpy_inputs() -> None:
    criterion = np.array([0.3, 0.1, 0.4, 0.2, 0.4])
    losses = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    fig = plot_risk_coverage_curve(torch.tensor(criterion, requires_grad=True), torch.tensor(losses), threshold=0.3)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.lines[1].get_ydata(), risk_coverage_curve(criterion, losses)[1])
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[0.6, 1 / 3]])
