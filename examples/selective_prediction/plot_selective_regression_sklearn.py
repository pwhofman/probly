"""=======================================================
Selective regression with a Gaussian process
=======================================================

Selective prediction is not limited to classification. For regression the
uncertainty of a prediction is its predictive variance, and the task loss is
the squared error. :func:`~probly.selective_prediction.selective_predictor`
picks both automatically for models that predict a Gaussian, such as a
Gaussian process, and for ensembles of regressors, such as a random forest.

The example fits both models to data with a gap and lets them abstain.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from probly.selective_prediction import selective_predictor

SEED = 0

# %%
# Data with a gap
# ---------------
# The training inputs leave out the middle of the range, so a good model
# should be unsure there.


def target(x: np.ndarray) -> np.ndarray:
    return np.sin(2.0 * x) + 0.3 * x


rng = np.random.default_rng(SEED)
x_train = np.concatenate([rng.uniform(-4.0, -1.0, 60), rng.uniform(1.5, 4.0, 60)])
y_train = target(x_train) + rng.normal(scale=0.2, size=x_train.shape)
x_calib = rng.uniform(-4.0, 4.0, 300)
x_test = np.linspace(-4.0, 4.0, 400)
y_test = target(x_test) + rng.normal(scale=0.2, size=x_test.shape)

gp = GaussianProcessRegressor(kernel=RBF() + WhiteKernel(), random_state=SEED)
gp.fit(x_train[:, None], y_train)

# %%
# A selective Gaussian process
# ----------------------------
# The Gaussian process predicts a mean and a variance. The decision is the
# mean, and ``criterion="total"`` is the variance. The coverage rule fits the
# threshold so that about 70% of inputs like the calibration inputs are
# answered. No labels are needed.

sp_gp = selective_predictor(gp, criterion="total", coverage=0.7).fit(x_calib[:, None])
out_gp = sp_gp.predict(x_test[:, None])
result = sp_gp.evaluate(y_test, x_test[:, None])
print(f"Coverage: {result['selected:coverage']:.3f}")
print(f"Mean squared error on all inputs:      {result['risk@1']:.3f}")
print(f"Mean squared error on accepted inputs: {result['selected:risk']:.3f}")

# %%
# A selective random forest
# -------------------------
# A forest of regression trees is an ensemble of point predictions. Its
# epistemic uncertainty is the variance of the trees' predictions, that is how
# much the trees disagree.

forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=SEED)
forest.fit(x_train[:, None], y_train)
sp_forest = selective_predictor(forest, criterion="epistemic", coverage=0.7).fit(x_calib[:, None])
out_forest = sp_forest.predict(x_test[:, None])
result = sp_forest.evaluate(y_test, x_test[:, None])
print(f"Coverage: {result['selected:coverage']:.3f}")
print(f"Mean squared error on all inputs:      {result['risk@1']:.3f}")
print(f"Mean squared error on accepted inputs: {result['selected:risk']:.3f}")

# %%
# Where the models abstain
# ------------------------
# The Gaussian process is unsure in the whole gap, abstains there, and its
# error on the accepted inputs is much lower than on all inputs.
#
# The forest is a cautionary case: abstaining makes its error *worse*. Its
# trees only disagree near the edges of the gap, where the bootstrap samples
# differ. In the middle of the gap all trees extrapolate in the same way, so
# tree disagreement does not flag it and the forest keeps answering exactly
# where it is most wrong. A criterion can only be as good as the uncertainty
# of the model behind it, so always check it with ``evaluate`` on held-out
# data.

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, out, name in ((axes[0], out_gp, "Gaussian process"), (axes[1], out_forest, "Random forest")):
    decision = np.asarray(out.decision)
    accepted = np.asarray(out.accepted)
    ax.scatter(x_train, y_train, s=8, color="gray", alpha=0.6, label="training data")
    ax.plot(x_test, target(x_test), color="black", linewidth=1, linestyle=":", label="truth")
    ax.plot(x_test, np.where(accepted, decision, np.nan), color="C0", linewidth=2, label="accepted prediction")
    ax.plot(x_test, np.where(accepted, np.nan, decision), color="C3", linewidth=1, alpha=0.6, label="abstained")
    ax.fill_between(
        x_test, -3, 3, where=~accepted, color="C3", alpha=0.08, step="mid", transform=ax.get_xaxis_transform()
    )
    ax.set_title(f"{name}: coverage {out.coverage:.2f}")
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
plt.show()
