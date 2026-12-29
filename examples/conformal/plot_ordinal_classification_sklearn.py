"""=================================================
Conformal Prediction for Ordinal Classification
=================================================

When the classes are ordered, such as the stages of a disease or the grades of
a rating scale, a prediction set should be an *interval* of adjacent classes:
a set like ``{low, very high}`` is hard to act on. The scores for nominal
classification do not know about the order and can return such sets.

This example compares LAC (:func:`~probly.method.conformal.conformal_lac`)
with the ranked probability score
(:func:`~probly.method.conformal.conformal_rps`) of
:cite:`haasReliableConformal2026` on the Diabetes dataset, whose continuous
target is grouped into six ordered classes. For the underlying mechanism, see
:ref:`sphx_glr_auto_examples_conformal_plot_conformal_introduction.py`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from probly.calibrator import calibrate
from probly.conformal_scores import lac_score, rps_score
from probly.metrics import coverage, efficiency
from probly.method.conformal import conformal_lac, conformal_rps
from probly.representer import representer

# %%
# Data and model
# --------------
# The disease progression is cut at its sextiles, which gives six classes of
# equal size with a natural order. The class index is the rank of the class,
# which is all that the RPS needs to know about the order. The model is an
# ordinary random forest that is not aware of the order either.

ALPHA = 0.1
N_CLASSES = 6
X, target = load_diabetes(return_X_y=True)
y = np.digitize(target, np.quantile(target, np.linspace(0, 1, N_CLASSES + 1)[1:-1]))

X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.6, random_state=0)
X_calib, X_test, y_calib, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0)

model = RandomForestClassifier(n_estimators=200, max_depth=3, random_state=0)
model.fit(X_train, y_train)

calibrated = {
    "LAC": calibrate(conformal_lac(model), ALPHA, y_calib, X_calib),
    "RPS": calibrate(conformal_rps(model), ALPHA, y_calib, X_calib),
}
sets = {name: np.asarray(representer(cal).predict(X_test).array) for name, cal in calibrated.items()}


def is_contiguous(members: np.ndarray) -> np.ndarray:
    """Return whether each set is an interval of adjacent classes (an empty set has no gap)."""
    first = members.argmax(axis=-1)
    last = members.shape[-1] - 1 - members[:, ::-1].argmax(axis=-1)
    return (last - first + 1 == members.sum(axis=-1)) | ~members.any(axis=-1)


# %%
# Two scores for one input
# ------------------------
# LAC scores a class by one minus its probability, so that a class enters the
# set whenever its own probability is large enough. The RPS compares the
# predicted *cumulative* distribution :math:`F` with the step function of the
# candidate class,
#
# .. math::
#
#     s(x, y) = \frac{1}{K - 1} \sum_{k=1}^{K-1} \bigl(F(k) - \mathbb{1}[y \le k]\bigr)^2,
#
# which is smallest at the median of the predicted distribution and grows
# monotonically to both sides. The classes below the calibrated quantile
# therefore always form an interval around the median. The figure shows both
# scores for the first test input on which LAC leaves a gap.

probs = model.predict_proba(X_test)
idx = int(np.flatnonzero(~is_contiguous(sets["LAC"]))[0])
classes = np.arange(N_CLASSES)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
axes[0].bar(classes, probs[idx], color="tab:gray")
axes[0].set_title("Predicted probabilities")
for ax, (name, score) in zip(axes[1:], [("LAC", lac_score), ("RPS", rps_score)], strict=True):
    q_hat = calibrated[name].conformal_quantile
    scores = score(probs[idx])
    ax.bar(classes, scores, color=np.where(scores <= q_hat, "tab:blue", "lightgray"))
    ax.axhline(q_hat, color="black", linestyle="--", label=f"q_hat = {q_hat:.2f}")
    ax.set_title(f"{name} scores (blue: in the set)")
    ax.legend(loc="upper center")
for ax in axes:
    ax.set_xlabel("Class (ordered)")
    ax.set_xticks(classes)
fig.tight_layout()
plt.show()

# %%
# Coverage, set size and contiguity
# ---------------------------------
# Both scores are calibrated by the same mechanism and reach the target
# coverage. They differ in the shape of the sets: a sizable share of the LAC
# sets skips a class, whereas every RPS set is an interval.

for name, members in sets.items():
    output = representer(calibrated[name]).predict(X_test)
    print(
        f"{name}: coverage {coverage(output, y_test):.3f}, "
        f"mean set size {efficiency(output):.2f}, "
        f"sets with a gap {np.mean(~is_contiguous(members)):.1%}"
    )

order = np.argsort(y_test, kind="stable")
fig, axes = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True)
for ax, (name, members) in zip(axes, sets.items(), strict=True):
    ax.imshow(members[order].T, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1.5, interpolation="none")
    ax.plot(np.arange(len(order)), y_test[order], color="black", linewidth=1, label="True class")
    ax.set_ylabel("Class (ordered)")
    ax.set_title(f"{name}: {np.mean(~is_contiguous(members)):.0%} of the sets have a gap")
axes[0].legend(loc="upper left")
axes[1].set_xlabel("Test inputs, sorted by true class")
fig.tight_layout()
plt.show()
