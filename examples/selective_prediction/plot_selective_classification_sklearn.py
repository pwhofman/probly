"""=======================================================
Selective classification with a random forest
=======================================================

A selective predictor answers where the model is certain and abstains where it
is not. :func:`~probly.selective_prediction.selective_predictor` builds one
from four choices:

1. the *model* and its uncertainty method, here a random forest,
2. the *criterion* that scores how uncertain a prediction is,
3. the *decider* that gives the prediction itself (the default is the mean),
4. the *rule* that turns scores into accept or abstain.

This example builds a selective classifier for handwritten digits, looks at
what it returns, and compares the three notions of uncertainty as criteria.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from probly.metrics.selective_prediction import risk_coverage_curve
from probly.selective_prediction import selective_predictor

SEED = 0

# %%
# Data and model
# --------------
# The digits are split into a training set for the forest, a calibration set
# for the selective predictor and a test set. Pixel noise makes the task hard
# enough that the forest makes some mistakes. ``min_samples_leaf=3`` keeps a
# few training digits in every leaf, so each tree predicts class
# probabilities and not only a single class.

X, y = load_digits(return_X_y=True)
X = X + np.random.default_rng(SEED).normal(scale=4.0, size=X.shape)
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=0.4, random_state=SEED)
X_calib, X_test, y_calib, y_test = train_test_split(X_rest, y_rest, train_size=0.4, random_state=SEED)

forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=SEED)
forest.fit(X_train, y_train)
print(f"Accuracy on all test digits: {forest.score(X_test, y_test):.3f}")

# %%
# Build the selective predictor
# -----------------------------
# The criterion and the rule have no default, because they decide what the
# predictor does. Here the criterion is the total uncertainty and the rule asks
# to answer about 80% of all digits. The threshold that gives this coverage is
# fitted on the calibration inputs; labels are not needed for it.
#
# For a scikit-learn estimator the result is a scikit-learn estimator too, so
# ``fit`` calibrates. For other models call ``calibrate(y_calib, x_calib)``.

sp = selective_predictor(forest, criterion="total", coverage=0.8)
sp.fit(X_calib)
print(sp)
print(f"Fitted threshold on the uncertainty: {sp.threshold_:.3f}")

# %%
# Predict
# -------
# A prediction carries the decision, the uncertainty and the accept mask of
# every instance. The decision is the mean class distribution of the trees.

out = sp.predict(X_test)
labels = forest.classes_[out.decision.probabilities.argmax(-1)]
print(f"Coverage: {out.coverage:.3f}")
print(f"Accuracy on the accepted digits: {(labels == y_test)[out.accepted].mean():.3f}")
print(f"Accuracy on the rejected digits: {(labels == y_test)[~out.accepted].mean():.3f}")

# %%
# ``evaluate`` reports the same numbers, together with ranking metrics of the
# criterion such as the area under the risk-coverage curve (AURC).

for name, value in sp.evaluate(y_test, X_test).items():
    print(f"{name:>18}: {value:.3f}")

# %%
# Which uncertainty to select on
# ------------------------------
# Total uncertainty under the zero-one loss is the model's own estimate of the
# probability that its prediction is wrong, so it is the natural criterion for
# avoiding mistakes. The epistemic part measures how much the trees disagree
# and the aleatoric part how ambiguous the trees find the digit on average.
# The risk-coverage curve shows the error among the accepted digits for every
# possible coverage; lower is better.

losses = (labels != y_test).astype(float)
fig, ax = plt.subplots(figsize=(6, 4))
for criterion in ("total", "aleatoric", "epistemic"):
    candidate = selective_predictor(forest, criterion=criterion, coverage=0.8).fit(X_calib)
    result = candidate.evaluate(y_test, X_test)
    coverage, risk, _ = risk_coverage_curve(candidate.predict(X_test).uncertainty, losses)
    ax.plot(coverage, risk, label=f"{criterion} (AURC {result['aurc']:.3f})")
    print(
        f"{criterion:>9}: coverage {result['selected:coverage']:.3f}, "
        f"error among accepted {result['selected:risk']:.3f}"
    )
ax.axhline(losses.mean(), color="gray", linestyle=":", label="no abstention")
ax.set_xlabel("Coverage (fraction of digits answered)")
ax.set_ylabel("Error among answered digits")
ax.set_xlim(0.2, 1.0)
ax.set_ylim(0.0, losses.mean() * 1.5)
ax.legend()
ax.set_title("Risk-coverage curves of a random forest")
fig.tight_layout()
plt.show()

# %%
# Where does the forest abstain?
# ------------------------------
# The rejected digits are the ones a person would also hesitate on.

rejected = np.flatnonzero(~out.accepted)[:8]
fig, axes = plt.subplots(1, 8, figsize=(8, 1.6))
for ax, index in zip(axes, rejected, strict=True):
    ax.imshow(X_test[index].reshape(8, 8), cmap="gray_r")
    ax.set_title(f"{labels[index]} ({y_test[index]})", fontsize=9)
    ax.axis("off")
fig.suptitle("Rejected digits: prediction (true label)", fontsize=10)
fig.tight_layout()
plt.show()
