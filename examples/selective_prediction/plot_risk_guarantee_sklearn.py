"""=======================================================
Selective classification with an error guarantee
=======================================================

A coverage target says how often the model answers. Often the requirement is
the other way around: *the answers that are given must be wrong at most 5% of
the time*, and the model should answer as often as that allows.

The risk rule of :func:`~probly.selective_prediction.selective_predictor`
fits the threshold for such a requirement on labeled calibration data. With
``risk=0.05, delta=0.1`` the error rate among accepted predictions is at most
5% with probability at least 90% over the draw of the calibration data. The
rule tests thresholds from strict to lenient with an exact binomial test
(fixed-sequence testing in the Learn-then-Test framework of Angelopoulos et
al., 2021).
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from probly.selective_prediction import selective_predictor, selector

SEED = 0
RISK = 0.05
DELTA = 0.1

# %%
# Data and model
# --------------
# A synthetic four-class problem with label noise. It is large on purpose:
# 2000 points train a random forest, 1000 calibrate the selective predictor,
# and the remaining 17000 measure the error rate precisely.

X, y = make_classification(
    n_samples=20000, n_features=20, n_informative=8, n_classes=4, flip_y=0.02, class_sep=1.2, random_state=SEED
)
X_train, y_train = X[:2000], y[:2000]
X_calib, y_calib = X[2000:3000], y[2000:3000]
X_test, y_test = X[3000:], y[3000:]

forest = RandomForestClassifier(n_estimators=50, min_samples_leaf=3, random_state=SEED, n_jobs=1)
forest.fit(X_train, y_train)
print(f"Error on all test points: {1 - forest.score(X_test, y_test):.3f}")

# %%
# Ask for an error rate
# ---------------------
# The risk rule needs the labels of the calibration points, because it counts
# the mistakes among the accepted ones.

sp = selective_predictor(forest, criterion="total", risk=RISK, delta=DELTA)
sp.fit(X_calib, y_calib)
result = sp.evaluate(y_test, X_test)
print(f"Fitted threshold: {sp.threshold_:.3f}")
print(f"Coverage on the test points: {result['selected:coverage']:.3f}")
print(f"Error among the accepted test points: {result['selected:risk']:.3f} (target {RISK})")

# %%
# The price of a guarantee
# ------------------------
# A stricter target leaves fewer points the model may answer. The rule works
# on the uncertainty and the 0/1 loss of every calibration point, so the
# selectors of :mod:`probly.selective_prediction.selectors` can also be used
# directly on scores that are already computed. This avoids running the
# forest once per target.

out_calib, out_test = sp.predict(X_calib), sp.predict(X_test)
classes = forest.classes_


def zero_one(out, labels):
    return (classes[out.decision.probabilities.argmax(-1)] != labels).astype(float)


u_calib, loss_calib = out_calib.uncertainty, zero_one(out_calib, y_calib)
u_test, loss_test = out_test.uncertainty, zero_one(out_test, y_test)

targets = [0.05, 0.075, 0.1, 0.15, 0.2]
coverages, risks = [], []
for target in targets:
    rule = selector(risk=target, delta=DELTA).calibrate(u_calib, loss_calib)
    accepted = rule.select(u_test)
    coverages.append(accepted.mean())
    risks.append(loss_test[accepted].mean())
    print(f"target {target:.3f}: coverage {coverages[-1]:.3f}, error among accepted {risks[-1]:.3f}")

# %%
# How reliable is it?
# -------------------
# The guarantee is about the draw of the calibration data: at most a fraction
# ``delta`` of calibration sets may lead to a threshold whose error rate
# exceeds the target. To see this, 500 calibration sets of 1000 points are
# drawn from the points outside the training set, and the error rate of each
# fitted threshold is measured on all remaining points.

rng = np.random.default_rng(SEED)
u_all, loss_all = np.concatenate([u_calib, u_test]), np.concatenate([loss_calib, loss_test])
realized, realized_coverage = [], []
for _ in range(500):
    order = rng.permutation(len(u_all))
    calib, rest = order[:1000], order[1000:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "nothing could be certified" is counted below
        rule = selector(risk=RISK, delta=DELTA).calibrate(u_all[calib], loss_all[calib])
    accepted = rule.select(u_all[rest])
    realized.append(loss_all[rest][accepted].mean() if accepted.any() else 0.0)
    realized_coverage.append(accepted.mean())
realized, realized_coverage = np.array(realized), np.array(realized_coverage)
print(f"Error rate above the target in {np.mean(realized > RISK):.1%} of draws (allowed: {DELTA:.0%})")
print(f"Mean coverage: {realized_coverage.mean():.3f}")
print(f"Nothing certified, so everything rejected, in {np.mean(realized_coverage == 0):.1%} of draws")

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
left.plot(targets, risks, marker="o", label="error among accepted")
left.plot(targets, targets, color="gray", linestyle=":", label="target")
left.set_xlabel("Target error rate")
left.set_ylabel("Test error among accepted points")
left.legend(loc="upper left")
twin = left.twinx()
twin.plot(targets, coverages, marker="s", color="C1")
twin.set_ylabel("Coverage", color="C1")
twin.set_ylim(0, 1)
left.set_title("Stricter targets cost coverage")

right.hist(realized[realized_coverage > 0], bins=30, color="C0", alpha=0.8)
right.axvline(RISK, color="black", linestyle="--", label=f"target {RISK}")
right.set_xlabel("Error among accepted points")
right.set_ylabel("Number of calibration draws")
right.set_title(f"Above target in {np.mean(realized > RISK):.1%} of draws")
right.legend()
fig.tight_layout()
plt.show()

# %%
# The rule is conservative: it stays below the target more often than it has
# to, and pays for that with some coverage. When a calibration set cannot
# certify any threshold, the rule warns and rejects everything rather than
# break the promise. More calibration data makes both rarer.
#
# Learn then Test or SGR
# ----------------------
# The risk rule has two methods. The default, ``method="learn_then_test"``,
# walks the thresholds from strict to lenient in a few test sequences. The
# other, ``method="sgr"``, is selective classification with guaranteed risk
# (Geifman and El-Yaniv, 2017), a binary search over the thresholds. Both give
# the same kind of guarantee. SGR spends ``delta`` on more tests, so each test
# is stricter and it needs more calibration data to certify the same threshold.
# The comparison draws 300 calibration sets of each size.

sizes = [250, 500, 1000, 2000, 4000]
methods = {"learn_then_test": "Learn then Test (default)", "sgr": "SGR"}
mean_coverage = {method: [] for method in methods}
print(f"{'size':>5} {'method':>16} {'coverage':>9} {'above target':>13} {'rejects all':>12}")
for size in sizes:
    draws = [rng.permutation(len(u_all)) for _ in range(300)]
    for method in methods:
        above, coverage_of_draws = [], []
        for order in draws:
            calib, rest = order[:size], order[size:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rule = selector(risk=RISK, delta=DELTA, method=method).calibrate(u_all[calib], loss_all[calib])
            accepted = rule.select(u_all[rest])
            coverage_of_draws.append(accepted.mean())
            above.append(accepted.any() and loss_all[rest][accepted].mean() > RISK)
        coverage_of_draws = np.array(coverage_of_draws)
        mean_coverage[method].append(coverage_of_draws.mean())
        print(
            f"{size:>5} {method:>16} {coverage_of_draws.mean():>9.3f} {np.mean(above):>13.1%} "
            f"{np.mean(coverage_of_draws == 0):>12.1%}"
        )

fig, ax = plt.subplots(figsize=(6, 3.6))
for method, label in methods.items():
    ax.plot(sizes, mean_coverage[method], marker="o", label=label)
ax.set_xscale("log")
ax.set_xticks(sizes, [str(size) for size in sizes])
ax.minorticks_off()
ax.set_xlabel("Number of calibration points")
ax.set_ylabel("Mean coverage")
ax.set_title(f"Coverage certified for an error rate of {RISK}")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Both methods keep their promise. With little calibration data Learn then
# Test certifies clearly more; with a lot of data the two agree. SGR is the
# method to pick when results should be comparable to papers that use it.
