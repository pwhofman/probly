"""=======================================================
Selective classification with a PyTorch network
=======================================================

A neural network becomes a selective predictor in the same way as any other
model: choose an uncertainty method, a criterion and a rule. This example
trains a small network with dropout, keeps dropout active at prediction time
(MC dropout), and lets the network abstain on the digits it is unsure about.

For a PyTorch model the selective predictor is a ``torch.nn.Module`` itself,
so it is moved, saved and loaded like the network it wraps.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from probly.method import dropout
from probly.plot import plot_risk_coverage_curve
from probly.selective_prediction import selective_predictor

SEED = 0
torch.manual_seed(SEED)

# %%
# Data
# ----
# The digits are split into a training set for the network, a calibration set
# for the selective predictor and a test set. Pixel noise makes the task hard
# enough that the network makes some mistakes.

X, y = load_digits(return_X_y=True)
X = (X + np.random.default_rng(SEED).normal(scale=4.0, size=X.shape)) / 16.0
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=0.4, random_state=SEED)
X_calib, X_test, y_calib, y_test = train_test_split(X_rest, y_rest, train_size=0.4, random_state=SEED)
x_train, x_calib, x_test = (torch.tensor(a, dtype=torch.float32) for a in (X_train, X_calib, X_test))
t_train, t_calib, t_test = (torch.tensor(a) for a in (y_train, y_calib, y_test))

# %%
# Method: MC dropout
# ------------------
# :func:`~probly.method.dropout` adds dropout layers that stay active at
# prediction time. ``predictor_type="logit_classifier"`` says that the network
# returns logits, so ``probly`` knows it is a classifier.

net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))
model = dropout(net, p=0.25, predictor_type="logit_classifier")

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for _ in range(200):
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(model(x_train), t_train)
    loss.backward()
    optimizer.step()
model.eval()  # the dropout layers of the method stay active for the uncertainty

# %%
# Build and calibrate
# -------------------
# The criterion is the total uncertainty and the rule asks to answer about
# 80% of all digits. ``num_samples`` is passed on to the method: every
# prediction averages 50 forward passes with different dropout masks.
# ``batch_size`` runs the network on one batch at a time.

sp = selective_predictor(model, criterion="total", coverage=0.8, num_samples=50)
sp.calibrate(t_calib, x_calib, batch_size=256)
print(type(sp).__name__, f"with threshold {sp.threshold_:.3f}")

# %%
# Predict
# -------
# ``out.prediction`` holds the predicted class of every digit and
# ``out.accepted`` says where the network answers.

out = sp.predict(x_test, batch_size=256)
correct = out.prediction == t_test
print(f"Coverage: {out.coverage:.3f}")
print(f"Accuracy on all digits:          {correct.float().mean():.3f}")
print(f"Accuracy on the accepted digits: {correct[out.accepted].float().mean():.3f}")
print(f"Accuracy on the rejected digits: {correct[~out.accepted].float().mean():.3f}")

# %%
# ``evaluate`` reports the same numbers and ranking metrics of the criterion.
# Passing the prediction avoids running the network again.

for name, value in sp.evaluate(t_test, prediction=out).items():
    print(f"{name:>15}: {value:.3f}")

# %%
# Which uncertainty to select on
# ------------------------------
# MC dropout gives a sample of class distributions, so the uncertainty splits
# into an aleatoric and an epistemic part. Each criterion gets its own
# threshold from the calibration data.

losses = (~correct).float()
criteria = {"total": out.uncertainty}
for criterion in ("aleatoric", "epistemic"):
    candidate = selective_predictor(model, criterion=criterion, coverage=0.8, num_samples=50)
    candidate.calibrate(t_calib, x_calib, batch_size=256)
    criteria[criterion] = candidate.predict(x_test, batch_size=256).uncertainty
fig = plot_risk_coverage_curve(criteria, losses)
fig.axes[0].set_title("Risk-coverage curves of MC dropout")
plt.show()

# %%
# Save and load
# -------------
# The fitted threshold is part of the ``state_dict``. A new selective
# predictor built in the same way is calibrated after loading it.

state = sp.state_dict()
restored = selective_predictor(model, criterion="total", coverage=0.8, num_samples=50)
print(f"Calibrated before loading: {restored.is_calibrated}")
restored.load_state_dict(state)
print(f"Calibrated after loading:  {restored.is_calibrated}, threshold {restored.threshold_:.3f}")
