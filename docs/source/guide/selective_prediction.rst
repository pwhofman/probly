.. _selective_prediction_guide:

====================
Selective Prediction
====================

A model that knows what it does not know can decline to answer. *Selective
prediction* makes this concrete: the model predicts where it is certain and
abstains where it is not, for example to hand the input to a person. It is the
most direct way to put uncertainty to work, and
:func:`~probly.selective_prediction.selective_predictor` builds such a model
in one line.

.. code-block:: python

    from probly.selective_prediction import selective_predictor

    sp = selective_predictor(model, criterion="total", coverage=0.9, num_samples=50)
    sp.calibrate(y_calib, x_calib)

    out = sp.predict(x_new)
    out.decision      # the prediction of every instance
    out.uncertainty   # how uncertain each prediction is
    out.accepted      # False where the model abstains

Four ingredients
================

A selective predictor combines four choices. Two of them have no default,
because they decide what the predictor does.

.. list-table::
    :header-rows: 1
    :widths: 18 50 32

    * - Ingredient
      - What it is
      - Default
    * - Method
      - The model and how it expresses uncertainty: anything from
        :mod:`probly.method`, a scikit-learn estimator, or a plain classifier.
      - none, it is the first argument
    * - Criterion
      - The uncertainty score to select on.
      - **none, required**
    * - Decider
      - How the prediction is read off the representation.
      - the mean prediction
    * - Rule
      - How scores become accept or abstain.
      - **none, required**

Method
------

Pass any model that :func:`~probly.representer.representer` can represent.
Options of the representer, such as ``num_samples`` for sampling methods,
are passed through:

.. code-block:: python

    from probly.method import dropout, ensemble

    selective_predictor(dropout(net, p=0.25, predictor_type="logit_classifier"),
                        criterion="total", coverage=0.9, num_samples=50)
    selective_predictor(ensemble(net, num_members=5, predictor_type="logit_classifier"),
                        criterion="epistemic", coverage=0.9)
    selective_predictor(fitted_random_forest, criterion="total", coverage=0.9)

A model must say what it predicts. A network built without a
``predictor_type`` is taken to return point predictions, which makes it a
regressor here.

Criterion
---------

``"total"``, ``"aleatoric"`` and ``"epistemic"`` name a notion of uncertainty.
The measure behind the name is matched to the loss of the task, so that the
score means something for the errors you care about:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Task loss
      - ``criterion="total"`` is
    * - zero-one loss (default for classification)
      - ``1 - max_k p_k``, the model's own estimate of the probability that its
        prediction is wrong
    * - log loss
      - the entropy of the predictive distribution
    * - squared error (default for regression)
      - the predictive variance

As a rule of thumb, select on **total** uncertainty to avoid mistakes, and on
**epistemic** uncertainty to catch inputs unlike the training data. A model
with a single predictive distribution, such as a plain softmax classifier, has
no epistemic part; asking for it raises an error that lists what is available.

The criterion can also be any measure of :mod:`probly.quantification`, or
your own function of the representation:

.. code-block:: python

    from probly.quantification import mutual_information

    selective_predictor(model, criterion=mutual_information, coverage=0.9, num_samples=50)
    selective_predictor(model, criterion=lambda rep: my_score(rep), coverage=0.9, num_samples=50)

Higher values must mean more uncertain.

Rule
----

.. list-table::
    :header-rows: 1
    :widths: 24 38 38

    * - Rule
      - Meaning
      - Calibration data
    * - ``coverage=0.9``
      - answer about 90% of inputs
      - inputs, no labels
    * - ``risk=0.05, delta=0.1``
      - at most 5% errors among the answers, with probability 90%
      - inputs and labels
    * - ``threshold=0.1``
      - answer where the uncertainty is at most 0.1
      - none

The coverage rule takes a quantile of the calibration scores with the
finite-sample correction of split conformal prediction, so the expected
coverage on new data is at least the target. The risk rule bounds the error
rate by testing thresholds with exact binomial tests
:cite:p:`angelopoulosLearnThenTest2021`, in the spirit of selective
classification with guaranteed risk
:cite:p:`geifmanSelectiveClassification2017`. It takes its candidate
thresholds from the calibration scores, which the published proof does not
cover; that the guarantee holds for this choice is checked by simulation in
the test suite. A fixed threshold gives no
guarantee; on the error probability it is the classical reject option of
:cite:t:`chowOptimumRecognition1970`. Both guarantees assume that calibration
and new data come from the same distribution.

The risk rule has a second method, selective classification with guaranteed
risk (SGR) :cite:p:`geifmanSelectiveClassification2017`, which searches the
thresholds by bisection. It gives the same kind of guarantee, needs more
calibration data to certify the same threshold, and is there for results that
should be comparable to work that uses it. Pass it as a ready selector:

.. code-block:: python

    from probly.selective_prediction import selector

    selective_predictor(model, criterion="total",
                        selector=selector(risk=0.05, delta=0.1, method="sgr"))

The rules also exist on their own, for scores you already have:

.. code-block:: python

    from probly.selective_prediction import selector

    rule = selector(coverage=0.9).calibrate(scores_calib)
    accepted = rule.select(scores_new)

Evaluating
==========

``evaluate`` runs the model once on labeled data and reports how good the
criterion is at ranking mistakes, and what the fitted rule achieves:

.. code-block:: python

    sp.evaluate(y_test, x_test)
    # {'aurc': 0.02, 'augrc': 0.015, 'risk@1': 0.08, ...,
    #  'selected:coverage': 0.838, 'selected:risk': 0.041}

``aurc`` is the area under the risk-coverage curve
:cite:p:`geifmanBiasReduced2019` and ``augrc`` the area under the
generalized risk-coverage curve :cite:p:`traubOvercomingCommonFlaws2024`; lower
is better for both. ``risk@0.8`` and ``coverage@0.05`` give single operating
points. The same metrics are available for arrays of scores and losses in
:func:`~probly.evaluation.selective_prediction.evaluate_selective_prediction`,
and the exact curve in :mod:`probly.metrics.selective_prediction`.

scikit-learn
============

For a scikit-learn estimator the selective predictor is a scikit-learn
estimator itself, :class:`~probly.selective_prediction.sklearn.SklearnSelectivePredictor`.
``fit`` calibrates the threshold; the wrapped estimator must already be fitted
and is not refitted.

.. code-block:: python

    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(min_samples_leaf=3).fit(X_train, y_train)
    sp = selective_predictor(forest, criterion="epistemic", coverage=0.9).fit(X_calib)

Random forests, extra trees and bagging ensembles are read tree by tree, so
they have an aleatoric and an epistemic part. Fully grown trees have pure
leaves and therefore no aleatoric part; ``min_samples_leaf`` above one changes
that.

Regression
==========

For models that predict a Gaussian, such as a Gaussian process, and for
ensembles of regressors, such as a forest, the decision is the mean, the loss
is the squared error and the named criteria are variances. The coverage and
threshold rules apply. The risk rule needs a loss that is 0 or 1, for example
``loss=lambda prediction, y: abs(prediction - y) > tolerance``; the named
criteria stay variances.

.. code-block:: python

    from sklearn.gaussian_process import GaussianProcessRegressor

    gp = GaussianProcessRegressor().fit(X_train, y_train)
    sp = selective_predictor(gp, criterion="total", coverage=0.8).fit(X_calib)

See :ref:`selective_prediction_examples` for complete examples.
