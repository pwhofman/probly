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
    out.prediction    # the predicted label or value of every instance
    out.uncertainty   # how uncertain each prediction is
    out.accepted      # False where the model abstains

    answers = out.prediction[out.accepted]
    to_a_person = x_new[~out.accepted]

Three ingredients
=================

A selective predictor combines three choices. The criterion and the rule have
no default, because they decide what the predictor does.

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
    * - Rule
      - How scores become accept or abstain.
      - **none, required**

The prediction itself is the mean prediction of the model: the most probable
class of the mean class distribution, or the mean value for regression.
``decider=`` and ``loss=`` change this for special cases.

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

The names are defined for the built-in losses only. With a loss of your own,
or for any other score, pass the criterion as a function of the
representation, such as a measure of :mod:`probly.quantification`:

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
coverage on new data is at least the target. A fixed threshold gives no
guarantee; on the error probability it is the classical reject option of
:cite:t:`chowOptimumRecognition1970`. Both guarantees assume that calibration
and new data come from the same distribution.

The risk rule has two methods, chosen with ``method=``:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Method
      - What it does
    * - ``"learn_then_test"`` (default)
      - Walks the thresholds from strict to lenient and stops at the first
        one that fails an exact binomial test
        :cite:p:`angelopoulosLearnThenTest2021`. It runs few tests, so each
        test keeps most of ``delta`` and little calibration data is enough.
    * - ``"sgr"``
      - Selective classification with guaranteed risk
        :cite:p:`geifmanSelectiveClassification2017`, the method most papers
        cite. It searches the thresholds by bisection and splits ``delta``
        over all steps of the search.

.. code-block:: python

    selective_predictor(model, criterion="total", risk=0.05, delta=0.1, method="sgr")

Both give the same guarantee. With a few hundred to a thousand calibration
points Learn then Test answers more inputs; from a few thousand points on the
two agree. Use SGR when results should be comparable to work that uses it.
Learn then Test takes its candidate thresholds from the calibration scores,
which the published proof does not cover; that the guarantee holds for this
choice is checked by simulation in the test suite.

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
    # {'aurc': 0.02, 'augrc': 0.015, 'risk': 0.08, 'coverage': 0.838, 'selective_risk': 0.041}

``aurc`` is the area under the risk-coverage curve
:cite:p:`geifmanBiasReduced2019` and ``augrc`` the area under the
generalized risk-coverage curve :cite:p:`traubOvercomingCommonFlaws2024`; lower
is better for both. ``risk`` is the loss on all inputs, ``coverage`` the
fraction the fitted rule answers and ``selective_risk`` the loss on those.
``metrics=["risk@0.8", "coverage@0.05"]`` adds single operating points. To
evaluate a prediction you already have without running the model again, pass
it as ``sp.evaluate(y_test, prediction=out)``.

The same metrics are available for arrays of scores and losses in
:func:`~probly.evaluation.selective_prediction.evaluate_selective_prediction`,
the exact curve as :func:`~probly.metrics.risk_coverage_curve`, and a plot of
it as :func:`~probly.plot.plot_risk_coverage_curve`.

Large data
==========

``predict``, ``calibrate`` and ``evaluate`` take ``batch_size``. The model
then runs on one batch at a time and only the predictions and the scores are
kept, not the samples of the model:

.. code-block:: python

    sp.calibrate(y_calib, x_calib, batch_size=256)
    out = sp.predict(x_new, batch_size=256)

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

Random forests, extra trees and bagging ensembles are ensembles in ``probly``
and are read member by member, so they have an aleatoric and an epistemic part. Fully grown trees have pure
leaves and therefore no aleatoric part; ``min_samples_leaf`` above one changes
that. A forest inside a ``Pipeline`` is seen as one classifier and has only
a total uncertainty; transform the inputs first and pass the forest itself to
keep the parts.

PyTorch
=======

For a ``torch.nn.Module`` the selective predictor is a module itself,
:class:`~probly.selective_prediction.torch.TorchSelectivePredictor`. It
follows ``.to(device)`` and ``.eval()``, predicts without gradients, and keeps
the fitted threshold in its ``state_dict``, so a calibrated predictor is saved
and loaded like any other module. A fixed ``threshold=`` is an argument and is
not replaced by a loaded state.

Regression
==========

For models that predict a Gaussian, such as a Gaussian process, and for
ensembles of regressors, such as a forest, the decision is the mean, the loss
is the squared error and the named criteria are variances. The coverage and
threshold rules apply. The risk rule needs a loss that is 0 or 1, for example
"off by more than a tolerance". The criterion names are defined for the
built-in losses only, so the variance is then passed as a function:

.. code-block:: python

    selective_predictor(gp, criterion=lambda gaussian: gaussian.var, risk=0.1, delta=0.1,
                        loss=lambda prediction, y: abs(prediction - y) > tolerance)

.. code-block:: python

    from sklearn.gaussian_process import GaussianProcessRegressor

    gp = GaussianProcessRegressor().fit(X_train, y_train)
    sp = selective_predictor(gp, criterion="total", coverage=0.8).fit(X_calib)

See :ref:`selective_prediction_examples` for complete examples.
