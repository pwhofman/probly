.. _selective_prediction_guide:

====================
Selective Prediction
====================

A model that knows what it does not know can decline to answer. *Selective
prediction* makes this concrete: the model predicts where it is certain and
abstains where it is not, for example to hand the input to a person. It is the
most direct way to put uncertainty to work, and
:func:`~probly.selective_prediction.selective_predictor` builds such a model
from any representer.

.. code-block:: python

    from probly.representer import representer
    from probly.selective_prediction import selective_predictor, selector

    sp = selective_predictor(representer(model, num_samples=50), selector=selector(coverage=0.9))
    sp.calibrate(None, x_calib)  # the coverage rule needs no labels

    out = sp.predict(x_new)
    out.prediction    # the predicted label or value of every instance
    out.uncertainty   # how uncertain each prediction is
    out.accepted      # False where the model abstains

    answers = out.prediction[out.accepted]
    to_a_person = x_new[~out.accepted]

Three ingredients
=================

A selective predictor combines three choices.

.. list-table::
    :header-rows: 1
    :widths: 18 50 32

    * - Ingredient
      - What it is
      - Where it goes
    * - Method
      - The model and how it expresses uncertainty: a method from
        :mod:`probly.method`, or a plain classifier.
      - ``representer(model)``, the first argument
    * - Notion
      - The kind of uncertainty to select on.
      - ``selector(notion=...)``, total by default
    * - Rule
      - How uncertainty becomes accept or abstain.
      - ``selector(coverage=...)``, ``selector(risk=..., delta=...)`` or
        ``selector(threshold=...)``

The prediction itself is the mean prediction of the model: the most probable
class of the mean class distribution, or the mean value for regression.
``decider=`` and ``loss=`` change this for special cases.

Method
------

Pass the :func:`~probly.representer.representer` of the model. Its options,
such as ``num_samples`` for sampling methods, are set there:

.. code-block:: python

    from probly.method import cast, dropout, ensemble
    from probly.metrics import log_loss_per_instance

    mc_dropout = dropout(net, p=0.25, predictor_type="logit_classifier")
    selective_predictor(representer(mc_dropout, num_samples=50), selector=selector(coverage=0.9))

    members = ensemble(net, num_members=5, predictor_type="logit_classifier")
    selective_predictor(
        representer(members),
        selector=selector(coverage=0.9, notion="epistemic"),
        loss=log_loss_per_instance,
    )

    plain = cast(net, predictor_type="logit_classifier")
    selective_predictor(representer(plain), selector=selector(coverage=0.9))

A model must say what it predicts. An ensemble or dropout model built without a
``predictor_type`` is taken to return point predictions, which makes it a
regressor here.

Notion
------

``"total"``, ``"aleatoric"`` and ``"epistemic"`` name a notion of uncertainty.
The measure behind the name is matched to the loss of the task, so that the
score means something for the errors you care about:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Task loss
      - ``notion="total"`` is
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

For classifiers, combine ``"epistemic"`` with the log loss, as in the ensemble
above. Under the zero-one loss the epistemic part is zero wherever all members
predict the same class, which is most inputs, so it can hardly rank them.

A built-in loss is passed as ``loss=``, for example
:func:`~probly.metrics.log_loss_per_instance`. With a loss of your own, the
names keep the measure of the default loss. For any other score, pass the
notion as a function of the representation, such as a measure of
:mod:`probly.quantification`:

.. code-block:: python

    from probly.quantification import mutual_information

    selector(coverage=0.9, notion=mutual_information)
    selector(coverage=0.9, notion=lambda representation: my_score(representation))

Higher values must mean more uncertain. Methods whose representation is not a
distribution over classes or values, such as credal sets, DUQ and DDU, always
need a function, because the names are not defined for them. Use
:func:`~probly.quantification.quantify` and pick a part that the method has:

.. code-block:: python

    from probly.quantification import quantify

    selector(coverage=0.9, notion=lambda representation: quantify(representation).total)

Rule
----

.. list-table::
    :header-rows: 1
    :widths: 24 38 38

    * - Rule
      - Meaning
      - Calibration
    * - ``coverage=0.9``
      - answer about 90% of inputs
      - ``calibrate(None, x_calib)``
    * - ``risk=0.05, delta=0.1``
      - at most 5% errors among the answers, with probability 90%
      - ``calibrate(y_calib, x_calib)``
    * - ``threshold=0.1``
      - answer where the uncertainty is at most 0.1
      - none

The coverage rule takes a quantile of the calibration scores with the
finite-sample correction of split conformal prediction, so the expected
coverage on new data is at least the target. A fixed threshold gives no
guarantee; on the error probability it is the classical reject option of
:cite:t:`chowOptimumRecognition1970`. The coverage and risk guarantees assume
that calibration and new data come from the same distribution.

The risk rule has two methods, chosen with ``method=``:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Method
      - What it does
    * - ``"learn_then_test"`` (default)
      - Walks the thresholds from strict to lenient and stops at the first
        one that fails an exact binomial test
        :cite:p:`angelopoulosLearnThenTest2021`. A few such walks start at
        different points and share ``delta``. It needs less calibration data
        than SGR.
    * - ``"sgr"``
      - Selective classification with guaranteed risk
        :cite:p:`geifmanSelectiveClassification2017`. It searches the
        thresholds by bisection and splits ``delta`` over all steps of the
        search.

.. code-block:: python

    selector(risk=0.05, delta=0.1, method="sgr")

Both aim at the same guarantee. With a few hundred to a thousand calibration
points Learn then Test usually answers more inputs; from a few thousand points
on the two nearly agree. Use SGR when results should be comparable to work that
uses it. Both take their candidate thresholds from the calibration scores, which
the published proofs do not cover; that the guarantee holds for this choice is
checked by simulation in the test suite.

Calibration does not fail silently:

- It **raises** a ``ValueError`` if no threshold can be certified for the risk,
  or if there are too few instances for the coverage. Use more calibration
  data or a less strict target.
- It **warns** if many instances share the same uncertainty and the coverage
  rule therefore accepts over 5 percentage points more of the calibration data
  than asked for. Common causes are identical ensemble members, inactive
  dropout, saturated probabilities and the epistemic part of the zero-one loss.

The rules also exist on their own, for scores you already have:

.. code-block:: python

    rule = selector(coverage=0.9).calibrate(scores_calib)
    accepted = rule.select(scores_new)

For a rule that is not in the table, write a
:class:`~probly.selective_prediction.selectors.Selector`, as shown in
:ref:`sphx_glr_auto_examples_selective_prediction_plot_custom_selective_prediction.py`.

Evaluating
==========

``evaluate`` runs the model once on labeled data and reports how good the
uncertainty is at ranking mistakes, and what the fitted rule achieves:

.. code-block:: python

    sp.evaluate(y_test, x_test)
    # {'aurc': 0.02, 'augrc': 0.015, 'risk@1': 0.08, 'selected:coverage': 0.838, 'selected:risk': 0.041}

``aurc`` is the area under the risk-coverage curve
:cite:p:`geifmanBiasReduced2019` and ``augrc`` the area under the
generalized risk-coverage curve :cite:p:`traubOvercomingCommon2024`; lower
is better for both. ``risk@1`` is the mean loss on all inputs,
``selected:coverage`` the fraction the fitted rule answers and
``selected:risk`` the mean loss on those.
``metrics=["risk@0.8", "coverage@0.05"]`` reports single operating points
instead of the areas. To evaluate a prediction you already have without running
the model again, pass it as ``sp.evaluate(y_test, prediction=out)``.

The same metrics are available for arrays of scores and losses in
:func:`~probly.evaluation.selective_prediction.evaluate_selective_prediction`,
the exact curve as
:func:`~probly.metrics.selective_prediction.risk_coverage_curve`, and a plot of
it as :func:`~probly.plot.plot_risk_coverage_curve`.

Large data
==========

``predict``, ``calibrate`` and ``evaluate`` take ``batch_size``. The model
then runs on one batch at a time and only the predictions and the scores are
kept, not the samples of the model:

.. code-block:: python

    sp.calibrate(None, x_calib, batch_size=256)
    out = sp.predict(x_new, batch_size=256)

PyTorch models run without gradients. Their training or evaluation mode stays
as it is, so call ``model.eval()`` first.

Regression
==========

For models that predict a Gaussian, such as a Gaussian process, and for
ensembles of regressors, the prediction is the mean, the loss is the squared
error and the named notions are variances. Nothing has to be passed for this:

.. code-block:: python

    from sklearn.gaussian_process import GaussianProcessRegressor

    gp = GaussianProcessRegressor().fit(X_train, y_train)
    sp = selective_predictor(representer(gp), selector=selector(coverage=0.8))
    sp.calibrate(None, X_calib)

The coverage and threshold rules apply as they are. The risk rule needs a loss
that is 0 or 1, for example "off by more than a tolerance":

.. code-block:: python

    selective_predictor(
        representer(gp),
        selector=selector(risk=0.1, delta=0.1),
        loss=lambda prediction, y: abs(prediction - y) > tolerance,
    )

See :ref:`selective_prediction_examples` for complete examples.
