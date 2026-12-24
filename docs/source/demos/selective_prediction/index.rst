Selective Prediction: Knowing When Not to Answer
================================================

A classifier normally answers every query, no matter how uncertain it is. Yet, where errors are costly, it may
be preferable to abstain and to leave the difficult cases to someone else. Roughly speaking, this is the idea
of *selective prediction*: the classifier answers only if its uncertainty does not exceed a threshold. This
demo illustrates the idea for an ensemble of five networks that recognizes land use in satellite photos.
``probly`` quantifies the uncertainty of the ensemble and fits the threshold, either to the share of photos
that should be answered or to an error rate that should not be exceeded.

.. probly-demo:: selective_prediction
   :fallback: demos/selective_prediction.png
   :alt: The selective prediction demo: 96 small satellite photos, the most certain first, of which the
         classifier answers those with a blue frame and abstains on the grey ones at the end, next to the
         curve of its error rate against the share of photos it answers.

What You See
------------

**The photos.** The demo shows 96 of its 5,000 test images, ordered from most to least certain. They are taken
from EuroSAT :cite:`helberEuroSAT2019`, a collection of photos by the Sentinel-2 satellites over Europe. Each
photo covers an area of 640 m by 640 m and belongs to one of nine classes, such as forest or industry. The
classifier answers the photos with a blue frame and abstains on those that are greyed out. A cross marks a wrong
prediction. Select a photo to see the predicted class and the uncertainty of the prediction.

**The controls.** The threshold can be determined in three ways, which differ in what they require and in what
they guarantee.

- *Coverage* prescribes the share of photos to be answered. As this share does not depend on whether the
  answers are correct, the threshold is fitted without labels.
- *Risk* prescribes an upper bound on the error rate among the answers. In this case, the threshold is fitted
  with labels, by either *Learn then Test* :cite:`angelopoulosLearnThenTest2021` or *SGR*
  :cite:`geifmanSelectiveClassification2017`. If the calibration data do not suffice to certify the target,
  there is no threshold, and the demo says so.
- *Threshold* sets the largest admissible uncertainty by hand. This requires no calibration data, but does not
  guarantee anything either.

**The curve.** The curve shows the error rate among the answers as a function of the share of photos answered,
over all 5,000 test images. The further to the left, the more selective the classifier. If it never abstains,
it is wrong on 3.7% of the photos. With a target risk of 2%, fitted by Learn then Test, it still answers 96.0%
of them, and 2.2% of these answers are wrong. This is slightly above the target, yet
`compatible with the guarantee <What the Guarantees Can Say_>`__.

**The uncertainty.** Roughly speaking, *aleatoric* uncertainty refers to the ambiguity that the networks see in
the photo itself, and *epistemic* uncertainty to their lack of knowledge, which shows in how much they
disagree. Both add up to the *total* uncertainty, and the selection can be based on any of the three.

**Unfamiliar photos.** In practice, a classifier may also encounter photos unlike those it was trained on. To
illustrate this case, the demo can add a row of highways, a class of EuroSAT that was withheld from the
networks, or of blood cells from BloodMNIST :cite:`yangMedMNIST2023`. As the correct answer is not among the
nine classes, every answer is wrong, and the classifier can only do well by abstaining. These photos are not
included in the numbers and the curve.

How It Was Computed
-------------------

A single network predicts one distribution over the nine classes. Such a distribution can express aleatoric
uncertainty, but it does not reveal how much the network itself can be trusted, and hence has no epistemic
part. To capture this part, too, :func:`~probly.method.ensemble` turns one network into five, a deep ensemble
:cite:`lakshminarayananSimpleScalable2017`. Each member is a ResNet-18 :cite:`heDeepResidual2016`, pretrained
on ImageNet, with a randomly initialized last layer of its own. All members are trained on the same 1,000
EuroSAT photos, though in a different order. Their predictions can then be seen as a sample of what a network
might have predicted, and the disagreement among them as an indication of epistemic uncertainty.

.. code-block:: python

   from probly.decider import categorical_from_mean
   from probly.method.ensemble import ensemble
   from probly.metrics import log_loss_per_instance
   from probly.quantification import scoring_rule_decomposition
   from probly.representer import representer
   from probly.selective_prediction import selector

   model = ensemble(resnet18, num_members=5, reset_params=False, predictor_type="logit_classifier")
   for member in model:
       member.fc.reset_parameters()  # keep the pretrained weights, except in the last layer
       train(member, images_train, labels_train)

   sample = representer(model).represent(images)  # the predictions of all five

   prediction = categorical_from_mean(sample).probabilities.argmax(-1)
   split = scoring_rule_decomposition(sample, log_loss_per_instance)
   split.total      # the entropy of the mean prediction
   split.aleatoric  # the mean entropy of the five predictions
   split.epistemic  # the difference: how much the five disagree

Another 10,000 photos are drawn at random and split into two halves. The first serves as calibration data, on
which ``probly``'s selectors are fitted, once for every position of the sliders. The second consists of the
test images, on which the demo reports its results.

.. code-block:: python

   rule = selector(risk=0.02, delta=0.1)  # at most 2% errors, with probability 90%
   rule.calibrate(uncertainty_calib, wrong_calib)
   answered = rule.select(uncertainty_test)

The uncertainty of a photo does not depend on the threshold. The demo therefore computes it only once and fits
many rules on it. If a single rule is all that is needed,
:func:`~probly.selective_prediction.selective_predictor` combines these steps in one object, as described in the
guide on :ref:`selective prediction <selective_prediction_guide>`.

What the Guarantees Can Say
---------------------------

**A guarantee refers to the rule, not to a single photo.** A risk of at most 2% bounds the error rate among all
answers. It does not imply that an individual answer is correct with a probability of 98%.

**The risk is controlled with probability 90%.** The calibration images are themselves a random sample. If they
happen to be unfavorable, the error rate of the fitted rule may exceed the target, which occurs with a
probability of at most 10%. This statement holds for a single target chosen beforehand, but not simultaneously
for all positions of the slider. Besides, the error rate shown in the demo is only an estimate on 5,000 test
images, and may exceed the target even if the true error rate does not. For a target of 2%, the observed 2.2%
are less than one standard error above it, and hence no evidence of a violation.

**Strict targets require data.** With 5,000 calibration images, SGR certifies no target below 0.4% here. This
does not mean that a stricter target would be violated, only that there are too few images to show that it is
met.

**New photos have to resemble the calibration images.** The guarantees for coverage and risk both assume that
new photos follow the same distribution as the calibration images. The unfamiliar photos do not, and
consequently, neither guarantee extends to them. With a target risk of 2%, the classifier still answers 60% of
the highways and 2% of the blood cells, all of them wrongly. The exact shares should be read with some care, as
they change when the networks are trained again: in another run, 10% of the blood cells were answered.

What the Numbers Can Say
------------------------

**The errors are partly by design.** The networks were trained on only 1,000 photos, as may be the case when
labels are scarce. This leaves enough errors for abstention to make a visible difference.

**The epistemic part is no better at detecting unfamiliar photos here.** As epistemic uncertainty is meant to
capture a lack of knowledge, one might expect it to be particularly suitable for this purpose. Indeed, it is
much larger on the unfamiliar photos than on the test images. Yet the same is true of the aleatoric part, and
the total uncertainty separates the two groups at least as well.

**Unfamiliar photos are harder to detect if they resemble a known class.** To networks that have never been
shown a highway, it may look like a river, and all five may agree on this. Blood cells, on the other hand,
resemble none of the known classes, and are easier to detect.

Run It Again
------------

The scripts behind the demo are in :source:`docs/source/demos/selective_prediction/compute`. ``compute.py``
downloads the photos and the pretrained network, trains the ensemble, and writes the data of the demo, which
takes about a minute on a GPU:

.. code-block:: bash

   python docs/source/demos/selective_prediction/compute/compute.py
   python docs/source/demos/selective_prediction/compute/compute.py --device cpu  # slower

The satellite photos are from `EuroSAT <https://github.com/phelber/EuroSAT>`__, copyright (c) 2023 Patrick Helber,
under the MIT License, and contain modified Copernicus Sentinel data. The blood cells are from
`BloodMNIST <https://doi.org/10.5281/zenodo.10519652>`__, part of MedMNIST, under
`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__, based on photos by Acevedo et al.
:cite:`acevedoBloodCells2020`, and are saved as JPEG here.
