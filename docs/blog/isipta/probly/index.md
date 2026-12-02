---
title: "probly: Uncertainty-Aware Machine Learning"
date: 2026-12-14  # placeholder after NeurIPS 2026, to be set by the editor
categories: ["Software"]
authors:
  - Paul Hofman
  - Timo Löhr
---

Machine learning models are increasingly used in settings where the reliability of a prediction matters.
An image classifier, for instance, returns a probability vector over the classes dog, fox, and cat for any photo, including photos about which it has learned very little.
Representing and quantifying such predictive uncertainty has therefore become a central topic in machine learning, and a broad range of methods has been proposed, based on Bayesian inference, ensembles, conformal prediction, and, more recently, credal sets.
[`probly`](https://github.com/pwhofman/probly) is an open-source Python package that makes these methods available in a single framework.
Since credal sets have their roots in the theory of imprecise probabilities, this post focuses on one specific part of the package: its support for credal sets.

<!--more-->

`probly` is described in the paper *probly: Uncertainty-Aware Machine Learning* [1], which was presented as an oral at NeurIPS 2026.
The paper is joint work with Clemens Damke, Santo M. A. R. Thies, Alireza Javanmardi, Valentin Margraf, Jakub Paplhám, Yusuf Sale, Eyke Hüllermeier, and Maximilian Muschalik.
It covers the package as a whole, including second-order distributions, conformal prediction, calibration, a benchmark study, and applications to language models, graphs, and data streams.
Here, we concentrate on credal sets: how they are represented in `probly`, which credal prediction methods are available, how their uncertainty is quantified, and how credal predictions are evaluated.

## Credal sets in machine learning

In supervised classification, a query instance \(x\) comes with a label from a finite set \(\mathcal{Y} = \{y_1, \ldots, y_K\}\), and the ideal prediction is the conditional distribution \(p(\cdot \mid x)\) on \(\mathcal{Y}\).
A standard probabilistic classifier is a map \(h \colon \mathcal{X} \to \mathbb{P}(\mathcal{Y})\) into the probability simplex.
A *credal predictor* instead returns a set of candidates for \(p(\cdot \mid x)\),

\[
H \colon \mathcal{X} \to 2^{\mathbb{P}(\mathcal{Y})}, \qquad x \mapsto \mathcal{Q} = H(x) \subseteq \mathbb{P}(\mathcal{Y}),
\]

where \(\mathcal{Q}\) is typically closed and convex [2, 3].

The machine learning literature motivates this with a distinction between two kinds of uncertainty [4].
*Aleatoric* uncertainty is the randomness in the data itself: a blurry photo may be compatible with both dog and fox, and no amount of training data will change that.
*Epistemic* uncertainty is the learner's lack of knowledge, for instance about a photo unlike anything in the training data, and it shrinks as more data arrive.
In the broader uncertainty literature, the two are also known under the alternative names *conflict* and *non-specificity*.
A single distribution can express the first but not the second, whereas a credal set expresses both: where it sits in the simplex reflects aleatoric uncertainty, and how large it is reflects epistemic uncertainty.
The main alternative in machine learning is the Bayesian one, a second-order distribution over \(\mathbb{P}(\mathcal{Y})\).
Both are included among the representations in `probly`, which are summarized in the figure below.

{{< figure src="uncertainty-representations.png" caption="Uncertainty representations for classification (top) and regression (bottom), from a single outcome to second-order representations. The set of probability distributions in the fifth column is a credal set. Figure from [1]." >}}

## The probly package

`probly` organizes uncertainty-aware machine learning as a pipeline of four stages.
A *transformation* turns an existing model into an uncertainty-aware one, for example by replicating it into an ensemble.
A *representer* queries that model and returns a representation of its predictive uncertainty: a second-order distribution, a conformal prediction set, or a credal set.
The representation can then be *quantified*, that is, summarized by uncertainty measures, or handed to a *decider* that turns it into a prediction.
Finally, *evaluation* assesses whether the resulting uncertainty is useful for a given task.
The model itself is not replaced: a PyTorch, scikit-learn, or Flax model keeps its class and its training loop.
In total, the package provides more than 40 methods behind this interface.
To the best of our knowledge, `probly` is the first package that implements a range of credal methods for machine learning, and it thereby complements the tools used in the imprecise probability community (as listed on the [SIPTA software page](https://sipta.org/info/software/)).

{{< figure src="workflow.png" caption="The four stages of probly: transform a model, represent its uncertainty, quantify it or decide, and evaluate. Figure from [1]." >}}

## Credal set representations

A credal set is in general an infinite set of distributions, so that any implementation requires a finite description.
`probly` currently provides six such descriptions for categorical distributions:

- `ConvexCredalSet`: the convex hull \(\mathcal{Q} = \operatorname{Conv}\{p^{(1)}, \ldots, p^{(M)}\}\) of finitely many distributions.
- `ProbabilityIntervalsCredalSet`: lower and upper class probabilities [5], \(\mathcal{Q} = \{p : \underline{p}(y) \le p(y) \le \overline{p}(y) \text{ for all } y \in \mathcal{Y}\}\).
- `DistanceBasedCredalSet`: a ball \(\mathcal{Q} = \{p : d(p, \hat{p}) \le r\}\) around a nominal distribution \(\hat{p}\), for example in total variation.
- `DirichletLevelSetCredalSet`: all distributions whose Dirichlet density is at least a fraction \(\tau\) of its maximum, \(\mathcal{Q} = \{p : \operatorname{Dir}(p \mid \alpha) \ge \tau \max\nolimits_q \operatorname{Dir}(q \mid \alpha)\}\).
- `DiscreteCredalSet`: a finite set of distributions, without taking the convex hull.
- `SingletonCredalSet`: a single precise distribution, the degenerate case.

{{< figure src="credal-representations.png" caption="Four of the credal set representations in probly, drawn on the simplex of three classes. The vertices of the convex hull on their own form a discrete credal set, and a single point is a singleton." >}}

All of them expose `lower()` and `upper()` class probabilities, and all of them behave like arrays: a batch of a thousand predictions is one object that can be indexed and sliced.
Most are available for NumPy, PyTorch, and JAX arrays alike.

## Credal prediction methods

Credal sets are produced by credal predictors.
`probly` implements six families of credal predictors from the recent literature, each as a transformation of a base model:

- **Credal wrapper** [6] trains an ensemble of \(M\) models and takes the class-wise minimum and maximum of their predictions as probability intervals.
- **Credal ensembling** [7] uses the same ensemble, but keeps the \((1 - \alpha) M\) members closest to a representative distribution and returns their convex hull.
- **Credal Bayesian deep learning** [8] trains one Bayesian neural network per prior from a finite set of priors and returns the convex hull of the resulting posterior predictions.
- **Credal nets** [9] change the output layer so that a single network predicts an interval per class directly.
- **Relative-likelihood credal prediction** [10] collects models that are plausible relative to the maximum likelihood solution, in the sense that their relative likelihood exceeds a threshold \(\alpha\), and bounds their predictions. **Efficient credal prediction** [11] builds intervals in the same spirit around a single trained model.
- **Conformalized credal sets** [12] calibrate the radius of a distance ball on data with known label distributions, which yields a coverage guarantee for \(p(\cdot \mid x)\).

As one example of such a method, consider credal ensembling [7].
In `probly`, the transformation `credal_ensembling` replicates a base classifier into an ensemble, and the corresponding representer returns a `ConvexCredalSet` for each query instance.
The figure below shows these credal sets for a single query instance of a synthetic three-class problem and three values of \(\alpha\).
For \(\alpha = 0\), the credal set is the convex hull of the predictions of all ensemble members.
For larger \(\alpha\), the members farthest from the mean prediction are discarded and the set becomes smaller.
For the same ensemble, the credal wrapper would instead return the interval envelope of the member predictions, which always contains this convex hull.

{{< figure src="credal-ensembling.png" caption="Credal ensembling [7] as an example of a credal method in probly, for one query instance of a synthetic three-class problem. Dots are the predictions of the ten ensemble members, and hollow dots are members discarded for the given α. The credal set is the convex hull of the remaining predictions." >}}

## Uncertainty quantification

Given a credal set, `probly` quantifies its uncertainty with measures from the imprecise probability literature.
Total uncertainty is measured by the upper Shannon entropy [13] and decomposed in the way proposed by Abellán, Klir, and Moral [14],

\[
\underbrace{\overline{H}(\mathcal{Q})}_{\text{total}} = \underbrace{\underline{H}(\mathcal{Q})}_{\text{aleatoric}} + \underbrace{\overline{H}(\mathcal{Q}) - \underline{H}(\mathcal{Q})}_{\text{epistemic}},
\qquad
\overline{H}(\mathcal{Q}) = \sup_{p \in \mathcal{Q}} H(p), \quad \underline{H}(\mathcal{Q}) = \inf_{p \in \mathcal{Q}} H(p).
\]

In `probly`, this decomposition is returned by the function `decompose`, which is currently implemented for the convex hull, probability interval, distance-based, and Dirichlet level set representations.
The generalized Hartley measure [15] is available as an alternative measure of non-specificity.

## Evaluation with first-order data

A credal set is intended to contain the true distribution \(p(\cdot \mid x)\).
Standard datasets provide a single label per instance, so that this property can only be assessed indirectly.
`probly` therefore also provides *first-order* datasets, in which each instance was labeled by many annotators, such that the empirical label distribution serves as a proxy for \(p(\cdot \mid x)\).
On such data, coverage and efficiency can be measured directly,

\[
\text{coverage} = \mathbf{1}\big[\, p(\cdot \mid x) \in \mathcal{Q} \,\big],
\qquad
\text{efficiency} = 1 - \frac{1}{K} \sum_{k=1}^{K} \big( \overline{p}(y_k) - \underline{p}(y_k) \big),
\]

averaged over the test instances.
For convex hulls, membership is decided by a linear feasibility problem, and for intervals by checking the bounds.

{{< figure src="coverage-efficiency.png" caption="Coverage and efficiency of six credal predictors on CIFAR-10H. Methods with a hyperparameter α trace a curve. Figure from [1]." >}}

The results reveal a trade-off between the two criteria.
On CIFAR-10H, the ensemble-based credal sets are tight, but they contain the true label distribution for fewer than half of the images.
On three further first-order datasets the results are mixed, with coverage as low as about 3% on one of them.
The relative-likelihood methods allow efficiency to be traded for coverage in a controlled way, up to roughly 90% coverage at an efficiency of about 0.86 for efficient credal prediction.
On the standard benchmark tasks of the paper, credal predictors are competitive with Bayesian and ensemble baselines.
In out-of-distribution detection on ImageNet, relative-likelihood credal prediction is among the best-performing methods.
Good performance on a downstream task and coverage of the true distribution are thus distinct properties, and the latter has so far received comparatively little attention in machine learning.

## Decision-making and outlook

`probly` currently provides two decision rules for credal sets: the barycenter, which reduces the set to a single distribution, and maximin, which selects the class with the highest lower probability.
For large credal sets, a single class is not always an adequate answer.
In the credal ensembling example above with \(\alpha = 0\), maximin selects the class dog on the basis of a lower probability of about 0.01, although each of the three classes is the most probable one for some ensemble member.
Set-valued decision rules such as maximality or E-admissibility [16] would return all three classes under 0-1 loss.
Adding such rules as deciders is a natural next step and in line with the future work named in the paper [1].

`probly` is designed to be extensible: a new representation, measure, or decision rule is a small, self-contained contribution, and the documentation contains a [guide for adding a method](https://pwhofman.github.io/probly/latest/contributing/adding_a_method.html).
These are areas in which the expertise of the imprecise probability community would be particularly valuable, and we welcome suggestions and contributions.

## Installation and links

```
pip install probly
```

- Code: [github.com/pwhofman/probly](https://github.com/pwhofman/probly)
- Documentation and example gallery: [pwhofman.github.io/probly](https://pwhofman.github.io/probly)
- Paper: [arXiv:2611.29762](https://arxiv.org/abs/2611.29762)

## References

[1] Paul Hofman, Clemens Damke, Timo Löhr, Santo M. A. R. Thies, Alireza Javanmardi, Valentin Margraf, Jakub Paplhám, Yusuf Sale, Eyke Hüllermeier & Maximilian Muschalik. *probly: Uncertainty-Aware Machine Learning.* In: 40th Conference on Neural Information Processing Systems (NeurIPS 2026), Track on Evaluations and Datasets, 2026. [arXiv:2611.29762](https://arxiv.org/abs/2611.29762)

[2] Peter Walley. *Statistical Reasoning with Imprecise Probabilities.* Chapman and Hall, 1991.

[3] Thomas Augustin, Frank P. A. Coolen, Gert de Cooman & Matthias C. M. Troffaes (eds.). *Introduction to Imprecise Probabilities.* John Wiley & Sons, 2014.

[4] Eyke Hüllermeier & Willem Waegeman. *Aleatoric and epistemic uncertainty in machine learning: an introduction to concepts and methods.* In: Machine Learning 110:3, p. 457–506, 2021.

[5] Luis M. de Campos, Juan F. Huete & Serafín Moral. *Probability intervals: a tool for uncertain reasoning.* In: International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems 2:2, p. 167–196, 1994.

[6] Kaizheng Wang, Fabio Cuzzolin, Keivan Shariatmadar, David Moens & Hans Hallez. *Credal wrapper of model averaging for uncertainty estimation in classification.* In: The Thirteenth International Conference on Learning Representations (ICLR), 2025.

[7] Vu-Linh Nguyen, Haifei Zhang & Sébastien Destercke. *Credal ensembling in multi-class classification.* In: Machine Learning 114:1, 2025.

[8] Michele Caprio, Souradeep Dutta, Kuk Jin Jang, Vivian Lin, Radoslav Ivanov, Oleg Sokolsky & Insup Lee. *Credal Bayesian deep learning.* In: Transactions on Machine Learning Research, 2024.

[9] Kaizheng Wang, Keivan Shariatmadar, Shireen Kudukkil Manchingal, Fabio Cuzzolin, David Moens & Hans Hallez. *CreINNs: Credal-set interval neural networks for uncertainty estimation in classification tasks.* In: Neural Networks 185, 107198, 2025.

[10] Timo Löhr, Paul Hofman, Felix Mohr & Eyke Hüllermeier. *Credal prediction based on relative likelihood.* In: The Thirty-ninth Annual Conference on Neural Information Processing Systems (NeurIPS), 2025.

[11] Paul Hofman, Timo Löhr, Maximilian Muschalik, Yusuf Sale & Eyke Hüllermeier. *Efficient credal prediction through decalibration.* In: The Fourteenth International Conference on Learning Representations (ICLR), 2026.

[12] Alireza Javanmardi, David Stutz & Eyke Hüllermeier. *Conformalized credal set predictors.* In: Advances in Neural Information Processing Systems 37, p. 116987–117014, 2024.

[13] Joaquín Abellán & Serafín Moral. *Maximum of entropy for credal sets.* In: International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems 11:5, p. 587–598, 2003.

[14] Joaquín Abellán, George J. Klir & Serafín Moral. *Disaggregated total uncertainty measure for credal sets.* In: International Journal of General Systems 35:1, p. 29–44, 2006.

[15] Joaquín Abellán & Serafín Moral. *A non-specificity measure for convex sets of probability distributions.* In: International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems 8:3, p. 357–368, 2000.

[16] Matthias C. M. Troffaes. *Decision making under uncertainty using imprecise probabilities.* In: International Journal of Approximate Reasoning 45:1, p. 17–29, 2007.

{{< blog-author image="path/to/image.jpg" >}}
*Paul Hofman* and *Timo Löhr* are researchers at the Chair of Artificial Intelligence and Machine Learning at LMU Munich and junior members of the Munich Center for Machine Learning (MCML).
{{< /blog-author >}}
