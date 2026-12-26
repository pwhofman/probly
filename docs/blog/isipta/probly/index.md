---
title: "probly: Uncertainty-Aware Machine Learning"
date: 2026-12-23  # placeholder to be set by the editor
categories: ["Software"]
authors:
  - Paul Hofman
  - Timo Löhr
---

Machine learning models are increasingly used in settings where the reliability of a prediction matters.
An image classifier trained on dogs, foxes, and cats will assign a photo of a wolf to one of these three classes, often with high confidence. Nothing in its answer shows that the model has never seen a wolf before.
Representing and quantifying such predictive uncertainty has therefore become a central topic in machine learning, and a broad range of methods has been proposed, based on Bayesian inference, ensembles, conformal prediction, and, more recently, credal sets. However, these methods are largely scattered across different repositories and libraries, which hinders both their use in practice and a meaningful comparison.
[`probly`](https://github.com/pwhofman/probly) is an open-source Python package that consolidates uncertainty quantification in machine learning and provides user-friendly access to these methods in a single framework.

<!--more-->

`probly` is presented in the paper "probly: Uncertainty-Aware Machine Learning" [1], which was selected for oral presentation at NeurIPS 2026. The paper is joint work by Paul Hofman, Clemens Damke, Timo Löhr, Santo M. A. R. Thies, Alireza Javanmardi, Valentin Margraf, Jakub Paplhám, Yusuf Sale, Eyke Hüllermeier, and Maximilian Muschalik.
It covers the package as a whole, including first- and second-order uncertainty representations, uncertainty measures, conformal prediction, calibration, a benchmark study, and applications to language models, graphs, and data streams. In this post we focus on methods related to imprecise probabilities, in particular credal sets.
We first recall how imprecise probabilities (IP) can represent uncertainty in machine learning and give a brief overview of how `probly` works before focusing on the support of IP in the package, namely their representations, the available credal prediction methods, the necessary uncertainty quantification, an evaluation with first-order data, and the final decision-making.

## Imprecise probabilities for uncertainty in machine learning

The theory of imprecise probabilities starts from the observation that a single probability distribution may suggest an unjustified degree of precision [2, 3].
In particular, it cannot properly express a lack of knowledge about the true distribution.
Generalized uncertainty theories offer several models that address this limitation, including lower and upper probabilities, belief functions, possibility measures, and p-boxes.
Machine learning has mostly adopted the *credal set*, a set \(\mathcal{Q}\) of probability distributions that is typically closed and convex.
Roughly speaking, the less is known, the larger the set.
More formally, a credal set induces a lower and an upper probability for each event \(A\),

\[
\underline{p}(A) = \inf_{p \in \mathcal{Q}} p(A), \qquad \overline{p}(A) = \sup_{p \in \mathcal{Q}} p(A),
\]

and the gap between the two reflects how imprecise the available knowledge about \(A\) is.

Addressing this limitation of a single distribution is directly relevant to machine learning.
In supervised classification, a query instance \(x\) comes with a label from a finite set \(\mathcal{Y} = \{y_1, \ldots, y_K\}\), and the ideal prediction is the conditional distribution \(p(\cdot \mid x)\) on \(\mathcal{Y}\).
A standard probabilistic classifier is a map \(h \colon \mathcal{X} \to \mathbb{P}(\mathcal{Y})\) into the probability simplex and thus commits to a single distribution for every instance.
Such a prediction is subject to two kinds of uncertainty [4].
*Aleatoric* uncertainty is the randomness in the data itself: a blurry photo may be compatible with both dog and fox, and no amount of training data will change that.
*Epistemic* uncertainty is the learner's lack of knowledge about \(p(\cdot \mid x)\), like for the photo of a wolf from the introduction, and it shrinks as more data arrive.
The predicted distribution expresses the first kind but not the second, and this is exactly the lack of knowledge that imprecise probabilities are designed to represent.

A *credal predictor* therefore returns a credal set of candidates for \(p(\cdot \mid x)\) instead of a single distribution,

\[
H \colon \mathcal{X} \to 2^{\mathbb{P}(\mathcal{Y})}, \qquad x \mapsto \mathcal{Q} = H(x) \subseteq \mathbb{P}(\mathcal{Y}).
\]

Such a set expresses both kinds of uncertainty.
Its location in the simplex reflects aleatoric uncertainty, and its size, visible for instance in the gaps between lower and upper class probabilities, reflects epistemic uncertainty.
In the literature on imprecise probabilities, these two components are also known as *conflict* and *non-specificity*.

Credal sets are the focus of this post, but they are only one of the uncertainty representations supported by `probly`.
The package also supports alternatives such as second-order distributions, that is, distributions over probability distributions.
The figure below gives an overview.

{{< figure src="uncertainty-representations.png" caption="Uncertainty representations for classification (top) and regression (bottom), from a single outcome to second-order representations. The set of probability distributions in the fifth column is a credal set. Figure from [1]." >}}

## The probly package

`probly` organizes uncertainty-aware machine learning as a pipeline of four steps.
A *transformation* turns an existing model into an uncertainty-aware one, for example by replicating it into an ensemble. The result is not a wrapper around the model but again a native PyTorch, scikit-learn, or Flax model, so that an existing training loop can be reused. Post-hoc methods are applied to a model that is already trained, whereas all other methods require the transformed model to be trained.
A *representer* queries that model and returns a representation of its predictive uncertainty, e.g. a second-order distribution, a conformal prediction set, or a credal set.
Based on the representation, a *decider* can then provide a prediction and the attached uncertainty can be *quantified* by an uncertainty measure, e.g. based on the Shannon entropy.
Finally, *evaluation* assesses whether the resulting uncertainty is useful for a given task.
In total, the package provides more than 50 methods behind this interface.
To the best of our knowledge, `probly` is the first package that implements a range of credal methods for neural networks in machine learning, and it thereby complements the tools used in the imprecise probability community (as listed on the [SIPTA software page](https://sipta.org/info/software/)).

{{< figure src="workflow.png" caption="The four steps in probly: transform a model, represent its uncertainty, quantify it, decide, and evaluate [1]." >}}

## Imprecise probabilities in probly

In `probly`, imprecise probabilities are mainly supported in the form of credal sets, in each of the four steps of the pipeline. The following subsections describe the credal set representations, credal prediction methods, uncertainty quantification, evaluation, and decision-making with credal sets.

### Credal set representations

A credal set is in general an infinite set of distributions, so that any implementation requires a finite description.
`probly` currently provides six such descriptions for categorical distributions:

- `ConvexCredalSet`: the convex hull of finitely many distributions.
- `ProbabilityIntervalsCredalSet`: lower and upper class probabilities [5], \(\mathcal{Q} = \{p : \underline{p}(y) \le p(y) \le \overline{p}(y) \text{ for all } y \in \mathcal{Y}\}\).
- `DistanceBasedCredalSet`: a ball \(\mathcal{Q} = \{p : d(p, \hat{p}) \le r\}\) around a nominal distribution \(\hat{p}\), for example in total variation.
- `DirichletLevelSetCredalSet`: all distributions whose Dirichlet density is at least a given fraction of its maximum.
- `DiscreteCredalSet`: a finite set of distributions, without taking the convex hull.
- `SingletonCredalSet`: a single precise distribution, the degenerate case.

{{< figure src="credal-representations.png" caption="Four credal set representations in probly, drawn on the simplex of three classes." >}}

All of them expose `lower()` and `upper()` class probabilities, and all of them behave like arrays. In particular a batch of predictions is one object that can be indexed and sliced.

### Credal prediction methods

Credal sets are produced by credal predictors.
`probly` currently implements seven credal predictor methods from the recent literature, each consisting of a transformation of a base model and the corresponding representation and measure as described in the original paper.

- **Credal wrapper** [6] trains an ensemble of \(M\) models and takes the class-wise minimum and maximum of their predictions as probability intervals.
- **Credal ensembling** [7] uses the same ensemble, but keeps the \((1 - \alpha) M\) members closest to a representative distribution and constructs a credal set based on the convex hull.
- **Credal Bayesian deep learning** [8] trains one Bayesian neural network per prior from a finite set of priors and returns the convex hull of the resulting posterior predictions.
- **Credal nets** [9] change the output layer so that a single network predicts an interval per class directly.
- **Relative-likelihood credal prediction** [10] collects all plausible models, i.e., those whose relative likelihood is at least \(\alpha\), and takes the class-wise minimum and maximum of their predictions as probability intervals.
- **Efficient credal prediction** [11] builds intervals in the same spirit around a single trained model.
- **Conformalized credal sets** [12] calibrate the radius of a distance ball on data with known label distributions, which yields a coverage guarantee for \(p(\cdot \mid x)\).

As one example of such a method, consider credal ensembling [7].
In `probly`, the transformation `credal_ensembling` replicates a base classifier into an ensemble, and the corresponding representer returns a `ConvexCredalSet` for each query instance.

```
from probly.method import credal_ensembling
from probly.representer import representer

model = credal_ensembling(
    your_model, num_members=10, predictor_type="logit_classifier"
    )
train(model)  # train the ensemble members as usual
credal_set = representer(model, alpha=0.3).represent(x)
```

The figure below shows these credal sets for a single query instance of a synthetic three-class problem and three values of \(\alpha\).
For \(\alpha = 0\), the credal set is the convex hull of the predictions of all ensemble members.
For larger \(\alpha\), the members farthest from the mean prediction are discarded and the set becomes smaller.
For comparison, credal wrapper would instead return the interval envelope of the member predictions, which always contains this convex hull.

{{< figure src="credal-ensembling.png" caption="Credal ensembling [7] as an example of a credal predictor in probly, for one query instance of a synthetic three-class problem. Dots are the predictions of the ten ensemble members, and hollow dots are members discarded for the given α. The credal set is the convex hull of the remaining predictions." >}}

### Uncertainty quantification

Given a credal set, `probly` quantifies its uncertainty with measures from the imprecise probability literature.
Total uncertainty can, for example, be measured by the upper Shannon entropy [13] and decomposed in the way proposed by Abellán, Klir, and Moral [14],

\[
\underbrace{\overline{H}(\mathcal{Q})}_{\text{total}} = \underbrace{\underline{H}(\mathcal{Q})}_{\text{aleatoric}} + \underbrace{\overline{H}(\mathcal{Q}) - \underline{H}(\mathcal{Q})}_{\text{epistemic}},
\qquad
\overline{H}(\mathcal{Q}) = \sup_{p \in \mathcal{Q}} H(p), \quad \underline{H}(\mathcal{Q}) = \inf_{p \in \mathcal{Q}} H(p).
\]

In `probly`, this is the standard decomposition returned by the function `decompose`, which is implemented for the convex hull, probability interval, distance-based, and Dirichlet level set representations.
As an alternative, the generalized Hartley measure [15] is available as a measure of non-specificity.

### Evaluation with first-order data

A credal set should satisfy two competing criteria: it should contain the true distribution \(p(\cdot \mid x)\), and it should be as small as possible. The first is measured by coverage, the second by efficiency. Coverage cannot be computed on standard datasets, since they provide a single label per instance and not the distribution itself. `probly` therefore also provides an evaluation on first-order datasets (e.g., CIFAR-10H), in which each instance was labeled by many annotators, so that the empirical label distribution serves as a proxy for the ground-truth distribution.
On such data, both criteria can be evaluated,

\[
\text{coverage} = \mathbf{1}\big[\, p(\cdot \mid x) \in \mathcal{Q} \,\big],
\qquad
\text{efficiency} = 1 - \frac{1}{K} \sum_{k=1}^{K} \big( \overline{p}(y_k) - \underline{p}(y_k) \big),
\]

averaged over the test instances.
For convex hulls, coverage is decided by a linear feasibility problem, and for intervals by checking the bounds.

{{< figure src="first-order-evaluation.png" caption="Left: coverage and efficiency of a credal set, illustrated for three classes. Right: coverage and efficiency of six credal predictors on CIFAR-10H, where methods with a hyperparameter α trace a curve [1]." >}}

On CIFAR-10H, the results reveal a trade-off between the two criteria. The ensemble-based credal sets are small, but they contain the true label distribution for fewer than half of the images. The relative-likelihood methods allow efficiency to be traded for coverage in a controlled way, with efficient credal prediction reaching roughly 90% coverage at an efficiency of about 0.86.
Beyond coverage and efficiency, the paper evaluates credal predictors on standard benchmark tasks and compares them to other uncertainty methods. They perform well in particular where epistemic uncertainty matters. For example, in far out-of-distribution detection on ImageNet, credal prediction methods are among the best-performing methods.

### Decision-making with credal sets

Many applications require a class prediction in the end, which calls for a decision rule on top of a credal set.
`probly` currently provides two such rules: the barycenter, which reduces the set to a single distribution, and maximin, which selects the class with the highest lower probability.
For large credal sets, however, a single class is not always an adequate answer.
In the credal ensembling example above with \(\alpha = 0\), maximin selects the class dog on the basis of a lower probability of about 0.01, although each of the three classes is the most likely one for some ensemble member.
Set-valued decision rules such as maximality or E-admissibility [16] would return all three classes under 0-1 loss and thereby make this ambiguity explicit.
Adding such rules to `probly` is planned as future work.

## Outlook, installation, and links

The package is designed to be extensible and we welcome contributions such as a new representation, measure, or decision rule. These are areas in which the expertise of the imprecise probability community would be particularly valuable. We are always up for a discussion about how to improve `probly` and provide a [guide for adding a method](https://pwhofman.github.io/probly/latest/contributing/adding_a_method.html) in the documentation as well.

`probly` is available on PyPI:

```
pip install probly
```

Code, documentation, and the paper can be found here:

- Code: [github.com/pwhofman/probly](https://github.com/pwhofman/probly)
- Documentation and example gallery: [pwhofman.github.io/probly](https://pwhofman.github.io/probly)
- Paper: [openreview.net/forum?id=5tpJaR5P0v](https://openreview.net/forum?id=5tpJaR5P0v)

## References

[1] Paul Hofman, Clemens Damke, Timo Löhr, Santo M. A. R. Thies, Alireza Javanmardi, Valentin Margraf, Jakub Paplhám, Yusuf Sale, Eyke Hüllermeier & Maximilian Muschalik. *probly: Uncertainty-Aware Machine Learning.* In: 40th Conference on Neural Information Processing Systems (NeurIPS 2026), Track on Evaluations and Datasets, 2026.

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

## About the authors

*Paul Hofman* and *Timo Löhr* are researchers at the Chair of Artificial Intelligence and Machine Learning at LMU Munich and junior members of the Munich Center for Machine Learning (MCML).
