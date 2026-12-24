# How the selective prediction demo's data is made

The demo (`../assets/`) shows an ensemble that classifies satellite photos and abstains where it is too uncertain. Its
page in the docs is `../index.rst`. The data is computed once, by hand, and committed; the page only looks values up.

- `compute.py` makes five networks out of a ResNet-18 pretrained on ImageNet with probly's `ensemble`, and trains them on
  1,000 of EuroSAT's 27,000 photos, without its highways. It predicts 10,000 others, fits probly's selectors on 5,000 of
  them for a grid of targets (the risk rule with both of its methods, Learn then Test and SGR), and writes
  `../assets/data.js` for the other 5,000, and for 1,000 highways and 1,000 blood cells, the unfamiliar photos.
- `preview.py` inlines the assets into one page, `cache/preview.html`, that opens directly in a browser.
- `fallback.py` photographs the demo in the preview for its fallback image,
  `../../../_static/demos/selective_prediction.png`, shown without JavaScript and on the Demos page. Run it when the demo
  or its data changed.

From the repository's root:

```bash
uv run python docs/source/demos/selective_prediction/compute/compute.py
uv run python docs/source/demos/selective_prediction/compute/preview.py
uv run --with playwright playwright install chromium  # once
uv run --with playwright python docs/source/demos/selective_prediction/compute/fallback.py
```

`compute.py` uses the GPU if there is one: under a minute on an RTX 3070. `--device cpu` runs it without one, in about
20 minutes on 16 threads, and gives other numbers, most of all for the unfamiliar photos (it answered 10% instead of 2% of
the blood cells at a risk of at most 2%). `--batch-size` lowers the memory that predicting needs.
EuroSAT (95 MB), BloodMNIST (35 MB) and the pretrained weights are downloaded once.

**Few photos to train on.** With 1,000 photos the ensemble is wrong on 3.7% of the test photos, so that there is something
to abstain on.

**The uncertainties** are the entropy (total), its mean over the networks (aleatoric) and their difference (epistemic),
the decomposition of the log loss. Errors are counted with the zero-one loss. The rules are fitted on the uncertainties
and errors directly, so that the networks do not run again for each of them.

**The unfamiliar photos** take no part in fitting the rules, and no number but their own counts them.

**The photos** in `../assets/data.js` and in the fallback image are from
[EuroSAT](https://github.com/phelber/EuroSAT) (MIT License, copyright (c) 2023 Patrick Helber; they contain modified
Copernicus Sentinel data) and [BloodMNIST](https://doi.org/10.5281/zenodo.10519652) (CC BY 4.0). The licenses are in
`../assets/LICENSE-photos.txt`.
