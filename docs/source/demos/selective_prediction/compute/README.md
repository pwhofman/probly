# How the selective prediction demo's data is made

The demo (`../assets/`) shows an ensemble that classifies handwritten digits and abstains where it is too uncertain. It
is a prototype for the look: it has no page in the docs yet.

- `compute.py` trains 5 small networks on 1,000 MNIST images, so that they make some mistakes, fits probly's selectors
  on 2,000 calibration images for a grid of targets, and writes `../assets/data.js` for 4,000 test images.
- `preview.py` inlines the assets into one page, `cache/preview.html`, that opens directly in a browser.

From the repository's root:

```bash
uv run python docs/source/demos/selective_prediction/compute/compute.py
uv run python docs/source/demos/selective_prediction/compute/preview.py
```

`../assets/data.js` contains MNIST images. It is not in the repository until MNIST's license is checked.

The uncertainties are the entropy (total), its mean over the networks (aleatoric) and their difference (epistemic), the
decomposition of the log loss. Errors are counted with the zero-one loss.
