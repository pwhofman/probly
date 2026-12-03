# How the Milton demo's data is made

The Milton demo (`../assets/`: `demo.js`, `demo.css` and `data.js`) shows WeatherNext's runs of
Hurricane Milton, initialized on 7 October 2024, 00 UTC, over four days, and what probly makes of
their uncertainty: the split into aleatoric and epistemic uncertainty, with probly's
`SecondOrderVarianceDecomposition`. The data is computed once, by hand, and committed; the page only
looks values up.

**Which runs are real.** The demo shows WeatherNext Cyclones, 32 runs of each of its four models,
rolled out by `run_full.py` (`mock: false` in `data.js`). `mock_runs.py` makes up placeholder runs
around Milton's real track, for working on the page without a GPU. Milton's observed track and
landfall (IBTrACS) and the coastlines (Natural Earth) are real.

| File | What it does | Environment |
|---|---|---|
| `run_full.py` | Start here: downloads WeatherNext's public files, rolls out the runs, and writes `../assets/data.js`. Its docstring says what to install and what it needs. | WeatherNext's, with probly |
| `forecast.py` | Rolls out WeatherNext's runs of Milton through probly's `WeatherNextPredictor` and `representer`: `results/<model>/<checkpoint>/member_<seed>.nc`. | WeatherNext's, with probly |
| `pack.py` | Writes `../assets/data.js` from the runs; a model without runs keeps its real runs from `data.js`, or else gets mock runs. | WeatherNext's, or probly's with xarray |
| `mock_runs.py` | The mock runs; run alone, it writes `../assets/data.js` with mock runs only. | probly's |
| `common.py` | What the scripts share: the map, the places, the observed track, the data's format. | probly's |
| `preview.py` | Inlines the assets into one page, `cache/preview.html`, to look at the demo without the docs. | any |
| `fallback.py` | Photographs the demo in the preview for its fallback image, `../../../_static/demos/milton.png`, shown without JavaScript and on the Demos page. Run it when the demo or its data changed. | probly's, with Playwright |

## Run

From the repository's root, in one environment with probly, JAX and WeatherNext (the script's
docstring says how to set it up):

```bash
python docs/source/demos/milton/compute/run_full.py --check  # two steps of one run, to test the setup
python docs/source/demos/milton/compute/run_full.py  # the runs: a GPU with 80 GB (an H100 or larger)
python docs/source/demos/milton/compute/preview.py  # then open cache/preview.html
```

`--runs 8` rolls out 8 runs per model instead of 32, in a quarter of the time, but then more of the
epistemic share comes by chance (about 10% instead of 2%). A larger `--runs` later keeps the runs
already saved and only adds the new ones. With `--also full_2022`, the script
also rolls out the four models as trained on data through 2022 into `results/full_2022`, after the
demo's data is written: they are not in the demo, but compare the epistemic uncertainty of models
trained with one year less of data.

The script downloads what it needs into `cache/weathernext`, writes its runs to `results/full` as
they are done, skips what already exists when restarted, and writes `../assets/data.js` at the end;
it stops with an error if its runs did not make it into the data. `results/` and `cache/` are not part of the repository;
commit `../assets/data.js`, and then the fallback image. To pack the runs again without rolling them
out, and to photograph the demo:

```bash
uv run --with xarray --with h5netcdf --with h5py python docs/source/demos/milton/compute/pack.py
uv run --with playwright playwright install chromium  # once
uv run --with playwright python docs/source/demos/milton/compute/fallback.py
```

## The data

`data.js` sets `window.PROBLY_DEMO_MILTON`: the lead times (every 6 hours, 0 to 96 hours), the
coastlines, the places, Milton's observed track, and per model (`full`), with `mock` saying whether
its runs are placeholders. Fields are bytes, value times the model's `scales` (wind up to 85 m/s,
the total uncertainty up to 25.5 m/s); `pack.py` warns when a value does not fit.

- `fields`: per lead time, the grid's values as bytes in base64 (rows north to south): one run's
  wind (`single`), the runs' mean, the share of runs with tropical-storm-force wind (`gale`), the total
  uncertainty (`spread`, the standard deviation of the runs), the epistemic share of its variance
  (`epistemic`), the runs' 5% and 95% quantiles (`lower`, `upper`) and, where there is one, what
  happened (`truth`);
- `run_fields`: the runs' wind near the storm, per lead time a window of `rows` x `cols` cells
  around where any run has tropical-storm-force wind, with a cell to spare (`origins`: its first
  row and column), in two `layers`: the first run's wind (`first`) and the most wind of any run
  (`most`), for the outlines of One run and of the other views, however many runs there are;
- `tracks`: every run's track (the lowest sea-level pressure near its last position) and where it
  comes ashore in Florida;
- `places`: every run's wind at the demo's places, with the aleatoric and epistemic variance.

What happened to the wind is still missing for the real runs: the targets in WeatherNext's public
data are ECMWF's HRES forecast from the same start, not observations. The observed wind will come
from a reanalysis (ERA5).
