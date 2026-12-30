# Contributing to LossRoute

A good starting point is a small example where two reductions agree on a scalar and disagree on at least one target. Please include the intended objective, array shapes, mask convention, weight layout and an explicit control. For backend-specific observations, record package versions, precision and the device.

Use synthetic data and share the smallest example you can. Remove private names, prompts, records and local paths from reports. Check whether a difference is an intentional choice of objective before reporting a framework bug.

## Local checks

Use a virtual environment and Python 3.10 or later. These commands exercise the dependency-free implementation and skip unavailable framework integrations.

```sh
python -m pip install -e .
python -m pip install "pytest>=8.2" pytest-cov mypy ruff build
python -m pytest -q
ruff check src examples research tests tools
ruff format --check src examples research tests tools
mypy
```

For the optional Torch and Keras checks, install both libraries and select a backend before running the suite.

```sh
python -m pip install '.[keras,torch]'
KERAS_BACKEND=torch python -m pytest -q --cov=lossroute --cov-branch
```

Keep framework imports lazy. Add a passing control for each new diagnostic. For changes to the report template, exercise light and dark modes, narrow screens, keyboard navigation, the download and a report with an inconclusive case. The viewer should work from a local file with networking disabled.

The raw measurements under `research/results` are versioned evidence. Reproduce them in a separate directory with [the experiment instructions](docs/evidence.md#regenerate-the-gallery). Document any changed environment or input alongside a refreshed result.

## Build

```sh
python -m build
python tools/build_zipapp.py
python -I dist/lossroute.pyz demo --html dist/demo.html
```

The single-file CLI contains the Python sources, viewer and license. Its file ordering and timestamps are fixed. The wheel uses the same package and declares no mandatory runtime dependencies.

Contributions are distributed under [AGPL-3.0-only](LICENSE).
