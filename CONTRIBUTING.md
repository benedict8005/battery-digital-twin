# Contributing

Thanks for taking an interest in the battery PINN digital twin. This page explains how to set up a
development copy, which checks a change has to pass, and how pull requests are organised.

## Setting up

You need Python 3.10 or newer. From the folder that contains `pyproject.toml`:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The `dev` extra installs the test, lint, type-check and build tools, and every other optional
extra. On a machine without a GPU you can install the CPU-only PyTorch build first
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`) to avoid downloading the
CUDA runtime; the editable install then keeps it.

No data download is needed for development. The tests use tiny synthetic fixtures, and the
synthetic demo (`python -m battery_pinn demo`) generates its own data.

## Checks every change must pass

These are the same checks the CI workflow (`.github/workflows/tests.yml`) runs:

```bash
ruff check .
ruff format --check .
mypy
python -m pytest -q
```

The whole suite runs in about a minute on an ordinary CPU. Tests that need PyTorch or
DeepXDE are skipped when those are not installed, and CI also runs the suite without them, so
a test that imports `torch` must skip cleanly in that case.

The core modules (`config`, `data`, `etl`, `nasa_mat`, `interpolation`, `ocv`, `physics`) and
`device` are checked with strict mypy settings (see `[tool.mypy]` in `pyproject.toml`), so new
functions there need full type hints. Public functions in the core modules also need a short
docstring, which `test/test_docstrings.py` checks. Anything a module exports belongs in its `__all__`, which
`test/test_public_api.py` keeps consistent.

To check a change against the installed wheel rather than `src/`, follow the steps under
"Tests" in the README.

## Ground rules

- **No training or benchmarking in tests.** Tests use small synthetic data and finish in
  seconds. Where a test needs a model, stub it or use a very short run on a handful of points.
- **Do not change what the training or evaluation code computes** as a side effect of other
  work. If an interface has to change, first add a test that pins the current behaviour, in its
  own commit, then make the change.
- **Keep the package free of Spark, MLflow and Databricks imports.**
  `test/test_no_spark_mlflow.py` enforces this.
- **Never commit data or checkpoints.** Raw and processed datasets, `.mat` files and `.pt`
  checkpoints are git-ignored; see `data/README.md` for where they go.

## Pull requests

Planned work is listed in [ROADMAP.md](ROADMAP.md), with one GitHub issue per roadmap task.
Larger tasks are delivered in pieces: each piece is its own branch and pull request, named
`roadmap/<issue-number>-<short-name>`, based on the latest `main`.

- Keep each commit to one self-contained change that passes the checks above, with a short
  subject line in the imperative ("Add …", "Fix …").
- Add or update tests with the change, and update the README or `docs/` when behaviour visible
  to users changes.
- Reference the issue in the description with `Refs #N`. Use `Closes #N` only in the pull
  request that meets the issue's "Done when" line in full.

## Releasing

Releases are made by the maintainer from `main`. Replace `unreleased` in the version's heading
in `docs/CHANGELOG.md` with the release date as `YYYY-MM-DD` (the day the tag is pushed, never
a later day), check the notes with `python scripts/release_notes.py --released`, and push a tag
`v` plus the version in `pyproject.toml` (for example `v0.2.0`). The workflow in
`.github/workflows/release.yml` then checks that the tag matches the version and points at a
commit on `main`, builds the sdist and wheel, installs the wheel in a fresh environment and runs
`battery-pinn --help` and `battery-pinn simulate --json` with it, runs the whole test suite
against the installed wheel, and only then publishes a GitHub release with that changelog section as its notes and the distributions attached. If any
of these steps fails, nothing is published; fix the cause, delete the tag and push it again.

## Reporting bugs and asking for features

Please use the issue templates on GitHub. For a bug, include the command you ran, the full
output (or the `error:` line and the exit code), your operating system and your Python, PyTorch
and DeepXDE versions. `python -m battery_pinn --help` and `pip show battery-pinn` give most of
this.

By contributing you agree that your work is released under the project's
[MIT License](LICENSE).
