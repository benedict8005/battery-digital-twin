"""``.github/workflows/release.yml``: a pushed version tag publishes the changelog's notes.

GitHub only runs this workflow when a tag is pushed, so a mistake in it would surface at release
time. These tests read the file and check the steps that matter, without running anything.
"""

import os

import pytest

yaml = pytest.importorskip("yaml")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "release.yml")


@pytest.fixture(scope="module")
def workflow():
    with open(WORKFLOW, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def runs(workflow):
    """Every ``run`` command of the single release job, in order."""
    (job,) = workflow["jobs"].values()
    return [step["run"] for step in job["steps"] if "run" in step]


def _index(runs, needle):
    matches = [i for i, run in enumerate(runs) if needle in run]
    assert matches, f"no step runs {needle!r}"
    return matches[0]


def test_runs_only_for_version_tags(workflow):
    # PyYAML reads the bare key ``on`` as True.
    trigger = workflow.get("on", workflow.get(True))
    assert set(trigger) == {"push"}
    assert set(trigger["push"]) == {"tags"}
    assert trigger["push"]["tags"] == ["v*"]


def test_may_write_releases_and_nothing_more(workflow):
    assert workflow["permissions"] == {"contents": "write"}


def test_checks_the_tag_against_pyproject(runs):
    check = runs[_index(runs, "GITHUB_REF_NAME")]
    assert "pyproject.toml" in check
    assert '"v$VERSION"' in check
    assert "exit 1" in check


def test_refuses_a_tag_that_is_not_on_main(workflow, runs):
    (job,) = workflow["jobs"].values()
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    # A shallow clone has no history to compare against main.
    assert checkout["with"]["fetch-depth"] == 0
    check = runs[_index(runs, "merge-base --is-ancestor")]
    assert "git fetch --no-tags origin main" in check
    assert '"$GITHUB_SHA" FETCH_HEAD' in check
    assert "exit 1" in check


def test_notes_come_from_the_changelog_and_must_be_dated(runs):
    notes = runs[_index(runs, "scripts/release_notes.py")]
    assert '"$VERSION"' in notes
    assert "--released" in notes
    assert os.path.exists(os.path.join(ROOT, "scripts", "release_notes.py"))


def test_builds_and_checks_before_publishing(runs):
    tag_check = _index(runs, "GITHUB_REF_NAME")
    on_main = _index(runs, "merge-base --is-ancestor")
    notes = _index(runs, "scripts/release_notes.py")
    build = _index(runs, "python -m build")
    twine = _index(runs, "twine check --strict dist/*")
    publish = _index(runs, "gh release create")
    assert tag_check < on_main < notes < build < twine < publish


def test_installs_and_runs_the_wheel_before_publishing(runs):
    smoke = _index(runs, "dist/*.whl")
    install = runs[smoke]
    # A fresh virtual environment, so the checkout and the runner's packages play no part.
    assert "python -m venv" in install
    assert 'pip install "$(ls dist/*.whl)[dev]"' in install
    # The installed console script runs, including a command that computes something.
    assert 'battery-pinn" --help' in install
    assert 'battery-pinn" simulate' in install
    assert _index(runs, "twine check --strict dist/*") < smoke < _index(runs, "gh release create")


def test_runs_the_test_suite_against_the_wheel_before_publishing(workflow, runs):
    (job,) = workflow["jobs"].values()
    suite = _index(runs, "-m pytest")
    run = runs[suite]
    # The same fresh environment the wheel was installed into, not the runner's Python.
    assert '"$RUNNER_TEMP/wheel-env/bin/python" -m pytest' in run
    # Without the pythonpath setting from pyproject.toml the tests import the wheel, not src/.
    assert "-o pythonpath=" in run
    (step,) = [s for s in job["steps"] if s.get("run") == run]
    assert step["env"]["BATTERY_PINN_TEST_INSTALLED"] == "1"
    assert job["env"]["DDE_BACKEND"] == "pytorch"
    assert _index(runs, "dist/*.whl") < suite < _index(runs, "gh release create")


def test_release_uses_the_notes_and_attaches_the_distributions(runs):
    publish = runs[_index(runs, "gh release create")]
    notes = runs[_index(runs, "scripts/release_notes.py")]
    notes_file = notes.split(">", 1)[1].strip()
    assert f"--notes-file {notes_file}" in publish
    assert "dist/*" in publish
    assert "--verify-tag" in publish
