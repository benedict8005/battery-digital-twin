"""Package metadata in ``pyproject.toml`` is complete and consistent.

These checks read ``pyproject.toml`` directly, so they run without building or installing
the package and without PyTorch or DeepXDE.
"""

import pathlib
import re
import sys

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10 only
    tomllib = pytest.importorskip("tomli")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
INIT = ROOT / "src" / "battery_pinn" / "__init__.py"


def _minimum_python():
    match = re.fullmatch(r">=\s*3\.(\d+)", PROJECT["requires-python"])
    assert match, f"requires-python should be a plain lower bound, got {PROJECT['requires-python']!r}"
    return int(match.group(1))


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "version",
        "description",
        "readme",
        "license",
        "authors",
        "requires-python",
        "keywords",
        "classifiers",
        "urls",
    ],
)
def test_core_metadata_field_is_present(field):
    assert PROJECT.get(field), f"[project].{field} is missing or empty"


def test_version_matches_package_dunder_version():
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', INIT.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, "battery_pinn/__init__.py should define __version__"
    assert match.group(1) == PROJECT["version"]


def test_readme_file_exists():
    assert (ROOT / PROJECT["readme"]).is_file()


def test_authors_have_name():
    assert all(author.get("name") for author in PROJECT["authors"])


def test_classifiers_are_unique_and_sorted_by_group():
    classifiers = PROJECT["classifiers"]
    assert len(classifiers) == len(set(classifiers))
    groups = [c.split(" :: ")[0] for c in classifiers]
    # Each top-level group appears as one contiguous block.
    seen = []
    for group in groups:
        if not seen or seen[-1] != group:
            assert group not in seen, f"classifier group {group!r} is split into several blocks"
            seen.append(group)


def test_python_classifiers_match_requires_python():
    minimum = _minimum_python()
    versions = sorted(
        int(m.group(1))
        for c in PROJECT["classifiers"]
        if (m := re.fullmatch(r"Programming Language :: Python :: 3\.(\d+)", c))
    )
    assert versions, "list at least one 'Programming Language :: Python :: 3.x' classifier"
    assert versions[0] == minimum, "the oldest Python classifier should equal the requires-python bound"
    assert versions == list(range(versions[0], versions[-1] + 1)), "Python classifiers should not skip a version"


def test_typed_classifier_matches_py_typed_marker():
    assert "Typing :: Typed" in PROJECT["classifiers"]
    assert (INIT.parent / "py.typed").is_file()


@pytest.mark.parametrize("label", ["Homepage", "Repository", "Issues", "Changelog"])
def test_project_url_is_https(label):
    url = PROJECT["urls"].get(label)
    assert url and url.startswith("https://"), f"[project.urls].{label} should be an https URL"


def test_changelog_url_points_at_a_file_in_the_repo():
    url = PROJECT["urls"]["Changelog"]
    match = re.search(r"/blob/main/(.+)$", url)
    assert match, "the changelog URL should link to a file on the main branch"
    assert (ROOT / match.group(1)).is_file()


def test_console_script_target_exists():
    target = PROJECT["scripts"]["battery-pinn"]
    module, _, func = target.partition(":")
    path = ROOT / "src" / pathlib.Path(*module.split(".")).with_suffix(".py")
    assert path.is_file()
    assert re.search(rf"^def {func}\(", path.read_text(encoding="utf-8"), re.MULTILINE)
