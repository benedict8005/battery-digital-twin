"""``scripts/release_notes.py``: one version's notes from ``docs/CHANGELOG.md``."""

import importlib.util
import os

import pytest

import battery_pinn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "release_notes.py")
CHANGELOG = os.path.join(ROOT, "docs", "CHANGELOG.md")

SAMPLE = """# Changelog

Intro text.

## 0.2.0 (unreleased)

Newer notes.

## 0.1.0 (2027-01-15)

**Section.** First line.
Second line.

### Detail

Kept, since only `## ` ends a section.

## Before 0.1.0

History.
"""


@pytest.fixture(scope="module")
def rn():
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_section_body_without_heading(rn):
    body = rn.release_notes(SAMPLE, "0.1.0")
    assert body.startswith("**Section.** First line.")
    assert body.endswith("Kept, since only `## ` ends a section.")
    assert "### Detail" in body
    assert "History." not in body and "Newer notes." not in body


def test_note_is_returned(rn):
    assert rn.find_section(SAMPLE, "0.1.0")[0] == "2027-01-15"
    assert rn.find_section(SAMPLE, "0.2.0") == ("unreleased", "Newer notes.")


def test_version_must_match_exactly(rn):
    with pytest.raises(rn.ReleaseNotesError, match="no '## 0.1' section"):
        rn.release_notes(SAMPLE, "0.1")


def test_released_flag_refuses_unreleased_section(rn):
    assert rn.release_notes(SAMPLE, "0.2.0") == "Newer notes."
    with pytest.raises(rn.ReleaseNotesError, match="still marked '\\(unreleased\\)'"):
        rn.release_notes(SAMPLE, "0.2.0", released=True)
    assert rn.release_notes(SAMPLE, "0.1.0", released=True)


def test_empty_and_duplicate_sections_are_errors(rn):
    with pytest.raises(rn.ReleaseNotesError, match="empty"):
        rn.release_notes("## 1.0.0\n\n## 0.9.0\n\nx\n", "1.0.0")
    with pytest.raises(rn.ReleaseNotesError, match="more than one section"):
        rn.release_notes("## 1.0.0\n\na\n\n## 1.0.0\n\nb\n", "1.0.0")


def test_main_prints_notes_and_exit_codes(rn, tmp_path, capsys):
    path = tmp_path / "CHANGELOG.md"
    path.write_text(SAMPLE, encoding="utf-8")
    assert rn.main(["0.1.0", "--changelog", str(path)]) == 0
    assert capsys.readouterr().out.startswith("**Section.**")
    assert rn.main(["9.9.9", "--changelog", str(path)]) == 1
    assert "no '## 9.9.9' section" in capsys.readouterr().err
    assert rn.main(["0.2.0", "--changelog", str(path), "--released"]) == 1


def test_project_version_matches_package(rn):
    assert rn.project_version() == battery_pinn.__version__


def test_changelog_has_notes_for_the_current_version(rn):
    """The real changelog must carry a section for the version about to be released."""
    with open(CHANGELOG, encoding="utf-8") as fh:
        text = fh.read()
    body = rn.release_notes(text, battery_pinn.__version__)
    # The notes cover each roadmap area of the first release.
    for topic in ("Quality gates", "Independent physics check", "Data validation", "Public API", "Packaging"):
        assert f"**{topic}" in body
