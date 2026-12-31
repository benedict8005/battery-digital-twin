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

## 0.1.0 (2026-01-15)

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
    assert rn.find_section(SAMPLE, "0.1.0")[0] == "2026-01-15"
    assert rn.find_section(SAMPLE, "0.2.0") == ("unreleased", "Newer notes.")


def test_version_must_match_exactly(rn):
    with pytest.raises(rn.ReleaseNotesError, match="no '## 0.1' section"):
        rn.release_notes(SAMPLE, "0.1")


def test_released_flag_refuses_unreleased_section(rn):
    assert rn.release_notes(SAMPLE, "0.2.0") == "Newer notes."
    with pytest.raises(rn.ReleaseNotesError, match="still marked '\\(unreleased\\)'"):
        rn.release_notes(SAMPLE, "0.2.0", released=True)
    assert rn.release_notes(SAMPLE, "0.1.0", released=True)


@pytest.mark.parametrize(
    ("heading", "message"),
    [
        ("## 1.0.0", "has no date"),
        ("## 1.0.0 (soon)", "has '\\(soon\\)'"),
        ("## 1.0.0 (2027-1-5)", "has '\\(2027-1-5\\)'"),
        ("## 1.0.0 (2027-02-30)", "has '\\(2027-02-30\\)'"),
        ("## 1.0.0 (released 2027-01-15)", "has '\\(released 2027-01-15\\)'"),
    ],
)
def test_released_flag_requires_a_valid_date(rn, heading, message):
    text = f"{heading}\n\nNotes.\n"
    assert rn.release_notes(text, "1.0.0") == "Notes."
    with pytest.raises(rn.ReleaseNotesError, match=message + ".*'## 1.0.0 \\(YYYY-MM-DD\\)'"):
        rn.release_notes(text, "1.0.0", released=True)


def test_released_flag_refuses_a_date_after_today(rn):
    """A mistyped year such as 2062 for 2026 would otherwise be published as the release date."""
    import datetime

    text = "## 1.0.0 (2026-12-24)\n\nNotes.\n"
    assert rn.release_notes(text, "1.0.0", released=True, today=datetime.date(2026, 12, 24)) == "Notes."
    assert rn.release_notes(text, "1.0.0", released=True, today=datetime.date(2027, 1, 2)) == "Notes."
    with pytest.raises(rn.ReleaseNotesError, match="dated 2026-12-24, after today \\(2026-12-23\\)"):
        rn.release_notes(text, "1.0.0", released=True, today=datetime.date(2026, 12, 23))
    # Without --released the date is not checked at all.
    assert rn.release_notes(text, "1.0.0", today=datetime.date(2000, 1, 1)) == "Notes."


def test_main_refuses_a_future_date(rn, tmp_path, capsys):
    path = tmp_path / "CHANGELOG.md"
    path.write_text("## 1.0.0 (9999-12-31)\n\nNotes.\n", encoding="utf-8")
    assert rn.main(["1.0.0", "--changelog", str(path)]) == 0
    capsys.readouterr()
    assert rn.main(["1.0.0", "--changelog", str(path), "--released"]) == 1
    assert "dated 9999-12-31, after today" in capsys.readouterr().err


def test_release_date_parses_only_iso_dates(rn):
    import datetime

    assert rn.release_date("2026-10-19") == datetime.date(2026, 10, 19)
    for note in (None, "unreleased", "2026-13-01", "2026-10-19 ", "19-10-2026", "２０２６-10-19"):
        assert rn.release_date(note) is None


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
    assert "still marked '(unreleased)'" in capsys.readouterr().err
    assert rn.main(["0.1.0", "--changelog", str(path), "--released"]) == 0


def test_project_version_matches_package(rn):
    assert rn.project_version() == battery_pinn.__version__


def test_changelog_has_notes_for_the_current_version(rn):
    """The real changelog must carry a section for the version about to be released."""
    with open(CHANGELOG, encoding="utf-8") as fh:
        text = fh.read()
    body = rn.release_notes(text, battery_pinn.__version__)
    # The notes cover each roadmap area of the release.
    for topic in ("Quality gates", "Independent physics check", "Data validation", "Public API", "Packaging"):
        assert f"**{topic}" in body


def _version_headings(rn, text):
    """``(version, note)`` for every ``## VERSION`` heading whose version starts with a digit."""
    found = []
    for line in text.splitlines():
        match = rn._HEADING.match(line)
        if match and match.group("version")[0].isdigit():
            found.append((match.group("version"), match.group("note")))
    return found


def test_current_version_is_the_newest_section(rn):
    """Sections run newest first, and the version about to be released is on top."""
    with open(CHANGELOG, encoding="utf-8") as fh:
        headings = _version_headings(rn, fh.read())
    versions = [tuple(int(part) for part in version.split(".")) for version, _ in headings]
    assert headings[0][0] == battery_pinn.__version__
    assert versions == sorted(versions, reverse=True)
    assert len(set(versions)) == len(versions)


def test_released_0_1_0_keeps_its_section(rn):
    """0.1.0 was tagged on 2026-10-19, so its section is dated and the next version is newer."""
    with open(CHANGELOG, encoding="utf-8") as fh:
        text = fh.read()
    assert rn.find_section(text, "0.1.0")[0] == "2026-10-19"
    assert rn.release_notes(text, "0.1.0", released=True)
    assert battery_pinn.__version__ != "0.1.0"


def test_dated_sections_have_valid_dates_newest_first(rn):
    """Every released section carries a real date, and the dates never go up further down."""
    with open(CHANGELOG, encoding="utf-8") as fh:
        headings = _version_headings(rn, fh.read())
    dates = []
    for version, note in headings:
        if note is not None and "unreleased" in note.lower():
            continue
        date = rn.release_date(note)
        assert date is not None, f"{version} has heading note {note!r}, expected YYYY-MM-DD"
        dates.append(date)
    assert dates, "at least one released version is expected"
    assert dates == sorted(dates, reverse=True)
