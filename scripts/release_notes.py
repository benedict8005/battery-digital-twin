#!/usr/bin/env python
"""Print one version's release notes from ``docs/CHANGELOG.md``.

A version's section starts at a heading ``## VERSION`` (optionally followed by a note in
brackets, such as ``## 0.1.0 (2027-01-15)`` or ``## 0.1.0 (unreleased)``) and runs up to the
next ``## `` heading. The heading itself is not printed, so the output can be pasted straight
into a GitHub release.

Usage::

    python scripts/release_notes.py              # the version in pyproject.toml
    python scripts/release_notes.py 0.1.0
    python scripts/release_notes.py 0.1.0 --released   # also fail if still marked unreleased

Exits with 1 and a message on stderr when the version has no section, its section is empty,
or (with ``--released``) its heading does not carry a release date such as ``(2027-01-15)``:
a heading that still says "unreleased", has no note, has a note that is not a valid
``YYYY-MM-DD`` date, or has a date later than today (UTC) is refused, so a release cannot go
out with an undated heading or a mistyped year.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHANGELOG = os.path.join(ROOT, "docs", "CHANGELOG.md")
PYPROJECT = os.path.join(ROOT, "pyproject.toml")

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_HEADING = re.compile(r"^## (?P<version>\S+)(?:\s+\((?P<note>[^)]*)\))?\s*$")


class ReleaseNotesError(Exception):
    """The changelog has no usable section for the requested version."""


def project_version(pyproject: str = PYPROJECT) -> str:
    """Return ``[project].version`` from ``pyproject.toml``."""
    with open(pyproject, "rb") as fh:
        return str(tomllib.load(fh)["project"]["version"])


def find_section(text: str, version: str) -> tuple[str | None, str]:
    """Return ``(note, body)`` for ``version``: the bracketed heading note and the stripped body.

    Raises :class:`ReleaseNotesError` when the version has no ``## VERSION`` heading or when
    its section has no text.
    """
    lines = text.splitlines()
    start = None
    note = None
    for i, line in enumerate(lines):
        match = _HEADING.match(line)
        if match and match.group("version") == version:
            if start is not None:
                raise ReleaseNotesError(f"version {version} has more than one section in the changelog")
            start, note = i + 1, match.group("note")
    if start is None:
        raise ReleaseNotesError(f"no '## {version}' section in the changelog")
    end = len(lines)
    for j in range(start, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    body = "\n".join(lines[start:end]).strip()
    if not body:
        raise ReleaseNotesError(f"the changelog section for {version} is empty")
    return note, body


def release_notes(text: str, version: str, released: bool = False, today: datetime.date | None = None) -> str:
    """Return the release notes for ``version``; with ``released``, refuse an unreleased section.

    ``today`` is the date a release date may not be later than; it defaults to today in UTC,
    which is the date the release workflow runs on.
    """
    note, body = find_section(text, version)
    if released:
        if note is not None and "unreleased" in note.lower():
            raise ReleaseNotesError(f"the changelog section for {version} is still marked '({note})'")
        if release_date(note) is None:
            shown = "no date" if note is None else f"'({note})'"
            raise ReleaseNotesError(
                f"the changelog heading for {version} has {shown}; write the release date as '## {version} (YYYY-MM-DD)'"
            )
        limit = today if today is not None else datetime.datetime.now(datetime.timezone.utc).date()
        date = release_date(note)
        if date is not None and date > limit:
            raise ReleaseNotesError(
                f"the changelog heading for {version} is dated {date.isoformat()}, after today ({limit.isoformat()});"
                " write the day the release is tagged"
            )
    return body


def release_date(note: str | None) -> datetime.date | None:
    """Return the heading note as a date when it is exactly a valid ``YYYY-MM-DD``, else ``None``."""
    if note is None or not _DATE.fullmatch(note):
        return None
    try:
        return datetime.date.fromisoformat(note)
    except ValueError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="version to print (default: the one in pyproject.toml)")
    parser.add_argument("--changelog", default=CHANGELOG, help="changelog file (default: docs/CHANGELOG.md)")
    parser.add_argument(
        "--released",
        action="store_true",
        help="fail unless the section heading carries a YYYY-MM-DD release date that is not in the future",
    )
    args = parser.parse_args(argv)
    version = args.version or project_version()
    with open(args.changelog, encoding="utf-8") as fh:
        text = fh.read()
    try:
        notes = release_notes(text, version, released=args.released)
    except ReleaseNotesError as exc:
        print(f"release_notes: {exc}", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
