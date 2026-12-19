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
or (with ``--released``) its heading still says "unreleased".
"""

from __future__ import annotations

import argparse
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


def release_notes(text: str, version: str, released: bool = False) -> str:
    """Return the release notes for ``version``; with ``released``, refuse an unreleased section."""
    note, body = find_section(text, version)
    if released and note is not None and "unreleased" in note.lower():
        raise ReleaseNotesError(f"the changelog section for {version} is still marked '({note})'")
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="version to print (default: the one in pyproject.toml)")
    parser.add_argument("--changelog", default=CHANGELOG, help="changelog file (default: docs/CHANGELOG.md)")
    parser.add_argument("--released", action="store_true", help="fail if the section is marked unreleased")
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
