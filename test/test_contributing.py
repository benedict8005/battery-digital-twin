"""CONTRIBUTING.md stays in step with the CI workflow and the repository.

The guide lists the checks a change must pass; these tests make sure CI really runs each of
them, and that the files and tests the guide points to exist.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
WORKFLOW = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")


def _section(heading):
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", GUIDE, flags=re.M | re.S)
    assert match, f"CONTRIBUTING.md has no '## {heading}' section"
    return match.group(1)


def _check_commands():
    block = re.search(r"```bash\n(.*?)```", _section("Checks every change must pass"), flags=re.S)
    assert block, "the checks section should list its commands in a bash block"
    return [line.strip() for line in block.group(1).splitlines() if line.strip()]


def _workflow_commands():
    """Commands from the workflow's ``run:`` steps, one per line, with ``run:`` removed."""
    commands = []
    for line in WORKFLOW.splitlines():
        stripped = line.strip()
        if stripped.startswith("- run:") or stripped.startswith("run:"):
            stripped = stripped.split("run:", 1)[1].strip()
        if stripped and stripped != "|":
            commands.append(stripped)
    return commands


def test_guide_lists_lint_type_check_and_tests():
    assert _check_commands() == ["ruff check .", "ruff format --check .", "mypy", "python -m pytest -q"]


def test_ci_runs_every_listed_check():
    ran = _workflow_commands()
    for command in _check_commands():
        assert any(line == command or line.startswith(command + " ") for line in ran), (
            f"CONTRIBUTING.md asks for `{command}` but .github/workflows/tests.yml never runs it"
        )


def test_referenced_tests_and_files_exist():
    paths = set(re.findall(r"`((?:test|src|data|docs|\.github)/[^`\s]+)`", GUIDE))
    assert paths, "expected the guide to point at some files"
    for path in sorted(paths):
        assert (ROOT / path).exists(), f"CONTRIBUTING.md mentions {path}, which does not exist"


def test_relative_links_resolve():
    for target in re.findall(r"\]\(([^)#]+)\)", GUIDE):
        if "://" in target:
            continue
        assert (ROOT / target).exists(), f"CONTRIBUTING.md links to {target}, which does not exist"


def test_branch_naming_matches_roadmap_convention():
    assert "roadmap/<issue-number>-<short-name>" in _section("Pull requests")


def test_release_steps_match_the_release_workflow():
    """Each command the guide says the release workflow runs is really run there."""
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    commands = re.findall(r"`(battery-pinn [^`]+)`", _section("Releasing"))
    assert commands, "the releasing section should name the commands run against the wheel"
    for command in commands:
        args = command.split(" ", 1)[1]
        assert f'/bin/battery-pinn" {args}' in release, (
            f"CONTRIBUTING.md says the release runs `{command}`, but release.yml does not"
        )
