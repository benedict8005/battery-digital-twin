"""The source distribution carries the test suite and every repository file the tests read.

The release attaches the sdist beside the wheel, so someone who unpacks it should be able to
run ``python -m pytest`` there. setuptools adds ``test/test_*.py`` by itself but not
``conftest.py``, and none of the changelog, docs, scripts, workflows or issue forms that the
documentation and release tests check; ``MANIFEST.in`` adds them. This test builds the sdist
(without build isolation, so it needs no network) and compares it with the source tree.

The build runs on a copy of the tree without ``*.egg-info``: setuptools also ships every file
listed in an existing ``SOURCES.txt``, so a stale one left by an earlier build would hide a
missing ``MANIFEST.in`` entry.
"""

import pathlib
import shutil
import subprocess
import sys
import tarfile

import pytest

pytest.importorskip("build")
pytest.importorskip("setuptools")

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Directories shipped whole, and single files that the build or the tests read.
SHIPPED_DIRS = ["test", "docs", "scripts", ".github"]
SHIPPED_FILES = [
    "pyproject.toml",
    "MANIFEST.in",
    "README.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "ROADMAP.md",
    "requirements.txt",
    "requirements-dev.txt",
    "data/README.md",
]
# Generated or cached files that never belong in the sdist.
IGNORED_PARTS = {"__pycache__", ".pytest_cache", ".hypothesis", "_build"}


def _expected_files():
    expected = set(SHIPPED_FILES)
    for directory in SHIPPED_DIRS:
        for path in (ROOT / directory).rglob("*"):
            relative = path.relative_to(ROOT)
            if path.is_file() and not IGNORED_PARTS.intersection(relative.parts) and path.suffix != ".pyc":
                expected.add(relative.as_posix())
    return expected


@pytest.fixture(scope="module")
def sdist_files(tmp_path_factory):
    # Copy only what the sdist draws on, so local data or checkpoints are never copied.
    source = tmp_path_factory.mktemp("source")
    ignore = shutil.ignore_patterns("*.egg-info", *IGNORED_PARTS, "*.pyc")
    for directory in ["src", *SHIPPED_DIRS]:
        shutil.copytree(ROOT / directory, source / directory, ignore=ignore)
    for name in SHIPPED_FILES:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, source / name)
    outdir = tmp_path_factory.mktemp("sdist")
    subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(outdir), str(source)],
        check=True,
        capture_output=True,
    )
    (archive,) = outdir.glob("*.tar.gz")
    with tarfile.open(archive) as tar:
        names = [member.name for member in tar.getmembers() if member.isfile()]
    # Every member sits under one top-level directory such as battery_pinn-0.2.0/.
    return {name.split("/", 1)[1] for name in names}


def test_sdist_contains_conftest(sdist_files):
    assert "test/conftest.py" in sdist_files


def test_sdist_contains_every_file_the_tests_read(sdist_files):
    missing = sorted(_expected_files() - sdist_files)
    assert not missing, f"MANIFEST.in should add these files to the sdist: {missing}"


def test_sdist_contains_no_cached_or_built_files(sdist_files):
    stray = sorted(name for name in sdist_files if IGNORED_PARTS.intersection(name.split("/")) or name.endswith(".pyc"))
    assert not stray, f"the sdist should not carry generated files: {stray}"
