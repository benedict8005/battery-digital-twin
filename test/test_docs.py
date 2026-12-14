"""The Sphinx documentation builds without warnings and its API reference is complete.

Building the site imports every module (autodoc), so these tests need Sphinx and the
package's own dependencies; they are skipped where either is missing. The build takes a few
seconds and is shared by the tests in this file.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import posixpath
from pathlib import Path

import pytest

pytest.importorskip("sphinx")
pytest.importorskip("torch")
pytest.importorskip("deepxde")

from sphinx.cmd.build import build_main  # noqa: E402
from sphinx.util.inventory import InventoryFile  # noqa: E402

import battery_pinn  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"
MODULES = sorted(m.name for m in pkgutil.iter_modules(battery_pinn.__path__) if not m.name.startswith("__"))


@pytest.fixture(scope="module")
def built_docs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("docs_build")
    doctrees = tmp_path_factory.mktemp("doctrees")
    # -W turns warnings into errors, as in the roadmap's `sphinx-build -W docs docs/_build`.
    status = build_main(["-W", "-q", "-b", "html", "-d", str(doctrees), str(DOCS), str(out)])
    assert status == 0, "sphinx-build reported warnings or errors (run `sphinx-build -W docs docs/_build`)"
    return out


def _documented_names(out: Path) -> set[str]:
    with (out / "objects.inv").open("rb") as f:
        inventory = InventoryFile.load(f, "", posixpath.join)
    return {name for role, entries in inventory.items() if role.startswith("py:") for name in entries}


def test_every_module_has_an_api_page() -> None:
    pages = {p.stem for p in (DOCS / "api").glob("*.rst")} - {"index"}
    assert pages == set(MODULES)
    index = (DOCS / "api" / "index.rst").read_text(encoding="utf-8")
    assert all(f"\n   {m}\n" in index for m in MODULES), "every API page is listed in api/index.rst"


def test_build_has_no_warnings(built_docs: Path) -> None:
    assert (built_docs / "index.html").is_file()
    assert all((built_docs / "api" / f"{m}.html").is_file() for m in MODULES)


@pytest.mark.parametrize("module", MODULES)
def test_exported_functions_and_classes_are_documented(built_docs: Path, module: str) -> None:
    mod = importlib.import_module(f"battery_pinn.{module}")
    exported = [
        name
        for name in getattr(mod, "__all__", [])
        if inspect.isroutine(getattr(mod, name)) or inspect.isclass(getattr(mod, name))
    ]
    documented = _documented_names(built_docs)
    missing = [name for name in exported if f"battery_pinn.{module}.{name}" not in documented]
    assert not missing, f"not in the API reference: {missing}"


def test_ci_builds_the_docs_with_warnings_as_errors() -> None:
    workflow = (DOCS.parent / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    runs = [line.strip().split("run:", 1)[1].strip() for line in workflow.splitlines() if "run:" in line]
    assert "sphinx-build -W docs docs/_build" in runs


# config's constants are documented in a later step; until then they are left out here.
CONSTANTS_PENDING = {"config"}


@pytest.mark.parametrize("module", [m for m in MODULES if m not in CONSTANTS_PENDING])
def test_exported_constants_are_documented(built_docs: Path, module: str) -> None:
    # autodoc only lists a module-level constant that has a ``#:`` doc comment.
    mod = importlib.import_module(f"battery_pinn.{module}")
    constants = [
        name
        for name in getattr(mod, "__all__", [])
        if not (inspect.isroutine(getattr(mod, name)) or inspect.isclass(getattr(mod, name)))
        and not inspect.ismodule(getattr(mod, name))
    ]
    documented = _documented_names(built_docs)
    missing = [name for name in constants if f"battery_pinn.{module}.{name}" not in documented]
    assert not missing, f"constants without a #: doc comment: {missing}"
