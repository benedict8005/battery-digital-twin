"""Checks that only make sense when the suite runs against an installed wheel.

CI builds the wheel, installs it in a fresh environment and runs the whole suite with
``BATTERY_PINN_TEST_INSTALLED=1`` and pytest's ``pythonpath`` setting cleared, so the
package is imported from ``site-packages`` instead of ``src/``. These tests confirm that
this really happened and that the wheel carries everything the source tree has. In an
ordinary run from a checkout they are skipped.
"""

import importlib.metadata
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_PACKAGE = ROOT / "src" / "battery_pinn"

pytestmark = pytest.mark.skipif(
    os.environ.get("BATTERY_PINN_TEST_INSTALLED") != "1",
    reason="only when testing an installed wheel (set BATTERY_PINN_TEST_INSTALLED=1)",
)


@pytest.fixture(scope="module")
def installed():
    import battery_pinn

    return pathlib.Path(battery_pinn.__file__).resolve().parent


def test_package_is_imported_from_the_installation_not_the_checkout(installed):
    assert SRC_PACKAGE.resolve() != installed
    assert SRC_PACKAGE.resolve() not in installed.parents
    assert "site-packages" in installed.parts or "dist-packages" in installed.parts


def test_wheel_contains_every_source_module(installed):
    expected = {p.name for p in SRC_PACKAGE.glob("*.py")}
    shipped = {p.name for p in installed.glob("*.py")}
    assert expected - shipped == set()


def test_wheel_ships_the_py_typed_marker(installed):
    assert (installed / "py.typed").is_file()


def test_distribution_version_matches_the_package():
    import battery_pinn

    assert importlib.metadata.version("battery-pinn") == battery_pinn.__version__


def test_console_script_points_at_the_cli():
    scripts = importlib.metadata.entry_points(group="console_scripts")
    (entry,) = [ep for ep in scripts if ep.name == "battery-pinn"]
    assert entry.value == "battery_pinn.cli:run"
    assert callable(entry.load())
