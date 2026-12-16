"""The physics page of the documentation agrees with the code it describes.

Needs neither Sphinx nor PyTorch: the page is read as text, and its examples use only
``config`` and the NumPy finite-difference solver.
"""

from __future__ import annotations

import doctest
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from battery_pinn import config

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "physics.rst"
CONFIG_SOURCE = (ROOT / "src" / "battery_pinn" / "config.py").read_text(encoding="utf-8")

# One constants-table row: symbol, ``NAME``, value, unit.
ROW = re.compile(r"\* - :math:`[^`]+`\n\s+- ``(\w+)``\n\s+- (\S+)\n\s+- (\S+)\n")
ROWS = ROW.findall(PAGE.read_text(encoding="utf-8"))


def test_examples_on_the_page_run_as_shown() -> None:
    result = doctest.testfile(str(PAGE), module_relative=False, encoding="utf-8")
    assert result.attempted > 0
    assert result.failed == 0


def test_constants_table_lists_every_physical_constant() -> None:
    assert [name for name, _, _ in ROWS] == [
        "R_GAS",
        "EA_SEI",
        "H_SEI",
        "RHO",
        "CP",
        "K_COND",
        "NEWTON_COOLING_COEFF",
    ]


@pytest.mark.parametrize(("name", "value", "unit"), ROWS)
def test_constants_table_matches_config(name: str, value: str, unit: str) -> None:
    assert float(value) == getattr(config, name)
    # The unit is the one stated in the constant's ``#:`` comment, directly above it.
    comment = re.search(rf"((?:^#:.*\n)+){name} = ", CONFIG_SOURCE, flags=re.MULTILINE)
    assert comment is not None
    assert f", {unit}" in comment.group(1)


def test_overpotential_is_the_residual_of_the_ocv_fit() -> None:
    # The page says V - U_ocv is only the fit error: a discharge curve that the polynomial can
    # follow exactly leaves no Joule heat, however far it sits below a true open-circuit curve.
    torch = pytest.importorskip("torch")
    from battery_pinn.ocv import fit_ocv_coeffs, ocv_from_soc_torch

    soc = np.linspace(99.0, 1.0, 50)
    loaded_voltage = 3.0 + 0.8 * (soc / 100.0)
    coeffs = fit_ocv_coeffs(pd.DataFrame({"SoC": soc, "Voltage_measured": loaded_voltage}))
    fitted = ocv_from_soc_torch(torch.tensor(soc / 100.0), coeffs).numpy()
    np.testing.assert_allclose(fitted, loaded_voltage, atol=1e-6)
