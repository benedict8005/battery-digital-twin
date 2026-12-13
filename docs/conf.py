"""Sphinx configuration for the battery_pinn documentation.

Build with ``sphinx-build -W docs docs/_build`` from the folder that contains ``pyproject.toml``.
The API reference is generated from the docstrings with autodoc, which imports each module,
so the package's own dependencies (CPU-only PyTorch is enough) must be installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from battery_pinn import __version__  # noqa: E402

project = "battery-pinn"
author = "Benedict Ohazulike"
copyright = "2026, Benedict Ohazulike"
version = __version__
release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
]

# Only reStructuredText pages are part of the site. The Markdown notes already in docs/
# (changelog, baseline protocol, results) stay as they are and are linked from GitHub.
source_suffix = {".rst": "restructuredtext"}
exclude_patterns = ["_build", "*.md"]
root_doc = "index"

# autodoc lists functions and classes from each module's __all__. Module-level constants only
# appear when they carry a ``#:`` doc comment.
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "alabaster"
html_title = f"battery-pinn {release}"
