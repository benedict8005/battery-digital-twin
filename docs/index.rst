battery-pinn
============

A physics-informed neural network (built with DeepXDE and PyTorch) that models a lithium-ion
cell's temperature rise and SEI (solid electrolyte interphase) chemical stability during
discharge, trained on the NASA battery-cycling dataset.

.. warning::

   This is a research prototype. The internal temperature is inferred through the physics and
   has never been compared with a real internal sensor, and the abuse-test verdict is a
   heuristic, not a certified safety limit. Do not use it for real safety decisions.

The README in the repository explains installation, the synthetic demo and the command line.
This site holds the reference for the Python package.

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
