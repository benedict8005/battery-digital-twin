The PDE system and its units
============================

This page derives the two equations that the network is trained against, in the form in which
:func:`battery_pinn.physics.make_pde` evaluates them, and follows the units through each term.
The last section lists the places where the code simplifies the physics. Read it before giving
a fitted constant a physical meaning.

Heat balance
------------

Take a thin slice of the cell with density :math:`\rho` and specific heat capacity
:math:`c_p`. The heat it stores per unit volume changes because heat is conducted in and out
and because heat is released inside it. With Fourier's law :math:`-k\,\partial T/\partial x`
for the conducted heat flux and a constant conductivity :math:`k`, the balance is

.. math::
   :label: heat

   \rho c_p \frac{\partial T}{\partial t}
     = k \frac{\partial^2 T}{\partial x^2} + q_J + q_\mathrm{SEI} - h\,(T - T_a).

Every term stands for a power per unit volume, in W/m\ :sup:`3`. The sources are:

* **Joule heat**, :math:`q_J = |I\,(V - U_\mathrm{ocv})|`: the current times the gap between
  the terminal voltage and the open-circuit voltage. The absolute value makes it a heat source
  for either sign of the current. :math:`I`, :math:`V` and the state of charge are read from the
  representative discharge profile (:class:`battery_pinn.interpolation.DischargeProfile`).
* **Reaction heat**, :math:`q_\mathrm{SEI} = H_\mathrm{SEI}\, r`, from the decomposition of the
  solid electrolyte interphase at the rate :math:`r` defined below.
* **Newton cooling**, :math:`-h\,(T - T_a)`: an optional loss to the ambient temperature
  :math:`T_a`, off unless ``newton_cooling`` is set. Because it acts throughout the volume and not
  only at the surface, :math:`h` is in W/(m\ :sup:`3` K), not the usual W/(m\ :sup:`2` K).

SEI stability
-------------

The second unknown is the dimensionless stability :math:`c`, which is 1 for an intact layer and
0 for a fully decomposed one. It decays by a first-order reaction with an Arrhenius rate:

.. math::
   :label: sei

   \frac{\partial c}{\partial t} = -r,
   \qquad
   r = A_\mathrm{SEI}\; c\; \exp\!\left(-\frac{E_a}{R\,T}\right).

:math:`E_a / (R T)` has no unit when :math:`T` is in kelvin, so :math:`r` and
:math:`A_\mathrm{SEI}` are both in 1/s. The equations are coupled in both directions: a hotter
cell reacts faster, and the reaction heats the cell.

:math:`A_\mathrm{SEI}` spans many orders of magnitude, so the trainable quantity is
:math:`\log_{10} A_\mathrm{SEI}`. Its starting value makes the rate 1/s at
``REFERENCE_TEMP_K`` with :math:`c = 1`
(:func:`battery_pinn.physics.recommended_log_a_sei`):

>>> import math
>>> from battery_pinn import config
>>> exponent = -config.EA_SEI / (config.R_GAS * config.REFERENCE_TEMP_K)
>>> round(-exponent / math.log(10), 2)
22.88

From physical to network variables
----------------------------------

The network does not see seconds or kelvin. Its inputs are ``[space, SoH, Re, ambient, time]``
and its outputs are ``[T_delta, c]``, with

.. math::

   T = \Delta T_s\, \hat T + T_a + 273.15,
   \qquad
   t = t_\mathrm{max}\, \tau,

where :math:`\hat T` is ``T_delta``, :math:`\Delta T_s` is ``TEMP_SCALE_C``, :math:`T_a` is the
ambient input in degrees Celsius, :math:`\tau \in [0, 1]` is the time input and
:math:`t_\mathrm{max}` is the longest time in the training table, in seconds. By the chain rule

.. math::

   \frac{\partial T}{\partial t}
     = \frac{\Delta T_s}{t_\mathrm{max}} \frac{\partial \hat T}{\partial \tau},
   \qquad
   \frac{\partial^2 T}{\partial x^2} = \Delta T_s \frac{\partial^2 \hat T}{\partial x^2},
   \qquad
   \frac{\partial c}{\partial t}
     = \frac{1}{t_\mathrm{max}} \frac{\partial c}{\partial \tau}.

Dividing :eq:`heat` by :math:`\rho c_p` and moving everything to one side gives the two
residuals that training drives towards zero:

.. math::

   \mathcal R_T &= \frac{\Delta T_s}{t_\mathrm{max}} \frac{\partial \hat T}{\partial \tau}
     - \frac{1}{\rho c_p} \left[
         k\, \Delta T_s \frac{\partial^2 \hat T}{\partial x^2}
         + q_J + H_\mathrm{SEI}\, r - h\, \Delta T_s \hat T
       \right]
     && \quad \text{in K/s}, \\
   \mathcal R_c &= \frac{1}{t_\mathrm{max}} \frac{\partial c}{\partial \tau} + r
     && \quad \text{in 1/s}.

State of health and resistance (``SoH`` and ``Re``) are inputs to the network but appear in
neither residual. Their effect on the prediction is learned from the temperature measurements
alone.

Initial and boundary conditions
-------------------------------

At :math:`t = 0` the cell is at the ambient temperature and the layer is intact:
:math:`\hat T = 0` and :math:`c = 1`. Training applies this to every sampled point with
:math:`\tau \le 0.01`. The measured temperatures are fitted at the surface,
:math:`x = 1`.

Training imposes no boundary condition on the heat flux at :math:`x = 0` or :math:`x = 1`. The
finite-difference solver in :mod:`battery_pinn.fdm` needs one, so it assumes insulated ends
(zero flux) unless asked to hold them at the ambient temperature. The two therefore solve the
same equation, but not the same boundary-value problem.

Constants
---------

.. list-table::
   :header-rows: 1
   :widths: 14 40 22 24

   * - Symbol
     - Name in :mod:`battery_pinn.config`
     - Value
     - Unit
   * - :math:`R`
     - ``R_GAS``
     - 8.314
     - J/(mol*K)
   * - :math:`E_a`
     - ``EA_SEI``
     - 1.35e5
     - J/mol
   * - :math:`H_\mathrm{SEI}`
     - ``H_SEI``
     - 2.57e5
     - J/kg
   * - :math:`\rho`
     - ``RHO``
     - 2000
     - kg/m3
   * - :math:`c_p`
     - ``CP``
     - 1000
     - J/(kg*K)
   * - :math:`k`
     - ``K_COND``
     - 1.0
     - W/(m*K)
   * - :math:`h`
     - ``NEWTON_COOLING_COEFF``
     - 5.0
     - W/(m3*K)

:math:`A_\mathrm{SEI}` is trained by default, and with ``--learn-thermal`` so are :math:`k`,
:math:`\rho c_p` and :math:`h`, starting from the values above.

Numerical guards
----------------

Inside the reaction rate only, :math:`T` is clamped to 273.15--600 K and :math:`c` to
0--1, and the exponent is clamped to ``EXPONENT_CLAMP_MIN`` and ``EXPONENT_CLAMP_MAX``. Over the
whole clamped temperature range the exponent stays inside its own limits, so that last clamp
never changes the rate:

>>> round(-config.EA_SEI / (config.R_GAS * 273.15), 1)
-59.4
>>> round(-config.EA_SEI / (config.R_GAS * 600.0), 1)
-27.1
>>> config.EXPONENT_CLAMP_MIN, config.EXPONENT_CLAMP_MAX
(-70, 50)

Two terms of 1e-6 in the denominators prevent a division by zero and are negligible next to
:math:`R T` and :math:`\rho c_p`.

Where the units are only nominal
--------------------------------

Three terms balance only if a missing geometric or material factor is taken to be 1 in SI units.
The code behaves consistently, but the constants cannot be read as measured properties of a real
cell.

**The space coordinate has no length.** :math:`x` runs from 0 to 1. For a cell of thickness
:math:`L` the conduction coefficient would be :math:`k / L^2`; the code uses :math:`k`, which
means :math:`L = 1` m. The time for heat to cross the domain, :math:`\rho c_p L^2 / k`, is then
about 23 days, much longer than a discharge:

>>> seconds = config.RHO * config.CP * 1.0**2 / config.K_COND
>>> round(seconds / 86400, 1)
23.1

**The Joule heat has no volume.** :math:`I\,(V - U_\mathrm{ocv})` is a power in W, and it is used
as a power density in W/m\ :sup:`3`, which means a cell volume of 1 m\ :sup:`3`. As an example,
2 A across a gap of 0.5 V for an hour warms an insulated cell by about 0.002 K in this model:

>>> from battery_pinn.fdm import solve_heat
>>> _, _, temperature = solve_heat(3600.0, 25.0, source=2.0 * 0.5)
>>> round(float(temperature[-1].mean()) - 25.0, 4)
0.0018

**The reaction heat has no reactant density.** :math:`H_\mathrm{SEI}\, r` is in W/kg. A
volumetric source needs the mass of reacting material per unit volume as a further factor; the
code leaves it out, which means 1 kg/m\ :sup:`3`. Since :math:`c` can only fall from 1 to 0, the
reaction can then warm an insulated cell by at most :math:`H_\mathrm{SEI} / (\rho c_p)`, in K:

>>> round(config.H_SEI / (config.RHO * config.CP), 2)
0.13

With the default constants, neither heat source can therefore account for a measured rise of
several degrees. That part of the prediction comes from the fit to the measurements.

Two further simplifications do not involve units. :math:`U_\mathrm{ocv}` is a polynomial fitted
to the same averaged discharge voltage that supplies :math:`V`
(:func:`battery_pinn.ocv.fit_ocv_coeffs`), not to a rest measurement, so
:math:`V - U_\mathrm{ocv}` is the error of that fit and not a true overpotential. And
:math:`t_\mathrm{max}` is a single value for the whole table, while each cycle's time is
normalised by its own duration, so the time derivative is exact only for the longest cycle.

How this is checked
-------------------

``test/test_physics_residual.py`` evaluates both residuals on temperature fields with a known
answer, so a wrong sign, scale or unit factor in :func:`battery_pinn.physics.make_pde` fails a
test. ``test/test_fdm.py`` compares the finite-difference solver with analytical solutions of
:eq:`heat`. ``test/test_docs_physics.py`` runs the examples on this page and compares the
constants table with :mod:`battery_pinn.config`.
