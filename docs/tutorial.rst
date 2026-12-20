Tutorial: the synthetic demo, step by step
==========================================

``python -m battery_pinn demo`` generates data, trains two small models, evaluates them and runs
the abuse test in one go. This tutorial runs the same steps one command at a time and explains
what each one writes. It needs no NASA files. Everything except step 3 takes seconds; step 3
trains two networks and takes a few minutes on a CPU.

.. warning::

   The data in this tutorial is made up by a short formula. Nothing the trained models say about
   it applies to a real cell.

Install the package as the README describes, then run every command from the same folder. The
file paths are shown with forward slashes; Windows prints some of them with backslashes.

Step 1: generate the data
-------------------------

.. code-block:: console

   $ python -m battery_pinn generate-data --out data/synthetic
   Wrote 3600 train rows and 1200 held-out rows to data/synthetic
   NOTE: synthetic data, not NASA measurements.

There are eight batteries, ``S0001`` to ``S0008``, each with 12 discharge cycles of 50 time bins.
The last two go to ``held_out.csv`` and the other six to ``train.csv``. The split is by battery,
never by cycle: cycles of one battery resemble each other, so testing on a battery that was also
used for training would make a model look better than it is.

The batteries take their ambient temperature from 4, 24 and 43 °C in turn. Within a discharge
the cell warms up towards a limit that grows with its internal resistance ``Re``, and ``Re``
grows as the battery ages. Without noise, the temperature is exactly this formula:

>>> import numpy as np
>>> from battery_pinn.synthetic import generate_cells
>>> cells = generate_cells(n_batteries=3, cycles_per_battery=2, noise_c=0.0)
>>> rise = cells["Temperature_measured"] - cells["ambient_temperature"]
>>> formula = (3 + 40 * cells["Re"]) * (1 - np.exp(-3 * cells["Time_normalized"]))
>>> bool(np.allclose(rise, formula))
True

The real tables add random noise with a standard deviation of 0.2 °C. No model can predict that
part, so even a perfect one would have a mean absolute error of about 0.16 °C:

>>> round(0.2 * float(np.sqrt(2 / np.pi)), 2)
0.16

Step 2: look at the data
------------------------

``inspect-data`` reports the rows and cycles of each battery and the range of every column. It
accepts a folder or a single file:

.. code-block:: console

   $ python -m battery_pinn inspect-data --data data/synthetic/held_out.csv
   --- data/synthetic/held_out.csv: 1200 rows ---
   Batteries:
     S0007: 12/12 cycles kept, 600/600 rows
     S0008: 12/12 cycles kept, 600/600 rows
   Columns (range over finite values):
     bin: 0 .. 49, 0 missing
     Time: 49.4804 .. 3556.19, 0 missing
     Voltage_measured: 1.56841 .. 3.93318, 0 missing
     Current_measured: -2 .. -2, 0 missing
     Temperature_measured: 4.02201 .. 32.585, 0 missing
     SoC: 0 .. 98, 0 missing
     cycle_number: 1 .. 12, 0 missing
     SoH: 68.7227 .. 98.7831, 0 missing
     Re: 0.041882 .. 0.147699, 0 missing
     Rct: 0.0837641 .. 0.295397, 0 missing
     ambient_temperature: 4 .. 24, 0 missing
     Time_normalized: 0.02 .. 1, 0 missing
   Cycles dropped: none

Three things are worth checking in such a report. No column has missing values, so no rows will
be dropped when the table is loaded. The current is negative, which is the sign of a discharge.
And the two held-out batteries sit at 4 and 24 °C, so this split says nothing about how well a
model does at 43 °C.

Step 3: train two models
------------------------

.. code-block:: console

   $ python -m battery_pinn train --data data/synthetic/train.csv --out artifacts --seeds 0 1 --iterations 1000 --lbfgs-iterations 0 --num-domain 500 --num-boundary 100 --anchor-subset all --display-every 1000

These are the settings ``demo`` uses. They are much lighter than the defaults of ``train``, so
the models are under-trained; the point is to see every step work. Each seed gives one model,
trained on the equations derived in :doc:`physics` together with the surface temperatures in the
table. The command writes to ``artifacts/``:

``battery_pinn_model_seed0.pt``, ``battery_pinn_model_seed1.pt``
   The trained networks, one checkpoint per seed.

``loss_history_seed0.csv``, ``loss_history_seed1.csv``
   The separate loss terms during training, to see which one dominates.

``train_summary.json``
   The physics options, final loss terms and training error of each seed.

``identifiability.json``
   Whether the seeds agree on the reaction constant :math:`A_\mathrm{SEI}`. Both seeds start from
   the same value here, so agreement between them is not evidence that the data determine it.

Step 4: compare with the held-out batteries
-------------------------------------------

.. code-block:: console

   $ python -m battery_pinn evaluate --checkpoints artifacts --data data/synthetic/train.csv --held-out-data data/synthetic/held_out.csv --no-battery-check

For each model this prints the mean absolute error (MAE) and root-mean-square error (RMSE) of the
surface temperature on both tables, then the MAE of each held-out battery. A held-out error well
above the training error means the model does not carry over to batteries it has not seen. Compare
the errors with the 0.16 °C from step 1, which is the best that is possible on this data.

``--no-battery-check`` is needed because ``evaluate`` otherwise insists on finding the designated
NASA held-out batteries, and stops if one is missing.

Step 5: run the abuse test
--------------------------

.. code-block:: console

   $ python -m battery_pinn abuse-test --checkpoints artifacts --data data/synthetic/train.csv

This raises the ambient temperature from 25 to 150 °C in each model and prints ``SAFE``,
``WARNING`` or ``DANGER`` with the criterion that decided it, followed by a summary over all
models. The same results go to ``artifacts/abuse_test_summary.json``, and
``artifacts/abuse_test.png`` plots them.

Only the part of the sweep up to 45 °C counts towards the verdict, because the models are
trained no hotter than that. The plot shows the rest dashed. The core temperature is never
measured, not even in this synthetic data, so the verdict shows how the model behaves and is not
a safety result. Two briefly trained models can also disagree with each other.

Keep the settings in a file
---------------------------

Long commands are easier to repeat from a file. Save this as ``tutorial.toml``:

.. code-block:: toml

   [train]
   data = "data/synthetic/train.csv"
   out = "artifacts"
   seeds = [0, 1]
   iterations = 1000
   lbfgs-iterations = 0
   num-domain = 500
   num-boundary = 100
   anchor-subset = "all"
   display-every = 1000

Then this command is the same as the one in step 3:

.. code-block:: console

   $ python -m battery_pinn train --config tutorial.toml

A flag given on the command line still wins over the file.

Where to go next
----------------

* Every command lists its options with ``--help``.
* The README explains how to build the same two tables from the NASA files with ``prepare-data``.
  The later steps are then the same, without ``--no-battery-check`` and with the default training
  settings.
* :doc:`physics` explains what the models can and cannot say about the inside of a cell.

``test/test_docs_tutorial.py`` runs steps 1 and 2 and the Python examples on this page and compares
the output. It trains nothing: for the other steps it checks that the commands are valid and
use the same settings as ``demo``.
