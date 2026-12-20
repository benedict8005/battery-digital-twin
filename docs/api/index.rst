API reference
=============

The public surface of each module is the names listed in its ``__all__``; anything else is an
implementation detail and may change without notice. The package ships a ``py.typed`` marker,
so type checkers use the annotations shown here.

.. toctree::
   :maxdepth: 1
   :caption: Core modules

   config
   data
   etl
   nasa_mat
   interpolation
   ocv
   physics

.. toctree::
   :maxdepth: 1
   :caption: Checks and reports

   fdm
   validation
   report
   synthetic

.. toctree::
   :maxdepth: 1
   :caption: Models

   training
   inference
   checkpoint
   identifiability
   device

.. toctree::
   :maxdepth: 1
   :caption: Command line

   cli
   cli_config
   logging_setup
