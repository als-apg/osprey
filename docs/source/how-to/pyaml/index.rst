.. _how-to-pyaml:

=======================================
Python Accelerator Middle Layer (pyAML)
=======================================

`pyAML <https://pyaml.readthedocs.io>`_, the Python Accelerator Middle Layer,
is a joint platform of several laboratories for the design, commissioning and
operation of particle accelerators, intended as the successor to the MATLAB
Middle Layer [#liuzzo]_. Under OSPREY it runs on
``pyaml-cs-osprey``, a control-system backend installed with OSPREY that sends
every pyAML read and write through the OSPREY connector instead of pyAML's own
backends. A pyAML write is therefore an ordinary write: checked against the
channel limits, verified and recorded. ``osprey build`` writes the pyAML
configuration of each measured model from the facility description, and the
agent measures through it.

This page shows how to take a measurement or correct the tune or chromaticity
on the control target through the agent, and what happens to the machine while
it runs. It also says when the tools appear and what a measurement asks for. Every parameter and every result
field is in :ref:`executor-measurement-tools`.

A deployment whose build writes a pyAML view gives the agent five tools on the
``python`` server:

- ``pyaml_measure`` measures a response matrix or the chromaticity on the
  control target.
- ``pyaml_measure_preview`` computes what a measurement would write to the
  shared supplies of a magnet and writes nothing.
- ``pyaml_correct`` computes a tune or chromaticity correction and writes
  nothing.
- ``pyaml_apply`` writes a computed correction to the control target.
- ``model_response_matrix`` solves a simulated model's orbit response on its deck.

When the tools are there
========================

The build writes ``data/pyaml/<model>/configuration.yaml`` for each simulated
model that names a deck and has a measurement file under
``facility/simulation/measurement/`` (see :doc:`/how-to/describe-your-facility`). This file
is the model's *pyAML view*. The tools take and return device ids and channel
addresses; a
pyAML script of your own finds each magnet and BPM the view holds under its
device's name (``SR/QF1`` is ``SR_QF1``; a corrector steering both planes is
``<id>_h`` and ``<id>_v``), and one array per group.

A render with at least one such view registers three things: the tools, the
``pyaml-tools`` skill, and the prompt section that teaches them. A render with
no view registers none of the three.

The measurement file decides which kinds a model takes. OSPREY ships these,
and a deployment registers its own (:doc:`/how-to/pyaml/register-a-measurement-kind`,
:doc:`/reference/contracts/facility-kinds`):

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Kind
     - Measures
     - Steps
   * - ``orm``
     - the orbit response of the corrector setpoints
     - ``corrector_delta``
   * - ``dispersion``
     - the orbit response to the RF frequency
     - ``frequency_delta``
   * - ``trm``
     - the tune response of the quadrupoles
     - ``quad_delta``
   * - ``crm``
     - the chromaticity response of the sextupoles
     - ``sextu_delta``
   * - ``chromaticity_monitor``
     - the chromaticity
     - the RF, over ``n_step`` points

The tool refuses a kind the file does not list, and never puts such a call to
an approver:

- If the model lacks a group or instrument the kind needs, the refusal names
  it.
- If the model has every group and instrument but the file does not list the
  kind, the refusal names the kinds the file does list.

A model solved in a single pass takes only the kinds that run single pass;
of the shipped ones, ``orm`` alone.

Ask for a measurement
=====================

To measure through the agent:

#. Ask the agent for the measurement in plain words, for example "Measure the
   orbit response matrix." If more than one model has a pyAML view, name the
   model. The agent calls ``pyaml_measure``, and an approval prompt appears.
#. Check the approval prompt. It shows what the call steps; see `What a
   measurement asks`_.
#. Approve the call. The measurement steps the setpoints under the control
   target's run lock; see `What happens to the machine`_.
#. Read the result. The agent answers with the measured values and where it
   saved the data; see `The result`_.

What a measurement asks
=======================

Every ``pyaml_measure`` call for a kind the model's file lists asks for
approval. The prompt shows these:

- the model and the kind;
- the modulation;
- the pyAML view's path and digest;
- every setpoint the call steps.

A prompt lists at most 500 setpoints. A call that would step more is refused
without asking.

The call runs only on the view the build recorded and the prompt showed. A
view edited after the build, or one that differs from what the prompt showed,
is refused before any setpoint moves.

What happens to the machine
===========================

Each step starts as the measurement file's value. The tool shrinks it until no
setpoint's largest single write exceeds half its ``max_step`` in
``facility/limits.yaml``. A strength, ``max_step`` or write that is not a
finite number refuses the measurement.

Every write of one measurement runs under the control target's run lock:

- A second read-write run on the target is refused while the measurement runs.
- A measurement pyAML's own tool runs writes the setpoint it was stepping back
  to its value before the measurement when it stops part-way or fails. A
  measurement OSPREY steps itself (unipolar ``orm`` and ``dispersion``, ``trm``
  and ``crm`` by group) and every killed run leave each setpoint where it
  stopped. The shared supplies of a magnet are written back however the
  measurement is stepped; see `Measure a magnet set from shared supplies`_.
- After such a stop, the result's ``moved`` lists each setpoint whose write may
  have gone out, an unknown outcome included, with its value before the call,
  ``restored`` names those written back to that value, and ``not_restored``
  maps every other one to why it is not back.
  The ``pyaml-tools`` skill tells the agent to report these setpoints to the
  operator.
- A measurement that reaches the execution timeout is stopped as a cancelled
  one is, and its result says ``timed_out``. One still running 30 seconds
  later is killed; its failure lists only the channels it attempted and, for
  a run on a preview record, where each shared supply was before the run.
- A pyAML write from ``execute`` is refused; measurements go through
  ``pyaml_measure`` and corrections through ``pyaml_apply``.

:ref:`reference-guarded-run` has the lock and what a stopped run leaves.

The result
==========

A completed measurement answers with three things:

- its rows and columns, named by device id and address;
- the steps it used;
- the measurement, saved to the artifact store.

The saved file is the one the run left in its own execution folder. A run that
names any other file saves nothing and says so in ``data_file_refused``.

``trm`` and ``crm`` can step *by group*: each column steps every magnet of the
role's array (every group the role names) together, by the same integrated
strength. ``crm`` by group is sized from the view's ``crm.json``. The build
writes ``crm.json`` only when every member of the ``sext`` role's array has a
modelled column. If a member has no modelled column, the view has no
``crm.json`` and refuses ``crm`` by group.

.. _how-to-pyaml-shared-supplies:

Measure a magnet set from shared supplies
=========================================

Some magnets have no setpoint per strength: a few supplies feed the windings
together. pyAML sets one strength of such a magnet by writing every supply of
it, with the smallest currents that give the magnet's strengths, so the first
step moves supplies that held another split of those strengths. Such a
measurement is previewed first and run second, so the operator sees that move
before a setpoint moves, and the approval covers those numbers:

#. Ask the agent for the measurement.
#. The agent calls ``pyaml_measure_preview`` with the measurement's
   arguments. It only reads and asks for nothing. It answers with every
   shared supply's setpoint now and after the first step's split, stored as a
   preview record.
#. The agent calls ``pyaml_measure`` with the same arguments and the record.
   The approval prompt lists every setpoint the run writes, each shared supply
   with the same two numbers, and the pyAML view's digest.
#. Approve the call. The run steps under the control target's run lock and
   writes every shared supply back to the setpoint it held before when it
   completes, stops or fails. A supply that cannot be written back is named in
   the result's ``not_restored``; the measurement is kept. A killed run leaves
   each supply where it stopped, and its failure names where each was.

``pyaml_measure`` refuses, before any write, a measurement of such a magnet
with no record, a record of another measurement, stepping or view, and one
whose two setpoints per supply are no longer what the supply holds and what
the first step would write, within its settle bound; preview anew. Both calls
refuse a shared supply with no ``max_step``. A measurement that writes no
shared supply is one call and takes no record.

Correct the tune or the chromaticity
====================================

A correction is computed first and written second, so the operator sees every
number before a setpoint moves, and the approval covers those numbers:

#. Ask the agent for the correction, for example "Correct the tune to 0.25,
   0.20." For the chromaticity, the agent first measures it with
   ``pyaml_measure``, since pyAML reads the chromaticity by stepping the RF.
#. The agent calls ``pyaml_correct``. It only reads and asks for nothing.
   It answers with the present, target and predicted values and every
   setpoint's value before and after, stored as a correction record.
#. The agent calls ``pyaml_apply`` with the record. The approval prompt shows
   the same numbers and the pyAML view's digest.
#. Approve the call. Every setpoint is written as one batch under the control
   target's run lock, and each readback settles.

``pyaml_apply`` refuses a record computed on another view, one whose shown
values are not what its magnet strengths write, or one whose starting
setpoints the machine no longer holds within their settle bounds; compute anew.
``pyaml_correct`` refuses a correction that would set a strength of a
combined-function magnet.

A view has the tune correction when the measurement file lists ``trm``, the
chromaticity correction when it lists ``crm``, and only when the design-optics
response matrix has rank 2, to move both planes. Otherwise the build notes why.

The model's answer
==================

``model_response_matrix`` solves the orbit response of a simulated model on its
own deck, without touching the machine and without asking for approval. Its
rows and columns carry the same addresses and device ids, so a measured matrix
and the model's line up entry by entry.

.. seealso::

   `pyAML source <https://github.com/python-accelerator-middle-layer/pyaml>`_
      The library itself.

   :doc:`/architecture/toolkits`
      pyAML beside Bluesky and the optimizer: where its view, its hardware
      access and the agent's tools come from.

   :ref:`osprey facility import pyaml <cli-osprey-facility>`
      A facility that already has a pyAML configuration imports it as its
      facility description; the build then writes the pyAML view from that.

   :doc:`/how-to/import-mml-export`
      A machine already described in the MATLAB Middle Layer gets its facility
      description, and with it its pyAML view, from an export.

   :doc:`register-a-measurement-kind`
      Add a measurement OSPREY does not ship.

.. [#liuzzo] S. Liuzzo et al., "Exploratory tests for the design of a Python
   accelerator middle layer", *Proc. IPAC'25*, Taipei, MOPB088 (2025) ·
   `doi:10.18429/JACoW-IPAC2025-MOPB088 <https://doi.org/10.18429/JACoW-IPAC2025-MOPB088>`_.

.. toctree::
   :hidden:

   register-a-measurement-kind
