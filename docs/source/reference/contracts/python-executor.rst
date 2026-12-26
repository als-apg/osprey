.. _reference-python-executor:

========================
Python Executor Contract
========================

The MCP tools the OSPREY agent calls to run Python --- their parameters,
what a successful call returns, and how a failing one reports itself. For how
the service works and what it is allowed to touch, see
:doc:`/architecture/python-executor`.

.. _executor-mcp-tool:

MCP Tool Interface
==================

The server exposes two tools, ``execute`` and ``execute_file``, registered on
the ``python`` FastMCP server (``osprey.mcp_server.python_executor``).
``execute_file`` runs an existing ``.py`` file on disk through the same safety
pipeline as ``execute``; both share the parameters below (``execute_file``
takes ``file_path`` and optional ``script_args`` in place of ``code``).

.. list-table:: ``execute`` parameters
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``code``
     - *(required)*
     - Python source code to run.
   * - ``description``
     - *(required)*
     - Human-readable description of what the code does.
   * - ``execution_mode``
     - ``"readonly"``
     - ``"readonly"`` blocks detected write patterns. ``"readwrite"`` may write,
       through ``osprey.runtime.write_channel()`` only; a raw client put is
       refused (see
       :ref:`python-executor-armed-block`).
   * - ``save_output``
     - ``True``
     - Save code and output to a workspace data file and artifact store.
   * - ``approved_target``
     - set by the hook
     - On a ``"readwrite"`` call, the control target the approval hook admitted
       it on; a value the agent passes is overwritten.

On success the tool returns a JSON object whose top level describes the saved
run:

- **status** (``"success"``), **artifact_id**, **title**, and **data_file**
  for the saved artifact.
- **summary** --- a nested object with the run details: the truncated
  **output** / **error** (500 characters; full output is in the saved data
  file), a ``"Success"`` / ``"Failed"`` **status**, **has_errors**, and
  **detected_patterns** for control-system operation metadata.
- **artifact_ids** --- IDs for any figures or saved objects, and
  **notebook_artifact_id** for the auto-generated notebook capturing the run.
- **gallery_url** --- link to the artifact gallery (when available).

A failing run does not return this object as a normal result: the tool raises
a structured error (``error_type: "execution_error"``) whose ``details`` field
carries the same information, so the agent receives an explicit error rather
than a status field it might overlook.

After ``osprey.runtime.write_channel()``, ``osprey.runtime.settle({address:
demand})`` waits until each setpoint's readback is within the bound the
facility file states for it: its ``tolerance``, else on the simulator its
readback's motion band. A setpoint with neither is not waited on. A readback
that is not inside its bound within 5 seconds raises ``SettleTimeoutError``,
and the run fails. A readback that cannot be reached, is not a channel, or
times out raises ``SettleReadError``, which names it, as does one that answers
no value, and the run fails; a lost connector raises its own error.

.. _executor-measurement-tools:

Measurement Tools
=================

A render that carries a pyAML view (``data/pyaml/<model>/configuration.yaml``,
written by the build for each simulated model with a measurement file) adds four
tools to the ``python`` server. A render without one registers none of them.

``pyaml_measure``
-----------------

Steps setpoints on the control target through pyAML. pyAML puts each stepped
knob back within the measurement. A measurement pyAML's own tool runs also
writes the setpoint it was stepping back to its value before the measurement
when it stops or fails. A measurement OSPREY steps itself (unipolar ``orm`` and
``dispersion``, ``trm`` and ``crm`` by group) and every killed run leave each
setpoint where it stopped. Every
call for a kind the model's measurement file lists asks for approval at the
switch's *asked* position; any other call reaches the tool unasked and is
refused there. With writes off it is denied like every write tool.
The prompt lists every setpoint the call steps; a call stepping more than 500
is refused without asking.

.. list-table:: ``pyaml_measure`` parameters
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``kind``
     - *(required)*
     - A kind the model's rendered measurement block lists
       (:doc:`facility-kinds`). Any other kind is refused, naming the group or
       instrument the model lacks, or the kinds the file lists.
   * - ``model``
     - the one model
     - The model measured; may be omitted only when exactly one model has a
       pyAML view.
   * - ``correctors``
     - every corrector
     - Corrector device ids, for a kind that takes them; of the shipped
       ones, ``orm`` alone. A device that steers both planes is stepped in
       each plane whose corrector group it is a member of.
   * - ``modulation``
     - ``"bipolar"``; ``"unipolar"`` with ``by`` ``"group"``
     - ``"bipolar"`` steps each setting to both sides of its present value,
       ``"unipolar"`` to one side.
   * - ``by``
     - ``"magnet"``
     - ``trm`` and ``crm`` only. ``"magnet"`` steps one magnet per column;
       ``"group"`` steps every magnet of the role's array (every group the
       role names) once, from its present
       setting, by the same integrated strength. Group stepping is unipolar:
       an omitted modulation is ``"unipolar"`` and ``"bipolar"`` is refused.
   * - ``record``
     - none
     - The name of a stored preview record, as ``pyaml_measure_preview``
       returns it. Required when the measurement writes shared supplies of a
       magnet; refused otherwise.
   * - ``approved_target``
     - set by the hook
     - The control target the approval hook admitted the call on. The hook
       fills it in; a value the agent passes is overwritten.
   * - ``approved_view_sha256``
     - set by the hook
     - The ``sha256`` of the pyAML view the approval names. The hook fills it
       in; a value the agent passes is overwritten.

Each step comes from the measurement file (``corrector_delta``,
``frequency_delta``, ``quad_delta``, ``sextu_delta``) and is shrunk until no
setpoint's largest single write exceeds half its ``max_step`` in
``facility/limits.yaml``; ``delta_limited_by`` and ``rf_limited_by`` name
the setpoint that bounded it. A strength of a combined-function magnet is set
by writing every setpoint of the magnet: those of its other strengths at the
values they hold, or every shared supply at the smallest currents that give
the strengths. The approval prompt lists each of them, and each is held to
half its own ``max_step``, the move from the value it holds now included. The
first step moves supplies that hold another split of their strengths to
pyAML's; that move past a bound, or a shared supply with no ``max_step``,
refuses the measurement before any write. A run that completes, stops or
fails writes every setpoint of such a magnet back to the value it held, each
one tried whatever the others did and an interrupt held until all were;
one that could not be written is in ``not_restored`` with what failed, and
a completed measurement is kept. A killed run leaves each where it stopped.
``resplit`` lists each one the first step moved as
``{address, device, before, after}``.

A measurement that writes shared supplies runs on a preview record
(``record``, from ``pyaml_measure_preview`` below). The approval prompt lists
each shared supply as ``before -> after``, the setpoint it holds and the one
the first step's split gives it, with the channel's unit where it states one.
The call is refused, before any write, with a record of another kind, model,
modulation, ``by``, corrector list or view, one that does not list the shared
supplies the run writes, and one whose ``before`` a supply no longer holds or
whose ``after`` is not what the run itself computes for the first step, each
within the supply's settle bound (its ``tolerance``, else on the simulator its
readback's motion band; with neither, the connector's comparison rule).
A strength, ``max_step`` or write that is not a
finite number, or a ``max_step`` not above zero, refuses the measurement before
any setpoint moves. A group step is first sized from the view's
``trm.json`` or ``crm.json`` so the tune or chromaticity moves no more than
under the strongest single-magnet step, and no magnet moves by more than one
magnet's step; ``delta_basis`` is ``tune excursion``, ``chromaticity
excursion``, ``magnet step`` or ``max_step``. A group column is per unit
integrated strength: the sum of its members' magnet-by-magnet columns. The
build writes ``trm.json`` or ``crm.json`` whenever every member of the group has
a modelled column; a group with an unmodelled member has none, and its group
step is refused.

The run starts only on the view the build recorded and the approval record
names (``approved_view_sha256``), and every write runs under the target's run
lock. The result
names every row and column by device id and address (a corrector set from
shared supplies has no address of its own and answers ``null``), keys each
step by the corrector's device id, by the magnet's name for a device the view
holds as one magnet per plane, and by the address for the RF, and carries the
view's ``sha256``, the ``shape``, ``data_file`` and ``artifact_id``. The file
saved is the one the run left in its own execution folder under the script's
fixed name; a run that names any other file saves nothing, answers
``data_file`` as ``null`` and says why in ``data_file_refused``. Every result
carries ``moved``, each setpoint the call moved as ``{address, device, before}``
with its value before the call, ``restored``, the addresses of ``moved`` whose
last write put that value back, to the rounding of the step,
``not_restored``, each other address of ``moved`` mapped to why it is not back
(the run stopped before it was written back, the write back failed, or the run
ended with it at another value; absent when every one is back), and
``missing``: ``{}`` for a completed run;
for a stopped run each step not measured, keyed as the steps are, or the kind
when none is left, mapped to the first line of what stopped the run, or ``null`` when
nothing raised (see
:doc:`partial-answers`). A run that reaches the execution timeout is
interrupted as a cancelled one is and answers as a stopped run with
``timed_out: true``; one killed 30 seconds later, or killed otherwise, fails
naming ``written_channels`` and, on a preview record,
``shared_supplies``: each shared supply as the record has it (``address``,
``before``, ``after``, ``unit``). A
refusal means no setpoint moved; a completed run whose result cannot be read
answers ``execution_error`` with the saved measurement named in
``details.data_file``, never a refusal.

``pyaml_measure_preview``
-------------------------

Computes what a measurement would write to the shared supplies of a magnet
and stores it as a preview record, in the store correction records are in. It
takes ``kind``, ``model``, ``correctors``, ``modulation`` and ``by`` as
``pyaml_measure`` does, runs the measurement's script read-only up to its
first write, so it holds no run lock and the sandbox's connector refuses every
write, and asks for no approval. It refuses what the measurement would refuse
before any write, and a measurement that writes no shared supply, which needs
no preview. The result is the record and its name, ``record``:

.. list-table:: Preview record
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Meaning
   * - ``tool``
     - ``"measure"``.
   * - ``kind``, ``model``
     - The measurement and the model.
   * - ``view_sha256``
     - The digest of the pyAML view the preview was computed on.
   * - ``modulation``, ``by``, ``correctors``
     - The stepping asked for, as resolved; ``correctors`` is ``null`` for
       every corrector.
   * - ``deltas``
     - The step of each magnet or group, by its name in the view.
   * - ``shared_supplies``
     - One entry per shared supply the measurement writes: ``address``,
       ``before`` (the setpoint it holds) and ``after`` (the setpoint pyAML's
       split of its magnet's present strengths gives it), in the channel's
       unit.

``pyaml_correct``
-----------------

Computes one pyAML correction and stores it as a correction record. It runs
read-only, so it holds no run lock and the sandbox's connector refuses every
write, and asks for no approval.

.. list-table:: ``pyaml_correct`` parameters
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``tool``
     - *(required)*
     - ``"tune"`` moves the tune quadrupoles through the view's ``trm.json``;
       ``"chromaticity"`` the chromaticity sextupoles through ``crm.json``.
   * - ``target``
     - *(required)*
     - The horizontal and vertical values to correct to.
   * - ``model``
     - the one model
     - The model corrected; may be omitted only when exactly one model has a
       pyAML view.
   * - ``measured``
     - none
     - The present chromaticity, ``[x, y]``, from a ``pyaml_measure``
       ``chromaticity`` result. Required for ``"chromaticity"``, since pyAML
       reads the chromaticity by stepping the RF; refused for ``"tune"``.

A view has a correction only when the model's measurement file lists ``trm``
(tune) or ``crm`` (chromaticity) and the design-optics response matrix has rank
2; without one, the build notes why and the call is refused. A correction
whose magnet array holds a strength of a combined-function magnet is refused
too: pyAML sets such a strength by writing several setpoints together, and a
correction record holds one setpoint per magnet. The result is the
record and its name, ``record``. ``pyaml_apply`` checks a record for what it
would write, not for who wrote it:

.. list-table:: Correction record
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Description
   * - ``tool``, ``model``
     - The correction and the model.
   * - ``view_sha256``
     - The digest of the pyAML view the correction was computed on.
   * - ``array``, ``strength_unit``
     - The pyAML magnet array the correction writes, and its strength unit.
   * - ``present``, ``target``, ``predicted``
     - Horizontal and vertical values before, asked for, and predicted by the
       view's response matrix after.
   * - ``present_from``
     - ``"tune monitor"`` or ``"measured"``.
   * - ``setpoints``
     - One entry per magnet, in array order: ``magnet``, ``address``,
       ``before`` and ``after`` in the channel's unit, ``strength_before`` and
       ``strength_after`` in ``strength_unit``.

``pyaml_apply``
---------------

Writes a stored correction record to the control target as one batch under the
target's run lock, then waits for each readback to settle. It is governed like
``pyaml_measure``: every call asks for approval at the write switch's *asked*
position, and with writes off it is denied. The prompt shows the present,
target and predicted values and every setpoint with its value before and after;
a record writing more than 500 setpoints is refused without asking.

.. list-table:: ``pyaml_apply`` parameters
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``record``
     - *(required)*
     - The name of a stored correction record, as ``pyaml_correct`` returns it.
   * - ``approved_target``
     - set by the hook
     - The control target the approval hook admitted the call on.
   * - ``approved_view_sha256``
     - set by the hook
     - The ``sha256`` of the pyAML view the approval names; the record must
       have been computed on it.

Before any write, the run refuses a view that differs from the one the build
recorded, the approval named or the record was computed on; a record with a
setpoint whose address is not its magnet's setpoint address, or whose
``strength_after`` writes a value other than its ``after`` within the
setpoint's bound; and a record whose starting setpoints the machine no longer
holds. A setpoint holds its starting
value when it reads within its settle bound of it (its ``tolerance``, else on
the simulator its readback's motion band); a setpoint with neither must match
by the connector's comparison rule. The refusal names every setpoint that
moved. The result carries ``completed`` and ``moved``, each setpoint the call
wrote as ``{address, before}``; a run that did not complete adds ``error``.

``model_response_matrix``
-------------------------

Solves a simulated model's response on the model's own deck, in a sandbox
child stopped at the executor's timeout. It writes nothing and asks for no
approval.

.. list-table:: ``model_response_matrix`` parameters
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``model``
     - the one model
     - A served deck model; may be omitted only when the render serves one.
   * - ``correctors``
     - every corrector
     - Corrector setpoint addresses the model wires; omitted, every one,
       horizontal then vertical.
   * - ``kind``
     - ``"orbit"``
     - ``"orbit"``, the orbit readbacks' response, or ``"trajectory"``, the
       first-turn response of the monitors' turn-buffer records. Any other
       value is refused, naming the two; an engine that answers only the
       orbit response refuses ``"trajectory"`` with its text.

Each corrector steps by the measurement file's ``corrector_delta`` (radians),
converted to the corrector's hardware unit through its wiring calibration; a
model whose measurement file states none is refused. Each entry is a readback
change in its hardware unit per setpoint change in its own. The result carries
``rows`` and ``columns``, each named by address and device id and placed by
``position``, each column's ``step``, the ``matrix`` and ``missing``.

``position`` is the lattice element index, a whole number. For ``"orbit"`` it
counts from the deck's first element. For ``"trajectory"`` it counts from the
injection element, in the order the bunch meets the elements on its first
turn, so of two positions the lower is upstream. It is ``null`` when the
model's engine states no positions. Rows are ordered by position, ``x`` before
``y``; columns are in the order asked.

For ``"orbit"`` the rows are the monitor readbacks. For ``"trajectory"`` they
are the monitors' ``turn_x`` and ``turn_y`` records, the arrays a shot is read
from, in metres; a monitor wiring neither has no row, and a ring wiring none
is refused.

A corrector whose step has no solve
has no column; ``missing`` maps it to the engine's text. When no corrector
solves, the call is refused as ``nothing_answered`` with ``details.missing``
holding the same map (see :doc:`partial-answers`). When the engine refuses the
request itself, the call is refused as a ``validation_error`` with the engine's
text; a defective facility file is refused the same way with the remedy to
rebuild. When the whole request has no solve, the call fails as an
``execution_error`` with the engine's text. Any other engine error is an
``execution_error`` carrying the solve's stderr.
