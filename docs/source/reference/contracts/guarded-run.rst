.. _reference-guarded-run:

====================
Guarded Run Contract
====================

A guarded run is the lock a read-write ``execute`` or ``execute_file`` run, a
``pyaml_measure`` or ``pyaml_apply`` run and a Bluesky plan that writes hold on their control
target, so two runs never drive one target at once. A run, which owns its
target for a stretch of many writes, takes the lock; a single write does not.
A channel write, a panel write, a notebook cell and an optimizer run take no
part. The command write fires only under a held lock.
:ref:`Guarded Runs <architecture-safety-chain-guarded-run>` places it among
the write paths and says what it does not cover. This page is the exact
behaviour: where the lock lives, who holds it, whose run its record names,
what a second run is told, what a command write admits, and what a stopped run
leaves.

Every write made under the lock is an ordinary write. It goes through the
connector like any other, so the kill switch, the limits check and the
control-target check of :doc:`/architecture/safety-chain` all apply to it. The
lock adds no check of its own to those writes, beyond what it admits a command
write on; it replaces none of them.

One run per target
==================

.. list-table:: Where the lock lives
   :header-rows: 1
   :widths: 30 70

   * - Item
     - Value
   * - Lock file
     - ``var/guarded_run/<target>/run.lock`` in the deployment repo, unless
       another lock directory is named (below)
   * - Targets
     - ``live``, ``va``, ``standin``: one lock per target
   * - Directory mode
     - ``0o2775`` for each guarded-run directory a run creates: setgid and
       group-writable. A created ``var/`` or named lock directory gets the
       process's default mode, and an existing directory keeps the mode it has.
   * - File mode
     - ``0o664`` for a created lock file
   * - Directory contents
     - ``run.lock`` only

The lock directory, which holds one directory per target, is the first of:

1. the ``root`` the caller passes to the lock;
2. ``OSPREY_GUARDED_RUN_DIR``, when it is set and not blank;
3. ``var/guarded_run`` in the deployment repo, the directory that holds
   ``profile.yml`` or a rendered config.

A relative ``root`` or variable is refused, and with none of the three the run
does not start.

The directory is deployment-wide: the deploy provisions it on the host and
binds it at the same place in every container that runs the agent, and into
each lane's ``queueserver``, and sets ``OSPREY_GUARDED_RUN_DIR`` to it there,
so a run started from a web terminal, a dispatched job,
a local ``osprey chat`` or the Bluesky queue contends for the same lock. The setgid directories let every identity of the
deployment sharing their group take the lock.

The lock is taken without waiting and held until the run ends. A second run
on the same target, of any kind, is refused (see
`Refusals`_). A read-only run is refused before the lock is taken.

Who holds it
============

.. list-table:: Who takes the lock
   :header-rows: 1
   :widths: 35 65

   * - Caller
     - How it holds the lock
   * - A read-write ``execute`` or ``execute_file`` run
     - Takes it before its code starts and releases it after its record is
       saved.
   * - ``pyaml_measure``, ``pyaml_apply``
     - Runs its script through the same sandbox, so it takes the lock the
       same way.
   * - ``pyaml_cs_osprey.run_tool``, which runs every pyAML tool of a
       measurement
     - Runs under the lock the process already holds and never takes it.
       With none held, the tool is not called.
   * - A Bluesky plan in a lane's ``queueserver``
     - Takes it at the plan's first write, before that write is sent, and
       releases it when the RunEngine is done with the plan: completed,
       stopped, aborted, halted or failed, after the RunEngine's own stop of
       what the plan moved. A paused plan keeps it. A plan that writes nothing never takes
       it, and in a read-only run the connector refuses the write instead.

Every plan the lane's RunEngine runs takes part, whether the bridge, a panel or
an armed queue started it. A plan refused at its first write fails like any
failed plan: the queue stops, the item goes back to the front of the queue and
autostart is turned off. The lock is keyed by the lane's target. A degraded
lane, whose writes the connector refuses, takes no lock. An external-worker
lane runs on the facility's own RunEngine, so its plans take no lock.

Whose run it is
===============

A run takes the lock with a record of whose run it is: the target it drives,
the account it acts for (or nobody), the target it was admitted on and the
tool the executor admitted it for (none for a run no executor admitted). A
record whose target or admitted target is not the target the lock resolves to
is refused before anything is opened, so a run is never admitted on one target
and driven on another. Joining the process's hold with no record runs under
the held one; joining with a different record is refused.

The record also says whether limits checking is off for its target. That is
the target's fact, never the caller's: it is off only when the target's limits
posture is complete and states ``enabled: false``; silence or an unreadable
limits block is not off. A record that says otherwise is refused before
anything is opened.

- A read-write ``execute``, ``execute_file``, ``pyaml_measure`` or ``pyaml_apply`` run fills
  the record once, as its sandbox starts: the stamped target, the account the
  write path names (nobody when it names none), that same target as the
  admitted one, which the executor checked before it started the sandbox, the
  target's limits posture, and the tool the executor admitted the call for.
  The executor writes the tool into the sandbox; the script does not choose
  it.
- A Bluesky plan fills it at its first write: the lane's target, the account
  the queue item carries (nobody when it carries none), that same target as
  the admitted one, the target's limits posture, and the tool
  ``bluesky_plan``.
- A pyAML write is accepted only under a record whose tool is
  ``pyaml_measure`` or ``pyaml_apply``. Under any other record, ``execute``
  included, or with no lock held, it is refused before anything is read or
  written: ``OSPREY refused the write to '<address>': pyAML writes run only
  inside pyaml_measure or pyaml_apply``. Code in the sandbox runs in the same
  process as this check, so the check keeps pyAML writes on those two paths;
  it does not stop code written to get around it.

Command write
=============

``osprey.runtime.guarded_run.command_write(connector, addresses, value)``
fires one value at a batch of commands (arm a monitor, request a shot) under
the run lock. A command is the facility's word, never the caller's: a channel
the rendered facility definition marks ``command``. The build marks a setpoint
whose signal ends in ``command`` and a channel a model's engine marks
``command``, and stops when an engine describes a ``*_command`` setpoint
without the mark. With no rendered facility definition, no command fires.

The whole batch is refused, before anything is written, unless:

- the process holds the run lock with a record;
- the account the write path names is the record's account, and the record
  names one;
- the batch names each command once;
- the connector drives the record's target;
- the record's limits state is still the target's;
- the connector carries a limits validator that is not the fail-safe one, or
  limits checking is off for the target;
- every address is a command, and passes the validator in its own mode, as a
  setpoint write does.

The approval of the call that leads here is its caller's to check; a command
write reads none. The batch then goes out through the connector in one call,
unconfirmed, so the kill switch and the control-target check apply to it as to
any write. Its phases reach ``osprey.runtime.record_writes`` as a batch
write's do, but the commands fired are the call's own, never read back from
that recorder. A channel error the batch raises names the commands of the batch
not refused, which went out or may have (``commands_fired``). Every call, refused or not,
files one audit record on the ``command_write`` surface whose ``detail`` is
``commands_fired=<address>,…``. When the batch call itself raises, what went
out is unknown: the record's reason is ``outcome_unknown`` and its ``detail``
is ``commands_attempted=<address>,…``, the whole batch.

The process holds it
====================

The lock belongs to the process, not to the thread that took it: a thread or
task the run starts runs under it. Asking for the lock again from inside the
process is refused like any other second run. A process holds the lock of one
target at a time; asking for another target's lock while it holds one is
refused before anything is opened.

Joining a run never extends its hold: the lock is released when the code that
took it ends, whatever joined it; the executor takes it for the whole script.

A forked child never holds the lock, at any moment, from any thread: a fork
waits for a lock entry or release in progress to finish, and the child closes
its copies of the lock. A child started with ``subprocess`` or ``exec`` never
inherits it.

The lock file
=============

While a run holds the lock, ``run.lock`` holds its holder record, a JSON
object with these keys. The record is emptied on release.

.. list-table:: Holder record
   :header-rows: 1
   :widths: 15 55 30

   * - Key
     - Value
     - ``null`` when
   * - ``pid``
     - The holder's process id
     - Never
   * - ``started``
     - The time the holder took the lock
     - Never
   * - ``owner``
     - The account the run acts for
     - The run acts for nobody
   * - ``target``
     - The control target
     - Never
   * - ``identity``
     - The name the process writes under on the control system, from
       ``OSPREY_CONTROL_IDENTITY``
     - The process sets none
   * - ``tool``
     - The tool the run was admitted for: ``execute``, ``execute_file``,
       ``pyaml_measure``, ``pyaml_apply`` or ``bluesky_plan``
     - The lock was taken without a record

A refusal of a held target names each key the holder's record names, one
line each; a key the record does not name has no line. The tool is named in
the operator's words: a script (``execute``, ``execute_file``), a pyAML measurement, a
pyAML correction, a Bluesky plan, or another guarded run when the record names no tool.

``run.lock`` is a regular file with one name, opened inside the target's
directory without following a link at the target's directory or at the file,
nor at ``guarded_run`` when the lock directory is the repo default. A named
lock directory is opened as named: whoever names it places it, and in a
container it is the bind mount of the host's ``var/guarded_run``. A link, a hard link, a FIFO or anything else that is
not such a file is refused with its path named: the run does not start, and
nothing is read or written through it.

The approval prompt never opens this directory: it binds the call to its target
(``approved_target``) and asks. Only the run refuses a held target, before its
code starts and with nothing moved.

Refusals
========

Each refusal is raised before the run's code starts, or, for a Bluesky plan,
before its first write is sent. In the texts, ``<…>`` stands for a value the
refusal fills in. A refusal of the operating system
itself (an ``OSError`` the lock file's open raises) is passed on as it is.

.. list-table:: Refusals
   :header-rows: 1
   :widths: 30 70

   * - Case
     - Text
   * - Second run on a held target
     - | ``target <target> is busy: <holder> is running on it``
       | ``owner <owner>``
       | ``since <time>``
       | ``pid <pid>``
       | ``identity <identity>``
       | ``lock <directory>``
   * - Another target while the process holds one
     - ``this process holds the run lock on <held>; it cannot take one on <asked>``
   * - Read-only run
     - ``OSPREY refused the write: readonly execution mode: a guarded run needs execution_mode='readwrite'``
   * - Record names another target
     - ``a run on <target> cannot hold a context for target <record target> admitted on <admitted target>``
   * - Join with a different record
     - ``this process holds the run lock on <target> under another context; a join runs under the held one``
   * - Link at the lock file
     - ``<path> is a link; the guarded-run directory holds files only``
   * - Hard link at the lock file
     - ``<path> has <count> hard links; the guarded-run directory holds files only``
   * - FIFO or other non-regular file at the lock file
     - ``<path> is not a regular file; the guarded-run directory holds files only``
   * - Link at the target's directory, or at ``guarded_run`` in the repo default
     - ``<path> is a link; a guarded-run directory is never a link``
   * - Something other than a directory at ``guarded_run`` or the target's directory
     - ``<path> is not a directory``
   * - Lock file replaced while it was opened
     - ``<path> was replaced while it was opened``
   * - Target that is not a control target
     - ``Unknown control target <name> for a guarded run. Valid targets are live, va, standin.``
   * - Relative lock directory
     - ``<source> '<path>' is not an absolute path; every process must resolve the same lock directory``
   * - No deployment repo root
     - ``guarded runs need var/guarded_run: no deployment repo root found (resolved <root>, which holds no profile.yml or config.yml). Outside a deployment, name the lock directory with OSPREY_GUARDED_RUN_DIR.``
   * - Directory cannot be created
     - ``guarded runs need <lock directory>: cannot create <directory>: <error>``
   * - Directory not writable
     - ``guarded runs need <lock directory>: <directory> is not writable.``

What the lock does not do
=========================

The lock writes nothing back; the result lists every setpoint a run moved with
its old value and names those the tool wrote back.

- The lock records and restores nothing.
- A measurement pyAML's own tool runs writes the setpoint it was stepping back
  to its value before the measurement when it stops or fails: ``orm`` and
  ``dispersion`` stepped bipolar, ``trm`` and ``crm`` stepped by magnet, and
  ``chromaticity_monitor``.
- A measurement OSPREY steps itself leaves every setpoint where it stopped:
  ``orm`` and ``dispersion`` stepped unipolar, ``trm`` and ``crm`` stepped by
  group. A ``crm`` by group still has its RF frequency written back, by the
  chromaticity monitor it reads.
- A measurement that writes the shared supplies of a magnet writes each back
  when it completes, stops or fails, however it is stepped.
- A killed run writes nothing back.
- ``pyaml_measure`` and ``pyaml_apply`` list in their result every setpoint
  whose write may have gone out, a write whose outcome is unknown included,
  with its value before the call (``moved``), whether the run completed,
  stopped or failed.
- ``pyaml_measure`` also names the setpoints of ``moved`` whose last write put
  that value back (``restored``). A write back that raised, or whose outcome is
  unknown, is not named there. Every other setpoint of ``moved`` is in
  ``not_restored``, mapped to why; the key is absent when all are back.
- A run that reaches the execution timeout is interrupted as a cancelled run
  is, so it stops, writes back and reports as one. A run still alive 30
  seconds later is killed.
- A run killed outright cannot list values, and its failure names the channels
  it attempted.
- The agent's own Python lists nothing; its writes are in the run's write
  ledger.
- The putting back of a stepped knob inside a measurement is pyAML's own.

.. seealso::

   :doc:`/architecture/safety-chain`
      The checks every write passes, under the lock or not.

   :doc:`connectors`
      The checked write every write goes through.

   :doc:`/how-to/pyaml/index`
      ``pyaml_measure`` and what its result lists.
