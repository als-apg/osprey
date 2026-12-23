.. _optimizer-set-up:

====================
Set Up the Optimizer
====================

Use this page when you deploy OSPREY at a facility and want the optimizer
there. It shows how to turn the optimizer on in a profile and how to describe
your machine in environment files. It also tells what limits the writes of a
run.

You need a deployment repository with a ``profile.yml``
(:doc:`/how-to/build-profiles`) and Docker or Podman for ``osprey up``. For
the Virtual Accelerator, the simulator must run in its own container.

A project made with the ``demo`` preset has all of this. Its profile turns the
optimizer on, and it has two environment files for the Virtual Accelerator.
For a demo project, you need none of these steps. Go to
:ref:`optimizer-first-run`.

.. _optimizer-turn-on:

Turn it on
==========

#. Put your environment files in a directory of the deployment repository,
   for example ``optimizer/environments/``. To write a file, see
   :ref:`optimizer-environment-files`.

#. Add these blocks to ``profile.yml``. If the profile already has a
   ``web_panels``, ``skills`` or ``config`` block, add the entries to it.

   .. code-block:: yaml

      # The optimizer service and its Redis job store. The service gets the
      # directory of environment files read-only.
      optimizer:
        environments_dir: optimizer/environments

      # The optimizer-web sidecar, which serves the OPTIMIZER tab.
      optimizer_web: {}

      web_panels:
        - optimizer            # the OPTIMIZER tab

      skills:
        - operating-optimizer  # how the agent drafts a run

      config:
        # The optimizer MCP server of the agent. It is off by default.
        claude_code.servers.optimizer.enabled: true

#. In a multi-user deployment, do not put ``optimizer`` in the ``web_panels``
   of ``profile.yml``. Put it in the ``web_panels`` of each login that may
   write. In a demo project, these logins are ``tiers/readwrite.yml`` and
   ``tiers/admin.yml``. A run writes for the login that starts it. On a
   read-only login, every run ends before its first write.

#. Render the deployment and start it:

   .. code-block:: console

      $ osprey build
      $ osprey up -d

:ref:`profile-optimizer` gives the keys of the ``optimizer:`` block. Without
``environments_dir``, the service offers only the installed plugins.

``osprey build`` refuses a profile with one of these errors:

- An ``optimizer_web:`` block with no ``optimizer:`` block
- The ``optimizer`` panel with no ``optimizer_web:`` block
- ``claude_code.servers.optimizer.enabled: true`` with no ``optimizer:``
  block
- An unknown key in ``optimizer:`` or in ``optimizer_web:``

``osprey up`` starts three containers:

.. list-table::
   :header-rows: 1
   :widths: 30 50 20

   * - Container
     - What it does
     - Port
   * - ``<project>-optimizer``
     - The optimizer service. It reads the environment files, keeps the
       drafts and runs, and writes to the machine.
     - Slot 82, ``10082`` at the default base
   * - ``<project>-optimizer-redis``
     - The job store of the service. Only the service can reach it.
     - None
   * - ``<project>-optimizer-web``
     - The ``optimizer-web`` sidecar. It serves the OPTIMIZER tab and sends
       the actions of the tab to the service.
     - Slot 83, ``10083`` at the default base

The two ports are published on ``deployment.bind_address``, which is
``127.0.0.1`` by default (:ref:`reference-ports`). The first ``osprey up``
builds the optimizer image on this host. To run a published image, set
``OSPREY_OPTIMIZER_IMAGE`` to its name.

``osprey up`` also writes the launch token ``OPTIMIZER_LAUNCH_TOKEN`` into the
project ``.env`` when the token is not set. Only the optimizer service and the
sidecar get this token, and the service starts or resumes a run only with it.

The service keeps the results of each run in the volume ``optimizer_results``
and its jobs in the volume ``optimizer_redis``. ``osprey down`` keeps both.

Check that it runs
==================

#. Run ``osprey status``. Make sure that its containers section shows the
   three containers and that each one runs.

#. Run ``osprey logs optimizer``. For each environment file, the log has a
   line *Loaded environment file* with the name and the path of the file.

#. Open the OPTIMIZER tab in the web terminal. The status chip shows
   *connecting…* for a short time. Then the stage shows *No draft and no run*.

#. In the chat, ask the agent:

   .. code-block:: text

      List the optimizer environments.

   The agent calls ``list_environments`` and gives the name of each
   environment.

.. figure:: /_static/screenshots/optimizer_empty_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The OPTIMIZER tab after the first start: the stage No draft and no run with the button New run, and the guide How a run works in the inspector

.. figure:: /_static/screenshots/optimizer_empty_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The OPTIMIZER tab after the first start: the stage No draft and no run with the button New run, and the guide How a run works in the inspector

A new deployment: no draft, no run and no past run. Captured with OSPREY
|captured_optimizer_empty|.

If the chip shows *Service unreachable*, or the agent finds no environment,
see *When it does not work* at the end of this page.

.. _optimizer-environment-files:

Write an environment file
=========================

An environment tells the optimizer service which knobs a run may set and what
the run measures. Write one YAML file for each environment.

The service reads each file that ends in ``.yml`` or ``.yaml`` in the
directory that ``environments_dir`` names. It does not read subdirectories. A
file is at most 256 KiB. Two files with the same ``name`` are refused. The
Python executor of the agent cannot write into this directory.

An example
----------

The demo project has this file,
``optimizer/environments/va_horizontal_orbit.yml``:

.. literalinclude:: ../../../../src/osprey/templates/apps/demo/optimizer/environments/va_horizontal_orbit.yml
   :language: yaml

The file gives one knob, horizontal corrector 01, with a safe range of -12 to
12 A and a step of 0.01 A. The observable ``orbit_rms_x`` is the RMS of the
horizontal position at 72 BPMs, and a run makes it lower. The preset
``gentle`` moves the corrector at most 1 A from its setpoint.

The keys
--------

The keys of a file:

.. list-table::
   :header-rows: 1
   :widths: 27 17 56

   * - Key
     - Default
     - Use
   * - ``name``
     - Required
     - The name of the environment for the service and the agent: letters,
       digits, ``_`` and ``-``. The first character is a letter or a digit.
   * - ``display_name``
     - Empty
     - The name of the environment in the tab. When it is empty, the tab
       shows ``name`` with a space for each ``_`` and capital first letters.
   * - ``description``
     - Empty
     - The tab shows it in the tooltip of the environment.
   * - ``variables``
     - Required
     - The knobs, at least one. The key of a knob is its setpoint channel.
   * - ``observables``
     - Required
     - The measurements, at least one. The key of an observable is its name.
   * - ``default_objective``
     - None
     - The objective that the set-up form selects first. It must be an
       observable that can be an objective.
   * - ``settle_seconds``
     - ``0.0``
     - The time to wait after the readbacks agree, before the run reads the
       observables.
   * - ``readback_timeout_seconds``
     - ``5.0``
     - The longest time for the readbacks to agree after a write.
   * - ``presets``
     - None
     - Named start set-ups (:ref:`optimizer-presets`).

.. figure:: /_static/screenshots/optimizer_setup_environment_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The set-up form of the OPTIMIZER tab with Horizontal orbit in the Environment field and Horizontal orbit RMS in the Objective field

.. figure:: /_static/screenshots/optimizer_setup_environment_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The set-up form of the OPTIMIZER tab with Horizontal orbit in the Environment field and Horizontal orbit RMS in the Objective field

The set-up form shows the ``display_name`` of the environment and of the
objective, and the ``description`` of the knob and of the preset. The
**Environment** list also holds *Vertical orbit*. Captured with OSPREY
|captured_optimizer_setup_environment|.

The keys of a knob, under ``variables``:

.. list-table::
   :header-rows: 1
   :widths: 27 17 56

   * - Key
     - Default
     - Use
   * - ``setpoint``
     - The key
     - The channel that a run writes.
   * - ``readback``
     - ``setpoint``
     - The channel that a run reads back after a write.
   * - ``min``, ``max``
     - Required
     - The safe range. ``max`` must not be less than ``min``.
   * - ``step_size``
     - Required
     - The step, more than 0. Each value that a run writes is on this grid.
   * - ``description``
     - Empty
     - The name of the knob in the tab. When it is empty, the tab shows the
       channel.
   * - ``readback_tolerance``
     - ``step_size``
     - How near the readback must come to the value written.

The keys of an observable, under ``observables``:

.. list-table::
   :header-rows: 1
   :widths: 27 17 56

   * - Key
     - Default
     - Use
   * - ``channel``
     - None
     - One channel to read. Give ``channel`` or ``reduce``, not both.
   * - ``reduce``, ``channels``
     - None
     - ``rms``, ``mean`` or ``max`` of the channels in the ``channels`` list.
   * - ``direction``
     - ``MAXIMIZE``
     - ``MAXIMIZE`` or ``MINIMIZE``, for a run with this objective.
   * - ``display_name``
     - Empty
     - The name of the objective in the tab. When it is empty, the tab shows
       the key.
   * - ``selectable_as_objective``
     - ``true``
     - ``false`` keeps the observable out of the list of objectives.
   * - ``target_value``
     - None
     - A value to reach. The run summary that the agent reads gives the best
       value as a percent of it.

A knob and an observable can also give ``units``. An observable can also give
a ``description``.

In a channel name, ``{01..72}`` stands for 72 channels, from ``01`` to ``72``.
Each number has the width of the first number in the range. A range that goes
down, such as ``{72..01}``, is refused.

Knobs and the limits database
-----------------------------

Keep each safe range inside the entry of its channel in the limits database.
In a demo project, this database is ``facility/limits.yaml``. When the service
opens an environment for a draft, it cuts each safe range to these limits. It
refuses the environment in two cases:

- The channel is read-only: *Variable '<name>': its setpoint <channel> is
  read-only in the channel limits database*
- The safe range is fully outside the limits: *Variable '<name>': the
  environment's range [<min>, <max>] does not meet the channel limits [<lo>,
  <hi>] of <channel>*

When a file is bad or changes
-----------------------------

The service reads all the files when it starts. One bad file stops the
service, so no environment loads. Then ``osprey logs optimizer`` shows
*FATAL: Failed to initialize environment registry:* and the reason, for
example:

- *Field required*: the file does not give a required key.
- *Extra inputs are not permitted*: the file gives an unknown key.
- *an observable names either `channel`, or `reduce` with `channels`*
- *no observable is selectable as an objective*
- *Environment '<name>' is declared twice (second in <path>)*

After you add or change a file, restart the optimizer service.

.. warning::

   A restart of the service cancels a run that writes. A cancelled run
   restores nothing. Restart the service only when no run is active.

To restart the full deployment, run ``osprey restart -d``. To restart only the
service, restart the container ``<project>-optimizer`` with ``docker restart``
or ``podman restart``.

.. _optimizer-presets:

Add presets
===========

A preset is a named start set-up in an environment file. When a draft names a
preset, the preset fills each field that the draft does not set. A preset can
give these keys:

- ``variables``: the knobs of the run. Without it, the run has all knobs.
- ``variable_overrides``: for each knob, a window and a different
  ``step_size``.
- ``algorithm``: the method, one of ``random``, ``latin_hypercube``,
  ``upper_confidence_bound``, ``expected_improvement``, ``baxus``,
  ``neldermead``, ``extremum_seeking``, ``rcds``, ``nsga2`` and ``cnsga``.
- ``n_iterations``: the number of iterations.
- ``objective_name``: the objective.
- ``display_name`` and ``description``: the words that the **Start from**
  list of the set-up form shows.

A window in ``variable_overrides`` is ``min`` and ``max``, or ``window_abs``,
or ``window_fraction``. The last two give a search window around the setpoint
of the knob. The service reads this setpoint on the control target when it
makes the draft:

- ``window_abs: 1.0`` gives a window from 1.0 below the setpoint to 1.0 above
  it.
- ``window_fraction`` is the full width of the window as a fraction of the
  safe range. An example is a safe range of -12 to 12 A. Then
  ``window_fraction: 0.1`` gives a window of 1.2 A each side of the setpoint.

The service then cuts the window to the safe range and puts its ends on the
step grid. The stored draft keeps the result as a fixed ``min`` and ``max``.
The demo file ``va_vertical_orbit.yml`` has two presets:

.. literalinclude:: ../../../../src/osprey/templates/apps/demo/optimizer/environments/va_vertical_orbit.yml
   :language: yaml
   :start-at: presets:

The service checks each preset when it reads the file, and a bad preset stops
the service. The checks are:

- The key of a preset has only letters, digits, ``_`` and ``-``.
- The preset names only knobs of the file. ``variable_overrides`` names only
  knobs in the ``variables`` of the preset.
- ``objective_name`` is an observable that can be an objective.
- ``n_iterations`` is 1 or more.
- One knob uses one kind of window: ``min`` and ``max``, ``window_abs`` or
  ``window_fraction``.

Keep the full width of each window at or below the ``max_step`` of the channel
in the limits database. The service refuses a draft with a wider window.

Plugin environments
===================

An environment file only names channels. Some machines need more than
channels, for example composite objectives or machine checks. For these, write
a Python class and register it in the entry-point group
``osprey.optimizer.environments``. The service loads only the plugins that
``OPTIMIZER_PLUGINS`` names, with commas between the names. If this variable
names a plugin that is not installed, the service does not start.

.. warning::

   A plugin is trusted code that runs inside the optimizer service. A plugin
   that writes through its own client, not through the control-system
   connector, is outside the write authorization, the write switch and the
   put-log. Install only a plugin that you trust with the machine.

.. _optimizer-write-bounds:

What bounds a run's writes
==========================

From the outside in, these layers bound each write of a run:

#. **The control target and the execution mode.** A draft names one control
   target: ``va`` (**Virtual**), ``standin`` (**Rehearsal**) or ``live``
   (**Live**). The run writes only there. A draft from the agent is always
   for the control target of the session
   (:doc:`/how-to/control-systems/switch-control-target`). With
   ``execution_mode: readonly``, the service refuses each write of the run.
#. **The tier and the write switch of the login.** On a login with the tier
   ``never``, the run ends before its first write. When the write switch is
   at *allowed*, the run gives itself a write authorization. At *off* or
   *asked*, the run writes a request and waits for approval
   (:ref:`web-terminal-approve-program`).
#. **The write authorization.** It names the setpoint channels, a range for
   each channel, a number of writes, an expiry and a lease. The number of
   writes is one for each evaluation, plus one for **Apply best** or
   **Restore start** (:ref:`how-to-write-from-a-program`).
#. **The safe range of the environment.** Each knob stays inside the ``min``
   to ``max`` of the environment file. The service checks each value before
   it writes.
#. **The limits database and max_step.** The service cuts each safe range to
   the limits of the channel. The connector checks the limits and
   ``max_step`` again on each write.
#. **The search window and the step grid.** The draft gives each knob a
   search window inside its safe range. Each point that the method picks is
   on the step grid, inside the window.
#. **The readback check and the settle time.** After each write, the run
   waits until each readback is within ``readback_tolerance`` of the value
   written. If this takes longer than ``readback_timeout_seconds``, the run
   fails with *Readback verification failed*. Then the run waits
   ``settle_seconds`` before it reads the objective.

A run writes for the login of the session that starts it. The sidecar sends
the account of the session with each start. The tier and the write switch of
that account apply to the run. The put-log names the service as
``osprey-optimizer``. :doc:`/architecture/safety-chain` describes the full
chain of write checks.

A session that names no account can also start a run, but the write request
of that run may be refused. Before the start, the review of the draft shows
this advice: *This session names no account, so the run's writes may be
refused (owner_unknown). On a multi-user deployment, open the panel from your
own web terminal. On a single-user one, keep deployment.bind_address on
loopback, give deployment.host_identity a lowercase name, and rebuild.*

.. _optimizer-timers:

Timers and limits
=================

.. list-table::
   :header-rows: 1
   :widths: 34 36 30

   * - What
     - Value
     - How to change it
   * - The service keeps a draft that nobody started
     - 10 minutes after its last save
     - Fixed
   * - A write request waits for approval
     - 15 minutes, then the run ends
     - ``OPTIMIZER_AUTHORIZATION_WAIT_S``
   * - A write authorization expires
     - 8 hours after the request, always less than 24 hours
     - ``OPTIMIZER_AUTHORIZATION_EXPIRES_S``
   * - The lease of a write authorization
     - 60 seconds, renewed every 20 seconds
     - Fixed
   * - The service keeps the status of an ended run
     - 1 hour after the end
     - Fixed
   * - Runs at one time
     - 1. A draft does not count.
     - Fixed
   * - Writes in one write authorization
     - At most 100000. A run that needs more ends before its first write.
     - Fixed

The two variables are in seconds, and the optimizer service reads them in its
container. To set one, list its name in ``services.optimizer.env`` under
``config:``. Then give it a value in the project ``.env``.

What the sidecar keeps
======================

In the OPTIMIZER tab, **Remove from history** takes a past run out of the
list. It does not delete the run. For each account, the sidecar keeps a list
of the past runs that the account removed. Sessions that name no account share
one list.

The lists are in the file ``hidden-runs.json``, in the state directory of the
sidecar. In the deployment repository, this directory is
``var/state/optimizer-web/``. The runs stay on the optimizer service, and the
agent can still read them. The sidecar keeps no other state of its own.

Agent access
============

The ``optimizer`` MCP server gives the agent access to the optimizer service.
The server has no launch token. So the agent can draft a run, but it cannot
start, resume or restore a run. A person starts each run in the OPTIMIZER tab.

.. list-table::
   :header-rows: 1
   :widths: 40 46 14

   * - Tool
     - What it does
     - Asks first
   * - ``list_environments``, ``get_environment``, ``environment_status``,
       ``read_observables``, ``list_presets``, ``initial_bounds``,
       ``list_jobs``, ``get_job``, ``current_job``, ``get_job_config``,
       ``list_results``, ``get_result``, ``preview_restore``,
       ``list_models``
     - Reads the environments, the machine of the session, the drafts, the
       runs, the past runs and the saved models. ``preview_restore`` shows
       what a restore would write, and writes nothing.
     - No
   * - ``create_draft``, ``update_draft``
     - Makes or changes a draft for the control target of the session. A
       draft writes nothing to the machine.
     - No
   * - ``pause_job``, ``cancel_job``
     - Pauses or cancels a run.
     - Yes

The skill ``operating-optimizer`` tells the agent the steps to draft a run and
what to tell the operator. The agent gets this skill only when the
``optimizer`` server is enabled. :doc:`/architecture/mcp-servers` describes
the server.

.. dropdown:: When it does not work
   :color: info
   :icon: question

   **There is no OPTIMIZER tab.** The ``web_panels`` list of the login does
   not have ``optimizer``. In a demo project, the read-only login has no tab.
   Add ``optimizer`` to the ``web_panels`` of the login. Then run
   ``osprey build`` and ``osprey up -d``.

   **The tab shows** *Service unreachable*. The sidecar cannot reach the
   optimizer service. Run ``osprey status`` and ``osprey logs optimizer``.
   The line *FATAL: Failed to initialize environment registry:* names a bad
   environment file or a plugin that is not installed. Correct it and restart
   the service. The line *FATAL: Redis unreachable at* tells you that the job
   store does not answer.

   .. figure:: /_static/screenshots/optimizer_unreachable_light.png
      :class: only-light
      :figclass: only-light
      :width: 100%
      :alt: The OPTIMIZER tab with the status chip Service unreachable, the banner with the error, and the stage The optimizer could not be read with its Retry button

   .. figure:: /_static/screenshots/optimizer_unreachable_dark.png
      :class: only-dark
      :figclass: only-dark
      :width: 100%
      :alt: The OPTIMIZER tab with the status chip Service unreachable, the banner with the error, and the stage The optimizer could not be read with its Retry button

   The banner under the toolbar gives the error. Captured with OSPREY
   |captured_optimizer_unreachable|.

   **No environment is listed.** Look for these causes:

   - The ``optimizer:`` block has no ``environments_dir``. Add it, then run
     ``osprey build`` and ``osprey up -d``.
   - A file name does not end in ``.yml`` or ``.yaml``. Rename the file,
     then restart the service.
   - The service started before you added the file. Restart the service.

   **The service refuses a draft for** ``max_step``. The message is *Variable
   '<name>': its search window [<min>, <max>] is wider than the max_step <s>
   its setpoint <channel> allows in one write, so moves inside it, and a
   restore across it, would be refused. Narrow the window to at most <s>.*
   Use a smaller ``window_abs`` or ``window_fraction`` in the preset, or
   nearer **From** and **To** values in the set-up form.

   **A run ends with** ``owner_unknown``. The session that started the run
   named no account. On a multi-user deployment, open the tab from your own
   web terminal. On a single-user deployment, keep ``deployment.bind_address``
   on loopback and give ``deployment.host_identity`` a lowercase name. Then
   run ``osprey build`` and ``osprey up -d``.

   **Start answers that launch is disabled.** The message is *Not started.
   launch disabled: OPTIMIZER_LAUNCH_TOKEN is not configured*. The optimizer
   container has no launch token. Run ``osprey restart -d``. It writes the
   token into ``.env`` when the token is not set, and it makes the containers
   again.

.. seealso::

   :ref:`profile-optimizer`
      The keys of the ``optimizer:`` block, the write authorization and the
      reasons a run ends.

   :ref:`optimizer-tab`
      Each screen of the OPTIMIZER tab.

   :ref:`web-terminal-approve-program`
      How to approve or decline the write request of a run.

   :doc:`/architecture/safety-chain`
      The full chain of checks before a write reaches the machine.
