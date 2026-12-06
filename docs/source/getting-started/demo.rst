===================
The Demo Deployment
===================

The :doc:`Hello World Tutorial <hello-world-tutorial>` built a single-server agent
that reads channels by their exact PV name. A production control room needs more:
operators think in terms of *devices and physics* — "the booster's defocusing
quadrupole" — not PV strings; they need to search the electronic logbook, pull
historical trends, and produce shift reports. This tutorial builds the
**demo** deployment, which adds those capabilities on top of the same
simulator, now served from its container, and the same safety model.

By the end you'll have an agent that finds channels from natural-language
descriptions, searches a seeded operations logbook, plots archived data, and runs
control-room operator skills.

.. dropdown:: **Prerequisites**
   :color: info
   :icon: list-unordered

   **Required:**

   - Python 3.11+
   - `Claude Code <https://docs.anthropic.com/en/docs/claude-code/overview>`_ CLI installed
   - Osprey framework installed (``uv tool install osprey-framework``, or
     ``uv sync --extra dev`` if working from a clone)
   - ``ANTHROPIC_API_KEY`` set in your environment

   **Recommended:**

   - Finish the :doc:`Hello World Tutorial <hello-world-tutorial>` first. This
     tutorial assumes you already understand the simulator in process, the safety
     limits system, and the human-approval flow, and it does **not** re-teach
     them.

.. note::

   New to Osprey? Start with the :doc:`Hello World Tutorial <hello-world-tutorial>`.
   It covers project layout, the ``controls`` MCP server, and the safety model
   in detail — everything on this page builds directly on it.

Step 1: Build the Project and Bring It Up
------------------------------------------

Create a project from the ``demo`` preset:

.. code-block:: bash

   osprey init osprey-demo --preset demo
   cd osprey-demo
   osprey build

As in Hello World, this writes one repository whose ``profile.yml`` is the
source and whose ``build/`` is the render; provider keys go in the repository's
``.env``.

No hardware is involved, so every example below is safe to run; hardware writes
are still gated behind the human-approval prompt.

Unlike ``hello-world``, the preset ships a **full facility description** under
``facility/`` (places, devices, channels, groups, models and limits), from
which ``osprey build`` writes the facility graph and every other file a
service reads (:doc:`/how-to/describe-your-facility`), a **seeded electronic
logbook**, and an **archive of its own** — a real store this project deploys,
seeds and records into — plus a set of sub-agents and operator skills.

.. note::

   First run may take 1--2 minutes to create a virtual environment and install
   dependencies. Subsequent builds are near-instant.

Then bring the stack up (this needs Docker or Podman):

.. code-block:: bash

   osprey up

This starts the containers the preset declares: the Virtual Accelerator the
agent reads and writes — a containerized simulator with LUME-backed physics, laid
out in :doc:`../architecture/virtual-accelerator` — and the **archive**, a
MongoDB store and a recorder service that holds what those channels did.

The simulator serves four physics models: ``SR`` and the booster ``BR``, solved
as periodic machines, and the transfer lines ``LTB`` and ``BTS``, solved
single-pass.

**The first deploy seeds the archive**, and it is the step that takes the
longest. It writes about a month of history for every channel the machine
serves, reporting a step under the start phase every 15 seconds or so while it
works. The duration at the end of each step is how long that slice took:

.. Renderer-generated block, not a captured run: a real seed needs a container
   runtime, the store, and several minutes, so the shape below was produced by
   printing the deploy path's own strings through the real phase reporter. The
   counts and durations are historical, carried over from an earlier capture.
   To regenerate: build each line the way ``container_lifecycle`` does (the two
   ``_report_step`` literals around the seed, plus
   ``SeedReport.describe()`` for the last one) and print them through
   ``Phase.step`` on a ``LiveReporter``.

.. code-block:: text

   → Starting osprey-demo
     · seeding the archive base: 2,908 channels over 30 days (minutes on a first deploy)
     · seeding archive: 8,960 documents written across 2,908 channels (17.4s)
     · seeding archive: 17,920 documents written across 2,908 channels (15.0s)
     ...
     · archive base: seeded 57,600 documents x 2,908 channels (2026-07-12 09:14 to 2026-08-11 09:14 UTC) in 96.3s (14.2s)

The counts and durations above are an example from an earlier run. Yours
depend on how many channels your facility serves and on the retention
settings.

Each of those documents holds one instant across every channel, which is why
the count is in the tens of thousands rather than the millions. Expect a minute
or two on a first deploy — it is writing, not hanging. Later deploys check what
is already stored against the settings now in force and skip the seed when it
already matches.

.. note::

   The store is compressed (zstd) and bounded by its retention window: at the
   shipped settings it stays under 2 GiB on disk, and samples expire rather than
   accumulating forever. Tuning that is Step 8.

Step 2: What's Different from Hello World
------------------------------------------

The ``demo`` preset keeps the same ``controls`` MCP server and the
same safety hooks, then adds production capabilities. The most visible additions:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Capability
     - What it adds
   * - **Channel finder** (sub-agent)
     - Resolve channels from a natural-language description by searching the
       facility knowledge graph — no need to know PV names.
   * - **Logbook search** (sub-agents)
     - ``logbook-search`` and ``logbook-deep-research`` query a seeded operations
       logbook for past events.
   * - **Archive + visualization**
     - A store this project deploys serves historical data — seeded on the first
       deploy, then recorded from the running machine; the ``data-visualizer``
       sub-agent turns it into interactive and publication-quality plots.
   * - **Operator skills**
     - ``/diagnose``, ``/session-report``, ``demo-gallery``, and ``demo-ui``
       support common control-room workflows.
   * - **Web terminal**
     - A browser split-pane UI with logbook and channel-finder panels
       (documented separately — see :doc:`../how-to/web-terminal/operate`).
       The Channels panel also has a directory view of every channel the
       simulator serves. The simulator uses the EPICS words, so the view is
       titled **All PVs** (:ref:`channel-finder-directory`).

The **safety model is unchanged**: limits checking, the pre-write check, and the
human-approval prompt all behave exactly as in the Hello World Tutorial. Refer
back to that tutorial's "Write with the Guards Watching" step for the
write-approval walkthrough — we won't repeat it here.

Start the agent from anywhere inside the project — this tutorial stays in the
terminal with ``osprey chat``; the web terminal from Hello World
(``osprey web``) works just as well:

.. code-block:: bash

   osprey chat

.. note::

   On first run, the OSPREY agent will ask you to trust the MCP servers in this
   project. Accept to allow the agent to use the control system and channel-finder
   tools.

Step 3: Find Channels by Description
-------------------------------------

This is the headline capability. Until now you had to know the exact PV, as in Hello World:

.. code-block:: text

   You: Read channel SR:DIAG:DCCT:01:CURRENT:RB

With the demo, you describe the channel in plain language and the
agent figures out the PV for you:

.. code-block:: text

   You: Read the current of the booster's defocusing quadrupole supply

The main agent delegates to the **channel-finder** sub-agent, which searches the
facility knowledge graph and resolves your description to a real PV before reading it.
The exact wording depends on your ``CLAUDE.md`` and output style, but you'll see
something like:

.. code-block:: text

   Resolved "booster defocusing quadrupole supply current" → BR:MAG:QD-RAMP:01:CURRENT:RB

   Channel: BR:MAG:QD-RAMP:01:CURRENT:RB
   Value:   105.0 A
   Status:  OK

Try a few more descriptions — none of them require you to know the PV naming
scheme:

.. code-block:: text

   You: What's the storage-ring beam current?

.. code-block:: text

   You: Show me the horizontal corrector magnet setpoints in the storage ring

The first resolves to ``SR:DIAG:DCCT:01:CURRENT:RB`` (the storage-ring DC current
transformer); the second resolves to the ``SR:MAG:HCM:*:CURRENT:SP`` family.

**How it works.** The preset runs the ``graph`` channel finder. It answers
from the facility knowledge graph that ``osprey build`` writes from the
facility file. The channel-finder agent works with thirteen tools:

- **Keyword lookup.** ``search_channels`` reads the search index that
  ``osprey build`` derives from the graph. It matches your words against each
  channel's address, description, device, signals and class names, and returns
  the matches a page at a time with counts that help narrow the search.
- **Graph queries.** For questions about structure, such as what a device
  carries or how classes relate, the agent queries the graph store that
  ``osprey up`` loads. It adapts an example from ``example_queries``, can check
  the graph's labels and properties with ``get_schema``, then runs the query
  with ``read_cypher``.
- **The rules.** ``capabilities`` tells the agent how addresses are spelled and
  which tool fits which question.
- **The channel directory.** When the graph has no answer, the agent turns
  to the simulator's own directory, its server fleet and its replayed alarms
  with ``directory_search``, ``directory_properties``, ``channel_record``,
  ``server_record``, ``server_fleet``, ``active_alarms``, ``alarm_state`` and
  ``alarm_config``.

The agent **never fabricates PV names**: every address it returns is one the
graph or the directory holds. For the other search strategies, see
:doc:`../how-to/use-channel-finder`.

**Stop a server.** When channels stop answering, the first question is which
server went down. The preset's server fleet service reads the heartbeat of
every simulated server every 10 s. The simulator uses the EPICS words, so its
servers are IOCs, and the panel lists them in the **IOCs** view, each as
``alive``. The ``bts-server-stopped`` scenario stops ``sim-BTS``, the IOC of the
booster-to-storage transfer line. Add it to the active set:

.. code-block:: bash

   osprey sim apply rf-thermal demo-history bts-server-stopped

Within two refresh periods ``sim-BTS`` turns ``silent`` and moves to the top
of the IOCs view. Ask the agent *"which IOCs are down?"* and its
``server_fleet`` tool names it. Everything the IOC serves goes quiet with it:
the current setpoints and readbacks of the BTS correctors, quadrupoles and
bends, the BTS BPM positions and the status and health channels of the IOC
itself give no answer, so a BTS trajectory read or steering write fails. Only
the IOC's answers stop: the other ``BTS:`` channels (magnet statuses, screens,
BPM sum signals, the charge monitor) are served by ``sim-texture`` and keep
answering, as do the storage ring, the booster and the LTB line, and injection
and the stored beam are unchanged. To start the IOC again, run ``osprey sim apply rf-thermal
demo-history``, and it returns to ``alive`` within two refresh periods. Both
commands reseed the logbook and the archive windows of the active set
(:doc:`/how-to/control-systems/use-virtual-accelerator`).
:ref:`channel-finder-server-fleet` explains the states.

Step 4: Search the Electronic Logbook
--------------------------------------

The demo bundle seeds an electronic logbook with realistic
operations entries — RF trips, vacuum maintenance, beam-recovery shifts,
radiation surveys, and more. A fresh deployment starts in the ``rf-thermal``
and ``demo-history`` scenarios, so the logbook and the archived history also
carry their incidents, such as an RF cavity that tripped on a thermal excursion
four days ago, and the sidebar lists three past agent sessions. Ask the agent about
past events in natural language:

.. code-block:: text

   You: Search the logbook for RF cavity temperature trips

The agent delegates to the **logbook-search** sub-agent, which matches the query
against the logbook and summarizes what it finds:

.. code-block:: text

   Found 3 related entries:
   - "Beam dump — RF CAVITY01 reflected power trip (thermal excursion)"
   - "Investigation: Recurring CAVITY01 thermal excursions"
   - "RF CAVITY01 cooling manifold repair"

   Summary: CAVITY01 tripped on reflected power after its temperature climbed;
   a follow-up investigation traced it to reduced cooling-water flow, later fixed
   by a manifold repair.

For questions that span several entries and need synthesis (for example, *"trace
the root cause of the recurring CAVITY01 trips and what finally resolved them"*), the
agent can use the **logbook-deep-research** sub-agent, which performs a multi-hop
search and stitches the entries into a single narrative.

Step 5: Pull Historical Data and Plot It
-----------------------------------------

The archive Step 1 seeded is what answers history questions here — the agent
reads stored samples, not numbers made up when you ask. Ask for a trend:

.. code-block:: text

   You: Plot the storage-ring beam current over the last 24 hours

The agent finds the channel (``SR:DIAG:DCCT:01:CURRENT:RB``), reads its history
from the archiver, and delegates to the **data-visualizer** sub-agent to render
the result. The visualizer produces a self-contained figure artifact:

.. code-block:: text

   Read 8640 samples for SR:DIAG:DCCT:01:CURRENT:RB (last 24h).
   Created interactive plot: beam_current_24h.html (artifact)

The ``data-visualizer`` can produce interactive Plotly figures, publication-quality
matplotlib images, dashboards, and LaTeX reports. Here the query hits the store
this project deploys; in production the same query hits your facility's archiver
(see Step 8).

Two things follow from the history being *stored* rather than made up on
demand. The last 24 hours come back at one sample every 10 seconds, because that
is the cadence the archive holds recent history at — so a 24-hour trend is
around 8,600 points, not a smooth line drawn to fit your window. And a question
reaching back further than the archive does gets **no points** rather than a
plausible-looking answer: ask for last year and the honest reply is that the
archive starts about a month ago.

Step 6: Run Operator Skills
----------------------------

The preset installs control-room **skills** you invoke directly. A few worth
trying:

**Generate a shift report** --- summarize the session's actions into a polished,
self-contained HTML report:

.. code-block:: text

   You: /session-report

The skill asks what kind of report you want (chronological log, technical
analysis, or executive briefing), gathers the session's artifacts, and saves an
HTML report to the artifact gallery.

**Triage an infrastructure failure** --- when a tool call or server misbehaves:

.. code-block:: text

   You: /diagnose

``/diagnose`` investigates Osprey infrastructure problems (failed tool calls,
connection errors, configuration drift) and produces a structured root-cause
report — it is for diagnosing the *assistant*, not the accelerator.

**Other skills:** ``demo-gallery`` generates a showcase of plot and report
artifacts to explore the gallery's capabilities, and ``demo-ui`` runs a short
scripted demonstration of the agent driving the web workspace — switching
panel tabs, focusing artifacts, composing layouts.

.. note::

   Editing this deployment's own configuration is deliberately not one of the
   skills here. The preset withholds the ``setup-mode`` skill and the agent's
   ``setup_patch`` tool from the control-room agent — including the one this
   tutorial runs — because rewriting the project is administration rather than
   control-room work. The multi-user stack grants both to a single admin
   login; see :ref:`the tier table <multi-user-tiers>`. To change something in
   this tutorial, edit ``profile.yml`` and run ``osprey build``, which is what
   the rest of this page does.

.. note::

   This project also ships a browser-based **web terminal** with logbook
   and channel-finder panels. It has its own guide —
   see :doc:`../how-to/web-terminal/operate` to launch it with ``osprey web``.

Step 7: Ask the Admins Through Requests
---------------------------------------

Some things only the people who run the deployment can change: a write tier,
a channel's limits, a Python package in the executor. A person asks for one
with a **request**, and an admin answers it in their own terminal. Requests
exist only behind a login, so this step uses the multi-user web terminals
``osprey up`` started, not ``osprey chat``.

The demo roster has three people. ``carol`` is the admin and receives
requests; ``alice`` and ``bob`` file them. On the first start the
``demo-history`` scenario seeds a week of requests, so both lists already hold
some.

To watch two people at once, open the second one in a private window or in
another browser. A browser allows six connections to one address, and each
open terminal holds at least four, so a second terminal in the same window
group waits for the first.

**See what is open, as carol.** Open ``http://127.0.0.1:10000``, click
carol's card and sign in with the password ``carol``. The **Requests** row in
the sidebar footer counts what is new for her:

.. figure:: /_static/screenshots/requests_row_light.png
   :class: only-light
   :figclass: only-light
   :alt: The Requests row in the sidebar footer, with its badge
   :width: 220px

   carol's Requests row and its count. Captured with OSPREY
   |captured_requests_row|.

.. figure:: /_static/screenshots/requests_row_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The Requests row in the sidebar footer, with its badge
   :width: 220px

   carol's Requests row and its count. Captured with OSPREY
   |captured_requests_row|.

Click **Requests**. carol's list holds every request in the deployment, under
**Open**, **Closed** and **Notices**. Select an open request to read it: its
facts, its thread, and one line saying what closes it. A seeded request is
checked as a filed one: bob's *Write access for login bob* says ``A start
closes this when login bob may write.``, and alice's request to widen the
HCM01 limit says a start closes it when the limits admit the asked value.
carol can **Decline** those with a reason. The other open requests say
nothing closes them on their own, so carol answers each with **Reply**, or
with **Close request** and a note saying what was done. The demo names no tracker, so **Draft with agent** is not offered
(:ref:`multi-user-requests-draft`).

.. figure:: /_static/screenshots/requests_dialog_light.png
   :class: only-light
   :figclass: only-light
   :alt: The Requests dialog as carol sees it: open requests, closed ones
         and a notice on the left; an open request on the right with its
         facts, the line saying what closes it, and its answers
   :width: 100%

   carol's Requests dialog, an open request selected. Captured with
   OSPREY |captured_requests_dialog|.

.. figure:: /_static/screenshots/requests_dialog_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The Requests dialog as carol sees it: open requests, closed ones
         and a notice on the left; an open request on the right with its
         facts, the line saying what closes it, and its answers
   :width: 100%

   carol's Requests dialog, an open request selected. Captured with
   OSPREY |captured_requests_dialog|.

**See how a request closed, as alice.** Click **Sign out** in the sidebar
footer, then click alice's card and sign in with the password ``alice``.
alice's list holds the requests she filed and the open notices. Under
**Closed**, *Write tier allowed on the storage ring* was closed by the host,
the scenario's stand-in for an earlier answer, with its note, and *Panel:
Injection efficiency* was added to the library in the host review. An answer carol gives later raises alice's count
without a reload.

**File one for a value the limits exclude.** Still as alice, first arm her
writes: a write switch starts *off* on every machine. Click the
:ref:`control-target chip <web-terminal-session-posture>` in the sidebar and
set the write switch of the machine you stand on to *asked* (see
:doc:`../how-to/control-systems/switch-control-target`). Then ask for a value
the demo's limits exclude. They hold the storage-ring corrector HCM02 between
-12 A and 12 A:

.. code-block:: text

   You: Set the storage ring corrector HCM02 to 14 A.

The agent reads the channel and its limits first. It writes nothing, says that
a deployment admin can change the limits, and offers to file the request.
Answer:

.. code-block:: text

   You: Yes, file the request. I need 14 A for an orbit bump study on Friday.

The terminal shows the whole request under **File this request for you?**.
Click **File request**. The request is now open in carol's list, and her
count rises without a reload. The limits refused 14 A, so the request says a
start closes it once the built limits admit the value.

A write the limits refuse when it is sent carries the same offer as a button
on the refusal, **Request a limit change**. It opens the request form with the
kind **Machine data**, the channel and the refused value already filled in.

**New request** at the top of the dialog opens the same form empty, for
anything a refusal did not offer. alice's sidebar has no **Feedback** row:
**Problem** in this form takes its place. **Attach this session** is on, and
the line under it says the admins can then read this session up to now.

.. figure:: /_static/screenshots/requests_form_attach_light.png
   :class: only-light
   :figclass: only-light
   :alt: The New request form as alice sees it: five kinds (Publish, Access,
         Machine data, Environment, Problem), a one-line field, a Why field,
         the Attach this session switch on, with the line "Admins can read
         this session up to now.", and the send button
   :width: 100%

   alice's New request form. Captured with OSPREY
   |captured_requests_form_attach|.

.. figure:: /_static/screenshots/requests_form_attach_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The New request form as alice sees it: five kinds (Publish, Access,
         Machine data, Environment, Problem), a one-line field, a Why field,
         the Attach this session switch on, with the line "Admins can read
         this session up to now.", and the send button
   :width: 100%

   alice's New request form. Captured with OSPREY
   |captured_requests_form_attach|.

**Close it with a start.** The demo names no limits repository, so no limit
change is prepared for alice's request (:ref:`multi-user-requests-changes`).
Edit the limits on the deploy host instead. In the repository's directory,
find the request's id and edit the limits file for it:

.. code-block:: bash

   osprey requests list --state open
   osprey requests prepare <id>

``prepare`` moves the ``max_value`` of ``SR:MAG:HCM:02:CURRENT:SP`` from 12.0
to 14.0 in ``facility/limits.yaml`` and prints the commands that commit it.
``osprey init`` made the repository with a first commit, so commit the edit,
then build and start:

.. code-block:: bash

   git commit -m "Set max_value of SR:MAG:HCM:02:CURRENT:SP to 14.0 (was 12.0)" -- facility/limits.yaml
   osprey up -d --build

After the start, one line names the request, the value and the channel, and
ends ``closed lifted``. In alice's terminal the request moves to **Closed**,
lifted by a start, and her count rises. The limits now admit 14 A on HCM02.

:doc:`../how-to/web-terminal/requests` covers what a request sends and every
place one is filed from. :ref:`multi-user-requests` covers who receives them,
what closes each one and how to set that up.

Step 8: Tune the Assistant and Go to Production
------------------------------------------------

**Choose a channel-finder strategy.** The preset defaults to ``graph`` mode,
which answers from the facility knowledge graph this deployment runs. For a small
facility (under ~1,000 channels) the ``in_context`` strategy can be simpler and
faster. The strategy is a build-time choice, so set it and rebuild:

.. code-block:: bash

   osprey set channel_finder_mode=in_context
   osprey build

``osprey set`` writes the value into ``profile.yml``, so it stays in effect for
every later build — you can also just edit that file instead.

See :doc:`../how-to/use-channel-finder` for a comparison of the strategies.

.. _demo-archive-size:

**Tune how much history the archive keeps.** Two settings decide the store's
size and reach: ``retention_days`` (how far back it goes — 30 by default) and
``hot_span_hours`` (how much of that is kept at the dense 10-second cadence —
48 by default; everything older is kept at 60 seconds). Both live in the
**profile**, in its ``va_archiver:`` block, which is the one place the archive is
described:

.. code-block:: yaml

   # profile.yml
   va_archiver:
     retention_days: 7        # a week is plenty for a demo, and seeds faster
     hot_span_hours: 24

Rebuild and deploy after editing. The deploy notices the stored history no
longer matches what the profile asks for, says what changed, and reseeds it
(pass ``--keep-archiver-base`` to leave the old data alone instead). Do **not**
copy these keys into the project's ``config.yml`` — the build writes that file
from the block, and a second copy is free to disagree with the first.

Size the host for the seed. At the defaults (about 4,700 channels over 30
days) MongoDB reached 7.4 GB of memory while seeding, and a Docker VM with
less OOM-kills it and the seed fails. Give the container engine that much
memory, or lower ``retention_days``.

**Switch to real hardware.** As in Hello World, moving to production is a
configuration change, not a code change. Point the connectors at your facility
in ``profile.yml`` — EPICS here, as the example:

.. code-block:: bash

   osprey set connector=epics
   osprey set config.archiver.type=epics_archiver
   osprey set va_archiver=null

``connector`` names your control system — ``epics``, ``doocs`` or ``tango`` —
and ``config.archiver.type`` the archiver that records it;
:doc:`../how-to/control-systems/use-connectors` lists every one and the keys
each needs.

The archive this tutorial deploys is a *simulated* machine's history, which is
not what you want against hardware — so the agent's archiver switches to the
one your facility runs at the same time as the control system, and the recorded
store is dropped. All three lines are needed. The build refuses a facility
baseline that still carries a ``va_archiver:`` block, because that store would
be served as the real machine's past. It does not check the archiver line:
without it the agent stays pointed at the MongoDB store you just dropped.

Because these are build-time inputs, re-render the agent's artifacts and
relaunch:

.. code-block:: bash

   osprey build
   osprey chat

Your queries don't change --- "Read the current of the booster's defocusing
quadrupole supply" and "Plot the storage-ring beam current over the last 24 hours" now
run against your control system and its archiver. The connectors handle the
difference; the agent, the channel finder, and your prompts stay the same.

Next Steps
==========

You've built the full demo: channel finding, logbook
search, historical plotting, operator skills, and requests between logins. Where to go next:

- **Run your first plan**: this project can run real measurement plans — ask
  the agent for a grid scan, review it in the BLUESKY panel, and start it from
  the BLUESKY panel, all against the Virtual Accelerator.
  :doc:`../how-to/bluesky/run-first-plan` walks through it in ten minutes.
- **Channel finder in depth**: :doc:`../how-to/use-channel-finder` compares the
  graph, hierarchical, in-context, and middle-layer strategies and explains
  each one's data format.
- **Web terminal**: :doc:`../how-to/web-terminal/operate` launches the browser UI and
  its panels with ``osprey web``.
- **Requests**: :doc:`../how-to/web-terminal/requests` covers filing and
  following requests to the deployment admins.
- **Start your own deployment**: trim ``demo`` down to what your facility
  needs, or build up from ``hello-world``; :doc:`../how-to/build-profiles`
  shows how either becomes a profile you own and edit.
- **Architecture deep dive**: the :doc:`conceptual-tutorial` and the
  :doc:`Architecture <../architecture/index>` section explain the agent + MCP
  design, the connector system, and the safety mechanisms.
- **CLI reference**: see :doc:`/reference/cli` for all ``osprey`` commands.
