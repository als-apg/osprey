.. _how-to-web-terminal-canopy:

CANOPY
======

**CANOPY** shows the machine the way a control-room display does: screens with
live readbacks, setpoints and buttons, plus **Trace** for archived history, a
correlation plot and a waveform view. In an OSPREY deployment it is the
**SCREENS** panel in the web terminal's sidebar, and the agent works in it with you: it
opens the screen you ask for, arranges tabs, and builds new screens.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - How CANOPY fits into the web terminal, and where its screens come from
   - How to turn it on in a deployment
   - What a click on a screen may write, and what stops it
   - What the agent can and cannot do in the panel
   - How to upgrade CANOPY

   **Prerequisites:** a deployment built with ``osprey build`` (see
   :doc:`../deploy-a-facility`). Sharing screens with everyone has its own
   page, :doc:`canopy-library`.

How it fits together
--------------------

.. raw:: html
   :file: ../../_diagrams/canopy-panel.html

Every user's web terminal runs its **own** CANOPY. It reads and writes the
machine through the terminal's control session, the same one the agent and the
notebooks use. So a screen shows the machine the control-target chip names, and
a click on it is judged like any other write from that login: same tier, same
write switch, same limits, same audit trail. CANOPY has no permissions of its
own.

A screen comes from one of two places:

- **The library** holds the deployment's shared screens, in
  ``web/canopy/library`` of the deployment repository. Everyone sees them, and
  nobody can change them from the panel. :doc:`canopy-library` explains how a
  screen gets in.
- **Your personal store** holds the screens you or the agent built. It lives in
  your own agent data, survives rebuilds, and only you see it. CANOPY keeps
  its listing of both stores' screens in a ``.cache`` directory there, so a
  restart does not read every screen again; nothing is written into the
  library, and the directory can be deleted at any time.

In a multi-user deployment, every login card has its own CANOPY. A
:ref:`shared card <multi-user-shared-card>` is one CANOPY for everyone who
opens it: they share its screens and saved views, and its writes are audited
under the card's name.

Turn it on
----------

OSPREY does not build CANOPY. It takes a ready-made **payload**: a directory
with CANOPY's Python packages and web pages, built from the canopy repository.

1. **Build the payload** with the canopy repository's
   ``scripts/build-payload.sh`` (its ``--help`` lists the inputs). Build it at
   the commits this OSPREY release was tested against, which this command
   prints with everything else the build needs:

   .. code-block:: bash

      python -m osprey.integrations.canopy --pins

   A payload built at any other canopy or PyDMConverter commit stops the
   build. :ref:`canopy-build-payload` walks through it from the public
   repositories.

2. **Name the payload** in the deployment's ``.env``:

   .. code-block:: text

      OSPREY_CANOPY_PAYLOAD=/srv/canopy/payload

3. **Add the panel to** ``profile.yml``. A deployment made from the
   ``demo`` preset already has it, and the web terminal opens on
   it at the example facility's ``facility/overview``: skip this step. For any
   other profile, add ``canopy`` to ``web_panels``, its three skills to
   ``skills``, and the build step that copies the payload into the deployment:

   .. code-block:: yaml

      web_panels:
        - canopy
      skills:
        - canopy-panel-builder   # build and check screens
        - canopy-operator        # open and arrange what the panel shows
        - canopy-screens         # which screen shows which device
      lifecycle:
        pre_build:
          - name: canopy-payload
            timeout: 30
            run: '"{python}" -m osprey.integrations.canopy.stage'

4. Run ``osprey build`` and ``osprey up``. The **SCREENS** panel is in the
   sidebar.

If ``OSPREY_CANOPY_PAYLOAD`` is unset, the build leaves the panel and its
skills out and says so in one line. To leave the panel out of one tier, list
``canopy`` under ``exclude.web_panels`` and the three skills under
``exclude.skills`` (see :doc:`../build-profiles`).

.. _canopy-build-payload:

Build the payload from public sources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every input is public on GitHub, in the ``als-apg/canopy-osprey-mirror-*``
repositories:

- ``canopy-osprey-mirror-canopy``: CANOPY, and the builder,
  ``scripts/build-payload.sh``.
- ``canopy-osprey-mirror-pydm-converter-tool``: PyDMConverter.
- ``canopy-osprey-mirror-screen-runtime``: the screen viewer.
- ``canopy-osprey-mirror-react-trace``: Trace.
- ``canopy-osprey-mirror-sdk-js``: the JavaScript SDK. Its release carries
  the packs the build installs.

A mirror's default branch is not the pin. Build each repository at the
commit ``--pins`` names, never a branch head.

The build needs git, Node.js, pnpm **11.1.1** exactly (the version the
commits' ``packageManager`` names; the builder refuses any other pnpm on
``PATH``), uv, python3 and curl.

1. Print the pins from an OSPREY clone. This runs with a bare ``python3``,
   before anything is installed:

   .. code-block:: bash

      python3 src/osprey/integrations/canopy/proven.py --pins > pins
      pin() { sed -n "s/^$1=//p" pins; }

   Each repository has a ``<name>=<commit>`` and a ``<name>.mirror=<url>``
   line. ``builder`` is the canopy commit whose ``build-payload.sh`` runs
   (on branch ``builder.branch``). ``SDK_PACKS`` and ``pnpm`` are the
   build's settings. ``canopy.version`` and ``PyDMConverter.version`` are the
   versions the build is expected to give the two wheels.

2. Clone the mirrors in full, with their tags: the builder refuses a shallow
   clone, and derives each wheel's version from the tag reachable from its
   pin. The canopy clone is the builder: check out ``builder`` there, and the
   build takes the canopy pin from the same clone by ``CANOPY_SHA``:

   .. code-block:: bash

      for name in PyDMConverter canopy-screen-runtime react-trace canopy-sdk-js; do
        git clone "$(pin "$name.mirror")" "$name"
      done
      git clone "$(pin builder.mirror)" canopy
      git -C canopy checkout --detach "$(pin builder)"

3. Build. Every repository is built at the commit named here, whatever is
   checked out:

   .. code-block:: bash

      PYDM="$PWD/PyDMConverter" PYDM_SHA="$(pin PyDMConverter)" \
      RT="$PWD/canopy-screen-runtime" RT_SHA="$(pin canopy-screen-runtime)" \
      SDK="$PWD/canopy-sdk-js" SDK_SHA="$(pin canopy-sdk-js)" \
      SDK_PACKS="$(pin SDK_PACKS)" \
      TRACE="$PWD/react-trace" TRACE_REF="$(pin react-trace)" \
      CANOPY_SHA="$(pin canopy)" \
        bash canopy/scripts/build-payload.sh /srv/canopy/payload

   ``SDK_PACKS`` is the SDK release URL; the builder fetches its packs and
   checks them against the release's ``SHA512SUMS``. Check the result:
   ``canopy_version`` and ``pydm_version`` in the payload's ``STAGED.json``
   equal ``canopy.version`` and ``PyDMConverter.version``. If the build
   reports that no tag is reachable from a pin, fetch the tags from that
   repository's mirror (``git -C <clone> fetch --tags``) and build again.

4. Set ``OSPREY_CANOPY_PAYLOAD=/srv/canopy/payload`` in the deployment's
   ``.env``. ``osprey build`` refuses a payload whose Trace would send its
   requests to the site root instead of to CANOPY, as one from a builder
   older than ``builder`` does: rebuild it with the pinned builder.

5. Install OSPREY from its clone **editable**, and build and start with
   ``--dev``, so the images carry that checkout rather than a PyPI release:

   .. code-block:: bash

      pip install -e <osprey-clone>
      osprey build --dev
      osprey up --dev

   A non-editable install of an unreleased checkout cannot be pinned, and
   ``osprey build`` stops with *Cannot pin osprey-framework*.

The ``demo`` preset seeds an archive on the first ``osprey up``; size the
host for it (:ref:`archive size <demo-archive-size>`).

The panel's optional settings are flat keys under ``config:``, for example the
screen CANOPY opens first and the channel Trace starts with:

.. code-block:: yaml

   config:
     web.panels.canopy.home_screen: facility/overview
     web.panels.canopy.trace_default_query: pv=SR:DIAG:BPM:03:POSITION:X&range=-1h

``osprey build`` refuses a ``home_screen`` the library does not hold. Screens
that a tool on the host generates, and that are too many or change too often
to commit, are served beside the library as a
:ref:`screen set <canopy-library-screen-sets>`. Every key
is in :ref:`the configuration reference <config-web-panels-canopy>`.

Use the panel
-------------

Open a screen from the panel's sidebar or the command palette, or ask the
agent ("open the RF overview"). Screens and tools open as tabs in CANOPY's own
tiles, which you drag and split much as you do the terminal's
(:ref:`web-terminal-tiles`). The
**☰** menu at the right end of the top-right tile's bar resets the layout,
saves the open tabs as a collection and reopens recently closed tabs.

A screen opens at **fit width**: as wide as its tile, with the rest reached by
scrolling down. The switch at the end of the screen header's zoom group
changes that to **Fit page** (the whole screen in view) or **100%**, and the
choice holds for every screen and every later visit. A zoom stepped to with
**-** and **+** stays with its screen.

The sidebar lists the library's screens by folder. A library that ships a
``navigation.json`` is listed in the order and under the names that file
gives, followed by one collapsed group, **All screens**, with the folder tree
(:ref:`canopy-library-navigation`). The list follows the stores without a
reload: a screen you or the agent saves shows at once, and one that another
process changes on disk shows within about two seconds.

**A channel's menu.** Right-click any widget that shows a channel for a menu
about that channel: its name (click to copy), description, value, time, alarm
severity and limits, and entries to copy the name or the value, plot its
history in the data browser, add it to that plot, and plot it against another
channel (pick the X on one channel, then the Y on another). A widget with
several channels has one menu; the chips above the entries pick the channel.
Hold **Shift** for the browser's own menu. **PV details…** opens the page
``web.panels.canopy.pv_details_url`` names, with the channel's name in place
of ``{pv}``; without that key the menu has no such entry.

A widget that shows a number the screen computes from several channels (a
``formula://`` binding) has a menu of its own. It names the number (the
widget's ``menuTitle``), its value, how many channels feed it and the pattern
of their names, and never lists them: **Inputs (N)…** opens a window with one
row per channel, a filter by name and a largest-first order, and a right-click
on a row is that channel's menu. Up to 12 inputs, **Plot history** plots the
inputs; above that the entry is disabled. A number computed from one channel
opens that channel's menu.

**Hover details (experimental).** A screen can show a label while the pointer
is on one of its parts: what a click opens, a name cut short, a live value.
The feature is experimental and off by default. To try it, right-click
anywhere on a screen and pick **Show hover details**; the same entry is in
the panel's **⋯** menu while a screen tab is in front. The choice holds for
every screen and every later visit; in the demo, try it on a storage-ring
sector screen, on the name of an insertion device or the symbol of a bend
magnet.

**Which target.** A badge names the control target the values come from.
Switch the control target on the chip and CANOPY follows: the screens go blank
for a moment and return with the new target's values. A click made on a screen
that still showed the old target is refused, never sent to the new one. If
the terminal has no control target on record, CANOPY shows the deployment's
default target, read-only. If it cannot reach the chosen target, every
channel shows disconnected and every write is refused.

**History.** Trace and the correlation plot read the archive of the target
you are on. If the deployment archives another target, or none, they say
*No archiver*. Live values and history never come from two different targets.

**Saved views** in Trace and the correlation plot are yours: they are kept in
your agent data.

Write to the machine from a screen
----------------------------------

A button, slider or entry field on a screen writes as you. The chip's write
switch for the machine decides how:

- **off** --- the write is refused.
- **asked** --- a dialog asks you to confirm each write. A slider asks once,
  when you let go. Declining sends nothing.
- **allowed** --- the write is sent at once, without a dialog, unless the
  screen asks for one on that widget
  (:ref:`canopy-write-dialog-wording`).

The dialog reads from top to bottom: the control target the write goes to,
a question that says what happens, and every channel of the click with the
value it holds now and the value about to be written. *Now* is read live
while the dialog is open. Focus starts on **Cancel**, the Enter that opened
the dialog does not answer it, and **Escape** cancels.

Your tier, the channel limits and the safety watchdogs apply as well. While a
watchdog has flagged one of the terminal's agent sessions, the panel says
*writes held* with the reason and refuses every click, because the agent
arranges this panel and could have set up the click. When a write ends, a
short notice says whether the machine read back the value you sent, or why the
write was refused. Every write and every refusal is in the audit trail under
your name, with the surface ``canopy``. :ref:`A panel write
<architecture-safety-chain-panel-write>` on the safety chain page follows the
path step by step.

.. warning::

   At *allowed*, take care with a screen **the agent opened**. The agent chose
   the screen and its settings, so its write buttons address what the agent
   chose, and they write without a dialog. Read what a button addresses before
   you press it. The ``canopy-operator`` skill has the agent say which screen
   it opened and how.

After the agent changes the panel, the write buttons in that window pause for
750 ms with a visible notice, so a tab that moves under your pointer cannot
catch a click meant for something else.

.. _canopy-write-dialog-wording:

Word the dialog from a screen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Without help from the screen, the dialog builds its question and its button
word from the widget's label and the write (*Set <label> to <value>?*,
**Set**). A screen author can word it instead, with optional props on the
node that writes: a button, entry field, slider, toggle, dropdown, checkbox
or radio group, or a node whose click carries the write actions.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Prop
     - What it sets
   * - ``confirmWrites``
     - ``true`` asks for the dialog on this node also where the switch is
       *allowed*. A screen cannot turn the dialog off.
   * - ``confirmTitle``
     - The title, a question: *Reboot the controller?*
   * - ``confirmText``
     - One sentence under the title: what happens, or what is not known.
   * - ``confirmVerb``
     - The word on the confirm button: *Reboot*.
   * - ``confirmKind``
     - ``"consequence"`` draws the sentence as a warning and the confirm
       button in the danger style.

.. code-block:: json

   {
     "id": "reboot",
     "type": "pv-button",
     "geometry": { "x": 20, "y": 20, "width": 120, "height": 32 },
     "props": {
       "pv": "DEMO:CTRL1:Reboot",
       "label": "Reboot",
       "pressValue": 0,
       "confirmWrites": true,
       "confirmTitle": "Reboot controller DEMO:CTRL1?",
       "confirmText": "Its outputs are off until it is back.",
       "confirmVerb": "Reboot",
       "confirmKind": "consequence"
     }
   }

The four wording props only word a dialog that opens; none of them opens
one. Macros are substituted in them. ``confirmMessage``, an older prop of the
entry field, is read as ``confirmText`` where ``confirmText`` is not set.
Give a ``confirmTitle`` and a ``confirmVerb`` to a button whose label is not
an action, such as one that carries a device name. The screen viewer's
repository documents the dialog in full, in
``docs/confirmed-and-staged-writes.md`` at the commit ``--pins`` names for
``canopy-screen-runtime``.

.. _canopy-saved-values:

Save and restore a set of values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A screen can keep the present values of a list of channels under a name and
write them back later, with the actions ``save_values`` and
``restore_values`` on two buttons. The saved set lives with the deployment,
not in the browser: it is still there after the screen is closed, and a set
saved on one console is the set a restore on another console writes.

.. code-block:: json

   {
     "id": "save-user",
     "type": "regular-button",
     "geometry": { "x": 20, "y": 20, "width": 120, "height": 32 },
     "props": {
       "label": "Save",
       "actions": [
         {
           "type": "save_values",
           "set": "${DEV}-user",
           "pvs": ["${DEV}:Gap:Setpoint", "${DEV}:Mode:Setpoint"]
         }
       ]
     }
   }

- **Save** reads the channels and writes nothing to the machine, so it works
  whatever the write switch says. A second save under the same name replaces
  the whole set.
- **Restore** writes the saved values to the channels its own ``pvs`` list
  names, and to no other. It always opens the dialog, which shows each
  channel's present value beside the saved one, and every one of its writes
  is checked like any write from a screen.
- **One store per control target.** A set saved while the terminal is on the
  simulator is not found on the live machine, and the other way round.

The sets are files under ``var/canopy_value_sets/<target>/`` in the
deployment repository, one per set; ``osprey build`` creates the directory
and every web terminal mounts it. Anyone who can open the panel can save a
set, and the agent of a terminal can write these files as well, so read the
values in the restore dialog before you confirm it.

.. _canopy-log-screen:

Log a screen
~~~~~~~~~~~~

To put a screen into the logbook, open the **More** menu (**⋯**) in the
screen's header and choose **Log this screen**. The Logbook panel opens with a
new draft: the subject is the screen's title, the text names the control
target and the capture time, and a picture of the screen and its data are
attached. Complete the draft and press **Submit**. Nothing is in the logbook
before that. If your terminal has no Logbook panel, the menu does not offer
the action.

To add a further screen to the same entry, leave the draft unsent, go to that
screen and choose **Add to open draft** in its **More** menu. The text you
typed stays, but files you attached by hand are dropped, so attach those last.
An entry holds up to eight screens. The draft expires an hour after the last
screen was added.

For each screen the entry holds:

- the picture;
- the data: the value (for a waveform or an image, only its size), units, alarm
  severity and limits of every channel shown, not of those on hidden tab pages;
- the writes sent from the screen since it was opened, each with its outcome. A
  write you declined, or one refused before it was sent, is not listed.

Data larger than 1 MiB is cut to that size. What an operator can set on the
screen is dropped last, and the entry says that the record was cut.

The entry lists the control target, the capture time and the writes under its
text. A logbook search for a channel's full name also finds the entries whose
logged screens show that channel.

A facility logbook that takes only text receives only the text. The Logbook
panel keeps the picture and the data.

Restore setpoints from an entry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A logged screen keeps its setpoints as they were, so you can return to them
without typing each value. Open the entry in the Logbook panel. Each logged
screen in it has two buttons:

- **Reopen screen** opens the screen in the **SCREENS** panel with its recorded
  macros and tab pages. It shows the present values, not the recorded ones.
- **Restore setpoints** opens it the same way, with a bar above the screen.
  Press **Restore setpoints** in that bar to open the write dialog. Nothing is
  written before you confirm it.

The dialog lists each channel's present value beside the recorded one. For a
control that sets one bit, it shows the bit and the whole number that would be
sent now, not the recorded number. Clear the checkbox of every channel you do
not want to write. Only controls that set a value are offered, such as entry
fields and sliders, and only those on the screen as it is now. Push buttons are
left out. A recorded value that the screen cannot write now is listed as *not
restorable* with the reason, for example a value outside the control's range. A
setpoint without one usable recorded value, such as a channel that was
disconnected when the screen was logged, is not listed. If the record was cut,
the dialog says that setpoints may be missing.

A control with a write password asks for it before the dialog opens. Without
the password it is listed as *not restorable*.

Every write is checked like any write from a screen. The writes are sent one
after another and stop at the first one that is refused or that the machine does
not read back as sent. They also stop when the control target changes, or when a
control would now send something else than the dialog showed. Those already sent
are not undone.

If the screen was recorded on another control target, or its values were not
live, the entry says so and offers only **Reopen screen**. A screen from a
personal store, or one that is no longer in the library, has neither button. A
user without the CANOPY panel sees neither button on any entry.

.. _canopy-queue-plan:

Queue a plan from a button
~~~~~~~~~~~~~~~~~~~~~~~~~~

Some operations are too long for a list of writes on a button: many ordered
writes, waits, readings that decide the next write. Those are written as a
plan (:doc:`../bluesky/write-plans`), and a button can put that plan into the
plan queue with the action ``queue_plan``, so nobody has to open the plan
panel and fill in the arguments by hand.

.. code-block:: json

   {
     "id": "user-mode",
     "type": "regular-button",
     "geometry": { "x": 20, "y": 70, "width": 160, "height": 32 },
     "props": {
       "label": "Load user mode",
       "confirmText": "The plan sets every supply of ${DEV} to its user value.",
       "actions": [
         {
           "type": "queue_plan",
           "plan": "load_mode",
           "args": { "device": "${DEV}", "mode": "user", "steps": 12 }
         }
       ]
     }
   }

- **The press only queues.** It puts one item into the queue and starts
  nothing. The plan runs when the queue is started, as a plan added from the
  plan panel does (:doc:`../bluesky/queue`). The press does not touch the
  draft that the plan panels share.
- **It is checked like a write from the same screen.** The button is disabled
  while the write switch stands at *off*. Where the switch asks before every
  write, the press opens the dialog, and a press nobody confirmed is refused.
  So is a press from a screen opened before the control target changed.
- **A queue that is already running needs a confirmation.** If the queue is
  running, starting, or set to start by itself, the plan would run straight
  away. Such a press is accepted only after the dialog was confirmed, whatever
  the write switch says. Give the button ``"confirmWrites": true`` if it is
  meant to be used while the queue runs; without it the press is refused with
  a sentence that says so.
- **The plan and its arguments are checked by the queue.** An unknown plan
  name or an argument the plan does not accept is refused with the queue's
  own sentence, and nothing is queued.
- **The plan goes to the queue of the control target the terminal is on.** A
  deployment with one queue for the simulator and one for the live machine
  queues on the one that matches. Where no queue serves the target, or more
  than one does, nothing is queued.

Each write the plan makes later is checked when the plan makes it, for the
person who pressed, like any write of a queued plan. Every press is in the
audit trail with the surface ``canopy``, whether it was queued or refused.

Make a drawn shape clickable
----------------------------

A node with actions takes the pointer on its box. A polygon can take it on the
shape it draws instead, so one node covers a band along an arc or a bent line
and what lies under the corners of its box stays reachable. Set these on the
polygon's ``props``:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Prop
     - What it does
   * - ``hitArea``
     - ``"shape"`` makes the drawn shape the pointer target: a closed polygon
       over its inside and its outline, an open one along its path. Of two
       shapes that overlap, the later node is met.
   * - ``hitWidth``
     - The width, in the screen's pixels, of the path an open polygon is met
       on. Without it: the line width, and at least 12.
   * - ``hoverLabelAt``
     - ``[x, y]`` in the node's coordinates, where the hover label is centred.
       Without it the viewer picks a point on the path or well inside the
       shape.

Hovering such a polygon tints and outlines the shape and, with hover details
on, shows one label. A click runs the node's actions as a click on a box does,
with the same write dialog. A polygon without ``hitArea`` behaves as before,
and no other node type reads the prop.

Make several nodes hover as one
-------------------------------

One thing is often drawn as several nodes: two polygons, an ellipse and a row
in a list. Give them a group name and they hover together. Set these on the
``props`` of any node type:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Prop
     - What it does
   * - ``hoverGroups``
     - A list of group names, from narrow to wide. While the pointer is on
       the node, every node whose list holds its first name is highlighted,
       and every other node that holds one of its further names is
       highlighted at lower strength.
   * - ``hoverDimGroup``
     - The name of the drawing the node is a part of. While a node with
       ``hoverGroups`` and the same ``hoverDimGroup`` is hovered, the nodes
       of that drawing with neither highlight are drawn at reduced opacity.
       Without it nothing is dimmed.
   * - ``hoverLabelLines``
     - Lines for the hover label, under the ``hoverLabel`` if there is one.
       A line is ``{"text": "..."}``, or ``{"label": ..., "pv": ...,
       "precision": ...}`` for a channel's live value, shown as
       ``label: value``. ``label``, ``precision`` and ``showUnits`` are
       optional.
   * - ``hoverLabelAlways``
     - ``true`` shows the node's hover label whatever the user's **Show
       hover details** setting says. For a label that is the only place its
       text or value appears. Without it the label shows only while the
       user has hover details on.

A node with ``hoverGroups`` takes the pointer whether it has actions or not:
on its box, or on its shape when it is a polygon with ``hitArea: "shape"``.
A click runs the actions of the node it lands on, as before. One label
shows, that of the node the pointer is on, when hover details are on or the
node carries ``hoverLabelAlways``. Names are matched over the whole
screen, embedded screens included, after macro substitution, so a macro in a
name keeps the instances of an embedded screen apart. Put ``hoverDimGroup``
on the parts and not on a container around them: a dimmed container dims
everything in it.

A value line is formatted as a text readout formats it, and a channel that is
not connected shows ``---``. The channels of a label are subscribed only
while the label shows. The lines show on a node that hovers: one with actions
or with ``hoverGroups``. ``hoverLabelAlways`` changes the label alone: the
highlight and the dimming are the same with and without it. A node with none
of these props behaves as before.

What the agent can do in the panel
----------------------------------

The agent reaches your CANOPY and nobody else's. Its CANOPY tools fall into
three groups:

- **Look** --- read a screen, including the one you have open, take a
  screenshot, read a channel, search channel names, check a screen for errors.
  No prompt.
- **Arrange** --- open, close, split and zoom tabs, open a collection, set
  Trace's channels (``get_workspace``, ``set_workspace``). No prompt, because
  none of it touches the machine. What changed is highlighted, each batch is a
  row in the terminal's activity log (**⋯ More**), and anything the agent
  closes comes back with the closed-tabs toast's **Undo** or **☰ → Recently
  closed**.
- **Author** --- create, edit or delete a screen in your personal store,
  convert a legacy panel (``.bob``, ``.opi``, ``.edl``, ``.ui``), or ask for a
  screen to join the library (``request_push``). The first edit to your
  drafts asks you, and the card offers **Allow draft edits for this session**:
  one answer for the creating, editing and converting that building a screen
  takes, until the chat session ends. Deleting a draft and asking for a
  library review ask on every call. A deployment sets
  ``approval.tools.<tool>: always`` to have a draft tool ask every time, or
  ``skip`` to have it never ask.

Ask about the screen in front of you ("what is off on this screen?") and the
agent reads the screen on view in your active CANOPY window, without asking
you first. It gets what the screen shows as data, not only as a picture: the
widgets, each channel with its value (for a waveform or an image, only its
size), units, alarm severity and limits, the open tab pages, and the writes
sent from the screen since it was opened. Each such read is a row in the
activity log, naming the screen, or saying why there was none to read, such
as no CANOPY window open. Look there to see which screen the agent read and
when.

A screenshot carries this data beside the image, but not your writes: like a
read of a screen by name, it renders the screen afresh, away from your
window. Neither adds a row.

The agent never writes a channel through CANOPY: its writes stay on OSPREY's
own write tools and their approval. Your own actions win: if you change the
panel while an agent command is on its way, the command fails and the agent
looks again. While a write dialog is open, the agent's arranging waits for it
to close.

.. note::

   In this release the CANOPY payload carries no screen-format specification.
   When the agent checks a screen, the result carries one warning,
   ``spec_unavailable``: the schema checks did not run, everything else did.
   Read such a check as incomplete, not as a pass.

Size the host
-------------

Each CANOPY takes about 270 MiB, and one runs for every login whose tier shows
the panel, whether or not the tab is open. The agent's screenshot tool starts
a headless browser that adds up to 450 MiB while it is in use.
``web.panels.canopy.vole_bytes_max`` caps the live-value buffers of one
CANOPY, and ``web.panels.canopy.max_array_elements`` the longest waveform it
passes on to a screen: 100,000 elements unless set, and a longer waveform is
shown cut to that length. For a wall display that many people watch, use one
shared card: ten users on one screen are ten sets of subscriptions on the
control system.

.. _canopy-upgrading:

Upgrade CANOPY
--------------

A CANOPY upgrade is an OSPREY upgrade plus a new payload:

1. Upgrade OSPREY to a release tested against the new CANOPY, and read its
   pins with ``python -m osprey.integrations.canopy --pins``.
2. Build a new payload at those commits and point ``OSPREY_CANOPY_PAYLOAD`` at
   it.
3. Regenerate the library's report with the new CANOPY and commit it, even if
   no screen changed (:ref:`canopy-library-report`).
4. Run ``osprey build`` and ``osprey up``.

The rebuild restarts every terminal and ends open agent sessions, so announce
it. Personal stores, saved views and pending push requests live in the users'
agent data and are kept.

To go back, keep the old payload directory: install the OSPREY release it was
built for, point ``OSPREY_CANOPY_PAYLOAD`` at it again, revert the report
commit of step 3, and rebuild.

.. seealso::

   :doc:`canopy-library`
      Add, review, remove and roll back shared screens.

   :ref:`architecture-safety-chain-panel-write`
      How a click on a screen is checked on its way to the machine.

   :ref:`The configuration reference <config-web-panels-canopy>`
      Every ``web.panels.canopy`` key.
