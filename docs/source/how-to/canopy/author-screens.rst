.. _canopy-author-screens:

Author Screens
==============

A screen is a JSON file of nodes. This page lists what a screen author sets
on a node beyond its widget: the wording of the write dialog, actions that
save values or queue a plan, and how shapes take the pointer. To build a
screen with the agent, see :doc:`/how-to/apps/build-a-screen-by-chat`; what
the operator sees of a write is on :doc:`write-from-a-screen`.

.. _canopy-write-dialog-wording:

Word the write dialog
---------------------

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
--------------------------------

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

.. _canopy-queue-plan:

Queue a plan from a button
--------------------------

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
