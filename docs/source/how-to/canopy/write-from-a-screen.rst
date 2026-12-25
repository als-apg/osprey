.. _canopy-write-from-a-screen:

Write from a Screen
===================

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

Restore a saved set of values
-----------------------------

A screen can carry a **Save** and a **Restore** button for a named set of
channels, for example an insertion device's user values.

- **Save** reads the channels and writes nothing to the machine, so it works
  whatever the write switch says. A second save under the same name replaces
  the whole set.
- **Restore** always opens the dialog, which shows each channel's present
  value beside the saved one. Every one of its writes is checked like any
  write from a screen.
- A set saved while the terminal is on the simulator is not found on the live
  machine, and the other way round.

Anyone who can open the panel can save a set, and the agent of a terminal can
write the files that hold the sets as well, so read the values in the restore
dialog before you confirm it. :ref:`canopy-saved-values` shows how a screen
author adds the two buttons.

To return to the setpoints a screen had when it was logged, see
:ref:`canopy-restore-from-entry`.

.. seealso::

   :ref:`architecture-safety-chain-panel-write`
      How a click on a screen is checked on its way to the machine.

   :doc:`author-screens`
      Word the dialog of a button, and ask for it also where writes are
      allowed.
