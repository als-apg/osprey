.. _canopy-use-screens:

Use Screens
===========

CANOPY is the **SCREENS** panel in the web terminal's sidebar. This page is
for the person in front of it: how to open and arrange screens, where their
values come from, and what happens when you press a button that writes to the
machine.

.. _canopy-work-with-screens:

Open and arrange screens
------------------------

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

.. _canopy-write-from-a-screen:

Write to the machine
--------------------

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
