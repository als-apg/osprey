.. _canopy-work-with-screens:

Work with Screens
=================

CANOPY is the **SCREENS** panel in the web terminal's sidebar. This page is
about reading the machine on it: opening and arranging screens, a channel's
menu, and where the values come from. Writing is on :doc:`write-from-a-screen`.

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
