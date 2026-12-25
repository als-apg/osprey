.. _how-to-web-terminal-canopy:

CANOPY Screens
==============

**CANOPY** shows the machine the way a control-room display does: screens with
live readbacks, setpoints and buttons, plus **Trace** for archived history, a
correlation plot and a waveform view. In an OSPREY deployment it is the
**SCREENS** panel in the web terminal's sidebar, and the agent works in it with you: it
opens the screen you ask for, arranges tabs, and builds new screens.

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
  nobody can change them from the panel. :doc:`share-screens` explains how a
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

In this section
---------------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Work with screens
      :link: work-with-screens
      :link-type: doc
      :shadow: md

      Open and arrange screens, read a channel's menu, and see which control
      target and which archive the values come from.

   .. grid-item-card:: Write from a screen
      :link: write-from-a-screen
      :link-type: doc
      :shadow: md

      What a click on a screen may write, what the dialog shows, and what
      stops a write.

   .. grid-item-card:: Screens in the logbook
      :link: logbook
      :link-type: doc
      :shadow: md

      Log a screen with its values, reopen it from the entry, and restore its
      recorded setpoints.

   .. grid-item-card:: The agent in the panel
      :link: agent
      :link-type: doc
      :shadow: md

      What the agent reads, arranges and builds in your CANOPY, and what it
      never does there.

   .. grid-item-card:: Author screens
      :link: author-screens
      :link-type: doc
      :shadow: md

      Word the write dialog, save and restore a set of values, queue a plan
      from a button, and make shapes clickable.

   .. grid-item-card:: Share screens
      :link: share-screens
      :link-type: doc
      :shadow: md

      Review a screen a user asks to share, and add it to the library every
      terminal ships.

   .. grid-item-card:: Set up and run
      :link: set-up
      :link-type: doc
      :shadow: md

      Turn the panel on in a deployment, build the payload, size the host and
      upgrade.

.. toctree::
   :hidden:

   work-with-screens
   write-from-a-screen
   logbook
   agent
   author-screens
   share-screens
   set-up
