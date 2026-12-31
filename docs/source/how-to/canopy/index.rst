.. _how-to-web-terminal-canopy:

CANOPY Screens
==============

**CANOPY** brings the control room's displays into the web terminal. A screen
shows the machine's values as they change, and its buttons, sliders and entry
fields set them, as operators know it from EDM or Phoebus. Beside the screens
it plots how a value changed over time, and one value against another.

Displays a facility already has do not need to be drawn again. Phoebus,
CS-Studio, EDM and PyDM displays are converted into CANOPY screens, and the
list of formats grows. New screens are built by asking the agent, which also
opens the screen you ask for and reads what it shows.

In an OSPREY deployment CANOPY is the **SCREENS** panel in the web terminal's
sidebar.

.. raw:: html

   <div class="osprey-demo">
     <video id="canopy-screens-demo" preload="metadata" muted loop playsinline controls
            poster="../../_static/demo/canopy-screens-light-poster.jpg"
            aria-label="Demo video of a CANOPY screen, a live waveform, an analysis of it and its logbook entry"
            aria-describedby="canopy-screens-demo-note">
       <source src="../../_static/demo/canopy-screens-light.mp4" type="video/mp4">
       <img src="../../_static/demo/canopy-screens-light-poster.jpg"
            alt="A logbook entry with the logged waveform of the injection septum without its rolling mean and its two buttons, Reopen live and Show recorded, beside the chat that asked for it.">
     </video>
     <p class="osprey-demo-note" id="canopy-screens-demo-note">
       An operator opens the injection area from the facility overview and right-clicks the
       septum current for its channel's menu. They ask the agent for the septum's live
       waveform, which it opens in CANOPY's waveform viewer below the screen. Then they ask
       for the rolling mean to be taken out, and the viewer shows what is left as each new
       pulse arrives. Last they ask for the waveform to be put in the logbook: the agent
       asks before it writes the draft, the operator allows it and submits the draft, and
       the entry keeps the view to open again, recorded or live. After Submit the logbook
       notes that the attachments stay local: the demo's facility logbook is read-only.
       This is one unedited session on the demo's simulated machine: the
       agent's working time is sped up (marked ⏩&nbsp;with the factor), and the clock in the
       corner shows the real elapsed time.
     </p>
     <div class="osprey-demo-speed" role="group" aria-label="Playback speed" hidden>
       <span>Speed</span>
       <button type="button" data-rate="1">1×</button>
       <button type="button" data-rate="1.5">1.5×</button>
       <button type="button" data-rate="2">2×</button>
       <button type="button" data-rate="3">3×</button>
     </div>
   </div>
   <script src="../../_static/js/doc-video.js"></script>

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

   .. grid-item-card:: Use screens
      :link: use-screens
      :link-type: doc
      :shadow: md

      Open and arrange screens, see where their values come from, and know
      what a click may write and what stops it.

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

   .. grid-item-card:: Bring in existing displays
      :link: existing-displays
      :link-type: doc
      :shadow: md

      Convert the Phoebus, CS-Studio, EDM and PyDM displays you already have
      into CANOPY screens.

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

   use-screens
   logbook
   agent
   existing-displays
   author-screens
   share-screens
   set-up
