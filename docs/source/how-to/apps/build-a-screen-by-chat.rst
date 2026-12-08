.. _how-to-screen-by-chat:

======================
Build a Screen by Chat
======================

You do not need to know a screen editor to get a screen of your own. Say what
you want to see, and the agent finds the channels, builds a CANOPY screen and
shows it to you in the Screens tab, reading the machine. When it is worth
keeping for everyone, ask the agent to share it: a maintainer reviews it and
adds it to the deployment's screen library.

Building works on every login that shows the Screens tab. Sharing by chat is
the bundled ``panel-builder`` app. The demo preset carries it, and it shares
once the deployment names a forge; `Set up sharing`_ says how.

.. raw:: html

   <div class="osprey-demo">
     <video id="panel-proposal-demo" preload="metadata" muted loop playsinline controls
            poster="../../_static/demo/panel-proposal-light-poster.jpg"
            aria-label="Demo video of a screen built by chat and shared for the library"
            aria-describedby="panel-proposal-demo-note">
       <source src="../../_static/demo/panel-proposal-light.mp4" type="video/mp4">
       <img src="../../_static/demo/panel-proposal-light-poster.jpg"
            alt="The Screens tab showing the built screen, its row under Drafts marked in review, beside the chat that proposed it.">
     </video>
     <p class="osprey-demo-note" id="panel-proposal-demo-note">
       The operator asks for a screen and for it to be shared with everyone. Draft edits are allowed once
       for the session, and the new draft is opened from the Drafts section of the Screens
       tab. Sharing asks again, and the draft's row then says it is in review and
       where in the library it will go. One unedited session; the agent's working time is sped up (marked
       ⏩&nbsp;with its factor), and the clock in the corner shows the real elapsed time. The
       forge in the recording is a stand-in that runs beside the recorder and speaks GitLab's
       API; the app and the agent are the shipped ones.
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

Ask for a screen
================

Describe the screen in your own words, as in the recording: *build a screen
named beam-status with two large readouts, the storage ring beam current and
the beam lifetime*. Name the things, not the channel addresses; the agent
looks those up.

The first time the agent edits your drafts it asks, and you can allow draft
edits for the rest of the chat session. The new screen then appears under
*Drafts* at the top of the Screens tab's sidebar. Open it there and watch: the
agent checks the screen, looks at it in the light and the dark theme, and
fixes what does not fit. Ask for changes the same way, in plain words.

A draft stays a draft, in the drafts of the login you built it on, until you
share it.

Share it with everyone
======================

Ask the agent to share the draft, and say where it belongs (*propose it for
the library under diagnostics*). The agent asks you before it sends anything,
on every login, and answers with the address of the review request: a merge
request on GitLab or a pull request on GitHub, in the repository that holds
the library. Nothing reaches the library until a maintainer merges it there,
and sharing writes nothing to the control system, so a read-only login may
share too.

From then on the draft's row under *Drafts* reads *In review*, with where the
screen goes in the library as the menu will show it (``Panels › diagnostics``)
and a link to the request (``!41`` on GitLab, ``#41`` on GitHub). The mark
goes when the request is merged or closed. A draft with no open request is a
plain draft; opened, it says to ask the agent to propose it, or that the forge
is not answering.

On a deployment with no forge set up, every row is a plain draft and nothing
more, and the agent answers a request to share with the variables whoever runs
the deployment has to set. Nothing is sent and the draft stays yours.

A personal login has drafts of its own and shows its own requests; a shared
login has one set of drafts, so everyone who opens it sees every request made
there. The other way to share a screen, ``request_push`` with a review on the
host, is described in :doc:`/how-to/web-terminal/canopy-library` and stays as
it is.

What a shared request holds
===========================

One request holds:

- the screen, at ``<library>/screens/<target>/<area>/<name>.screen.json``.
  ``area`` is the folder the person names (``rf``, ``vacuum-sr``); no argument
  can name another path;
- the drafts the screen embeds or opens, when they sit in the screen's own
  folder or below it, at the same places below the screen. A page and its row
  template, or an overview and its detail pages, arrive together and their
  references still hold;
- the images those screens show;
- one new entry in the library's ``navigation.json``, under a group for
  proposed screens and a subgroup for the area, so the merged screen is in the
  viewer's menu. A library without that file gets none.

Set up sharing
==============

This part is for whoever runs the deployment.

The demo preset lists the app, so ``osprey init --preset demo`` copies it into
``apps/panel-builder/`` and names it under ``apps:`` in ``profile.yml``. The
readonly, readwrite and admin tiers show it, which are the ones that show the
Screens tab; the shared logins, which state their own lists, do not. A new
deployment from another preset adds it with ``--set 'apps.panel-builder={}'``
at ``osprey init``. In a deployment you already have, run
``osprey app add panel-builder`` in the repository instead.
A login whose file under ``tiers/`` states ``lists: own`` selects the app
itself:

.. code-block:: yaml

   apps:
     panel-builder: {shown: true}

A login needs the Screens tab as well: without it there is no draft to
propose. The app brings two tools, ``propose_panel`` and ``panel_proposals``
(the open proposals, which the agent reads so that a screen already waiting is
not proposed twice), and two skills. ``canopy-panel-design`` says how a screen
is laid out, coloured and checked. ``propose-panel`` names ``propose_panel`` as
the way to the library, so a deployment that also has ``request_push`` does
not get a host-side request by mistake.

The app's container holds the forge token and opens the requests. The token
never reaches a terminal, and no login's draft store is mounted into the
container: the tool reads the draft where the person is signed in and hands it
over.

Sharing needs a forge. Put its values in the deployment's ``.env`` (the token
is a secret and belongs in no committed file), and name the variables you set
under the app's entry in ``profile.yml``, which is what hands them to the
container:

.. code-block:: yaml

   # profile.yml
   apps:
     panel-builder:
       services:
         panel-builder:
           env: [PANEL_BUILDER_FORGE, PANEL_BUILDER_FORGE_URL,
                 PANEL_BUILDER_PROJECT, PANEL_BUILDER_TOKEN]

Then run ``osprey build`` and ``osprey up`` again. A name listed there and set
nowhere is reported when the deployment starts.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Value
   * - ``PANEL_BUILDER_FORGE``
     - ``gitlab`` or ``github``.
   * - ``PANEL_BUILDER_FORGE_URL``
     - The forge's address. Required for GitLab (``https://gitlab.com`` or your
       own server). For GitHub it defaults to ``https://api.github.com``; set
       it to the API address of a GitHub Enterprise server.
   * - ``PANEL_BUILDER_PROJECT``
     - The repository that holds the library: ``group/project`` on GitLab,
       ``owner/name`` on GitHub.
   * - ``PANEL_BUILDER_TOKEN``
     - A token that may push a new branch and open a request, and nothing
       more: on GitLab a project access token with the ``api`` scope and the
       Developer role, on GitHub a fine-grained token with read and write
       access to the repository's contents and pull requests. Protect the base
       branch on the forge, so the token cannot write to it.
   * - ``PANEL_BUILDER_LIBRARY_PATH``
     - The library's folder in the repository. Default ``web/canopy/library``.
   * - ``PANEL_BUILDER_TARGET_DIR``
     - The folder under the library's ``screens/`` that proposals go to.
       Default ``panels``.
   * - ``PANEL_BUILDER_BRANCH_PREFIX``
     - The first part of a proposal's branch,
       ``<prefix>/<login>/<screen>``. Default ``panels``.
   * - ``PANEL_BUILDER_BASE_BRANCH``
     - The branch a proposal asks to be merged into. Default ``main``.
   * - ``PANEL_BUILDER_MENU_GROUP``
     - The label of the menu group proposed screens are added under. Default
       ``Panels``. ``none`` leaves ``navigation.json`` alone.

A deployment that reaches the forge through a proxy names its proxy variables
(``HTTPS_PROXY``, ``NO_PROXY`` and the like) in the same ``env:`` list.

Until a forge is named the deployment builds and starts as any other, with
nothing to set and nothing reported: the app's container runs, screens are
built, and every draft's row in the Screens tab is a plain draft.
``propose_panel`` and ``panel_proposals`` are refused with a message that
names the variables to set (``PANEL_BUILDER_FORGE``,
``PANEL_BUILDER_PROJECT``, ``PANEL_BUILDER_TOKEN``, and
``PANEL_BUILDER_FORGE_URL`` for a GitLab) and where they are named, and the
agent passes it on.

A login for building screens
============================

Every login that shows the Screens tab can build a screen and, with this app
selected, share it. A deployment that wants one place for the job adds a
shared login for it: a chat beside the Screens tab with the CANOPY skills and
nothing that moves the machine. Save this as ``tiers/panels.yml``:

.. code-block:: yaml

   name: Panel Builder
   lists: own                    # the lists below are the whole selection
   claude_md_template: CLAUDE.md.j2
   default_panel: canopy         # the chat builds, the tab shows
   channel_finder_mode: graph

   hooks: [approval, error-guidance, memory-guard, notebook-update,
           cf-feedback-capture, config-drift, focus-validate, panels-context,
           workspace-delta, control-context, turn-state]
   rules: [safety, error-handling, artifacts, facility, timezone]
   skills: [canopy-panel-builder, canopy-operator, canopy-screens]
   agents: [channel-finder, facility-knowledge-graph]
   output_styles: [control-operator]
   web_panels: [canopy, channel-finder]
   mcp_servers: {}

   apps:
     panel-builder: {shown: true}

   config:
     control_system.writes: never
     claude_code.servers.python.enabled: false
     claude_code.servers.bluesky.enabled: false
     claude_code.servers.ariel.enabled: false
     # One draft store for everyone who opens the card: every edit asks.
     approval.tools.new_screen: always
     approval.tools.add_node: always
     approval.tools.patch_node: always
     approval.tools.remove_node: always
     approval.tools.convert_legacy: always

and name it under ``modules.web_terminals.shared`` in ``profile.yml`` to put
its card on the landing page. A shared login has one draft store for everyone
who opens it, which is why each tool that edits a draft is set to ask on every
call there; on a personal login the person can allow them once for the chat
session. A button or slider on a screen built on this login is refused like
every write on it. Try a screen that writes on a login whose tier may.

Review a shared screen
======================

The request is the review. Its description is written for the reviewer; text
that comes from the draft or the chat stands in code spans and fenced blocks
only. Read it, then the files:

- the channels the screens can write, and whether any rule can retarget a
  write at run time;
- the references that were not followed (a screen outside the proposed
  screen's folder) and the ones that lead nowhere (a screen that is neither
  among the drafts nor in the library): the screen shows nothing in place of
  the latter;
- the menu entry, if you want the screen somewhere else in the menu;
- the library's report. ``LIBRARY-REPORT.md`` and ``.json`` are not part of
  the change. Regenerate them on the branch
  (:ref:`canopy-library-report`), read the diff and commit it: it is the full
  list of what the library can write, run and open with the new screen in it,
  and ``osprey build`` refuses a library whose report does not match its
  screens.

Leave the first line of the description as it is. It is a comment the forge
does not draw (``<!-- panel-builder: …``), and it is how the app knows which
draft the request came from. Only a request the app itself opened marks a
draft: one opened by hand or from a fork, or one whose first line was edited
away, marks none.

A merged proposal is in the library once the deployment's checkout has it:
pull, then build as you do for any change to the library.
