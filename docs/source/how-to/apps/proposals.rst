.. _how-to-proposals:

=========
Proposals
=========

The proposals app takes a CANOPY screen a person built by chatting and proposes
it for the deployment's shared screen library, as a request on the forge that
holds the deployment's repository: a merge request on GitLab, a pull request on
GitHub. A maintainer reviews and merges it there. Nothing reaches the library
without that review, and the app writes nothing to the control system, so every
login may propose, the read-only ones included.

It ships with OSPREY and is off by default. It is the second way a screen
reaches the library; the first, ``request_push`` with a review on the host, is
described in :doc:`/how-to/web-terminal/canopy-library` and stays as it is. Use
this app where the library lives in a repository and changes to it are reviewed
there.

.. raw:: html

   <div class="osprey-demo">
     <video id="panel-proposal-demo" preload="metadata" muted loop playsinline controls
            poster="../../_static/demo/panel-proposal-light-poster.jpg"
            aria-label="Demo video of a screen built by chat and proposed for the library"
            aria-describedby="panel-proposal-demo-note">
       <source src="../../_static/demo/panel-proposal-light.mp4" type="video/mp4">
       <img src="../../_static/demo/panel-proposal-light-poster.jpg"
            alt="The Screens tab showing the built screen, its row under Drafts marked in review, beside the chat that proposed it.">
     </video>
     <p class="osprey-demo-note" id="panel-proposal-demo-note">
       The operator asks for a screen and for it to be proposed. Draft edits are allowed once
       for the session, and the new draft is opened from the Drafts section of the Screens
       tab. The proposal itself asks again, and the draft's row then says it is in review and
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

What a proposal is
==================

The agent's ``propose_panel`` tool reads one draft of the login it runs in and
hands it to the app's container, which holds the forge token. The person at
the terminal is asked before every call, on every login. The container opens
one request that holds:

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

The description is written for the reviewer. It lists every channel the
committed screens can write, names the references that were not followed
(a screen outside the proposed screen's folder) and the ones that lead nowhere
(a screen that is neither among the drafts nor in the library), and says what
was done about the menu. Text that comes from the draft or the chat stands in
code spans and fenced blocks only.

The token never reaches a terminal, and no login's draft store is mounted into
the container: the tool server reads the draft where the person is signed in.

Turn it on
==========

.. code-block:: bash

   osprey init --preset demo --set 'apps.proposals={}'

Init copies the app into ``apps/proposals/`` and lists it under ``apps:`` in
``profile.yml``. Select it on each login that should carry it, in that login's
file under ``tiers/``:

.. code-block:: yaml

   apps:
     proposals: {shown: true}

The container reads its forge from the deployment's environment. Put the
values in the deployment's ``.env``; the token is a secret and belongs in no
committed file.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Value
   * - ``PROPOSALS_FORGE``
     - ``gitlab`` or ``github``.
   * - ``PROPOSALS_FORGE_URL``
     - The forge's address. Required for GitLab (``https://gitlab.com`` or your
       own server). For GitHub it defaults to ``https://api.github.com``; set
       it to the API address of a GitHub Enterprise server.
   * - ``PROPOSALS_PROJECT``
     - The repository that holds the library: ``group/project`` on GitLab,
       ``owner/name`` on GitHub.
   * - ``PROPOSALS_TOKEN``
     - A token that may push a new branch and open a request, and nothing
       more: on GitLab a project access token with the ``api`` scope and the
       Developer role, on GitHub a fine-grained token with read and write
       access to the repository's contents and pull requests. Protect the base
       branch on the forge, so the token cannot write to it.
   * - ``PROPOSALS_LIBRARY_PATH``
     - The library's folder in the repository. Default ``web/canopy/library``.
   * - ``PROPOSALS_TARGET_DIR``
     - The folder under the library's ``screens/`` that proposals go to.
       Default ``panels``.
   * - ``PROPOSALS_BRANCH_PREFIX``
     - The first part of a proposal's branch,
       ``<prefix>/<login>/<screen>``. Default ``panels``.
   * - ``PROPOSALS_BASE_BRANCH``
     - The branch a proposal asks to be merged into. Default ``main``.
   * - ``PROPOSALS_MENU_GROUP``
     - The label of the menu group proposed screens are added under. Default
       ``Panels``. ``none`` leaves ``navigation.json`` alone.

The container reaches the forge through the deployment's proxy variables. With
no forge configured each draft's row in the Screens tab says so,
``propose_panel`` is refused with the reason, and the rest of the deployment
is unaffected.

The Panel Builder login
=======================

Every login that shows the Screens tab can build a screen and, with this app
selected, propose it. A deployment that wants one place for the job adds a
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
     proposals: {shown: true}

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
call there; a personal login approves those tools once per chat session. A
button or slider on a screen built on this login is refused like every write
on it. Try a screen that writes on a login whose tier may.

Review a proposal
=================

The request is the review. Read its description, then the files:

- the channels the screens can write, and whether any rule can retarget a
  write at run time;
- the references that lead nowhere: the screen shows nothing in their place;
- the menu entry, if you want the screen somewhere else in the menu;
- the library's report. ``LIBRARY-REPORT.md`` and ``.json`` are not part of
  the change. Regenerate them on the branch as
  :doc:`/how-to/web-terminal/canopy-library` describes and read the diff: it
  is the full list of what the library can write, run and open with the new
  screen in it.

A merged proposal is in the library once the deployment's checkout has it:
pull, then rebuild or restart as you do for any change to ``web/``.

In the Screens tab and from the agent
=====================================

A proposal is shown where its draft is: in the Screens tab, on the draft's row
of the sidebar's *Drafts* section. A draft with an open request reads *In
review*, with where it goes in the library as the menu will show it (``Panels ›
diagnostics``) and a link that opens the request on the forge in a new tab,
named in the forge's own notation (``!41`` on GitLab, ``#41`` on GitHub). A
draft with no open request says to ask the agent to propose it, or that the
forge is not set up or not answering. The mark goes when the request is merged
or closed. The app takes no tab and no section of its own: its panel is
``door_only``, so no sidebar row and no panel menu offers it, and the draft's
row is the one place a person sees it. A login that carries the app but not the
Screens tab has the tools and no mark.

A draft is marked by the proposals made from the draft store it is in. A
personal login has a store of its own and sees its own proposals; a shared
card has one store, so everyone who opens the card sees every proposal made
there. The app knows which draft a request came from by a record it writes as
the first line of the request's description: a comment the forge does not
draw, which starts ``<!-- proposals-app:`` and holds the draft id, the store,
the proposing login and the area as JSON.
The record is believed only on a request the app itself opened: one whose
author on the forge is the account ``PROPOSALS_TOKEN`` acts as, from a branch
of the project itself and never from a fork. A request opened by hand or by
anyone else, or one whose first line was edited away, marks no draft;
``panel_proposals`` still lists it. The app asks the forge once which account
its token is (``GET /user``); while the forge does not say, no draft is marked.

The mark needs a CANOPY that reads ``CANOPY_HOST_SECTIONS_FILE`` and knows an
entry that annotates its drafts. An older one shows no mark; proposing works
all the same.

The agent reads every open proposal with ``panel_proposals`` and does not
propose a screen that is already waiting under another name.

The app brings two skills. ``canopy-panel-design`` says how a screen is laid
out, coloured and checked. ``propose-panel`` is what the agent follows when a
person asks for a screen to be shared, proposed or pushed to the library: it
names ``propose_panel`` as the way there, so a deployment that also has
``request_push`` does not get a host-side request by mistake.
