.. _how-to-screen-by-chat:

======================
Build a Screen by Chat
======================

You can get a screen of your own without learning a screen editor. Tell the
agent what you want to see. It finds the channels, builds a CANOPY screen and
opens it in the Screens tab with live values. If the screen is useful to
others, ask the agent to share it: a maintainer reviews it and adds it to the
deployment's screen library.

Any login with the Screens tab can build screens. Sharing them is the job of
the ``panel-builder`` app, which ships with OSPREY and is part of the demo
preset. Before anyone can share, the person who runs the deployment connects
the app to GitLab or GitHub once; see `Set up sharing`_.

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
       An operator asks for a screen, then asks to share it with everyone. They allow draft
       edits once for the session and open the new draft from the Drafts section of the Screens
       tab. Before sharing, the agent asks again. Afterwards the draft's row shows that it is in
       review and where it will appear in the library. This is one unedited session: the agent's
       working time is sped up (marked ⏩&nbsp;with the factor), and the clock in the corner shows
       the real elapsed time. The forge in the recording is a local stand-in that speaks GitLab's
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
the beam lifetime*. You do not need channel addresses. Name the quantities and
the agent looks the channels up.

Before its first edit the agent asks for permission, and you can allow draft
edits for the rest of the chat session. The new screen shows up under *Drafts*
at the top of the Screens tab's sidebar. Open it and you can watch the agent
work: it checks the screen, looks at it in the light and the dark theme, and
fixes what does not fit. To change something, say what you want changed.

The screen stays a draft, stored with the login you built it on, until you
share it.

Share it with everyone
======================

When the draft is ready, ask the agent to share it and say where it belongs,
for example *propose it for the library under diagnostics*. The agent asks you
to confirm each time before it sends anything. It then gives you a link to a
review request in the repository that holds the library: a merge request on
GitLab or a pull request on GitHub. The screen joins the library only when a
maintainer merges that request.

Sharing writes nothing to the control system, so you can share from a
read-only login.

While the request is open, the draft's row under *Drafts* reads *In review*.
The row also shows where the screen will sit in the library menu
(``Panels › diagnostics``) and links to the request (``!41`` on GitLab,
``#41`` on GitHub). The mark disappears once the request is merged or closed.
A draft without an open request carries no mark; its row tells you to ask the
agent to propose it, or that the forge is not answering.

If the deployment is not connected to a forge, nothing is sent and your draft
stays as it is. The agent tells you which settings are missing, so you can
pass that on to whoever runs the deployment.

On a personal login you see your own drafts and your own requests. A shared
login has one set of drafts, so everyone who opens it sees all the requests
made there.

There is a second way to share a screen: ``request_push``, with a review on
the host. :doc:`/how-to/web-terminal/canopy-library` describes it.

Set up sharing
==============

This section is for the person who runs the deployment.

Turn the app on
---------------

The demo preset already includes the app: ``osprey init --preset demo`` copies
it into ``apps/panel-builder/`` and lists it under ``apps:`` in
``profile.yml``. With another preset, add ``--set 'apps.panel-builder={}'`` to
``osprey init``. In a deployment you already have, run
``osprey app add panel-builder`` in the repository instead.

The readonly, readwrite and admin tiers get the app without further setup;
these are the tiers that show the Screens tab. A login whose file under
``tiers/`` states ``lists: own``, which includes the shared logins, gets it
only when the app's line in ``profile.yml`` names it. Once a line is written
it is the whole list, so keep ``host`` and ``roster`` on it:

.. code-block:: yaml

   # profile.yml
   apps:
     panel-builder:
       shown: [host, roster, panels]

``panels`` here is a shared login (see `A login for building screens`_).

A login also needs the Screens tab, because that is where drafts live.

The app gives each of these logins two tools and two skills:

- ``propose_panel`` opens the review request.
- ``panel_proposals`` lists the open requests, so the agent does not propose a
  screen that is already waiting.
- The ``canopy-panel-design`` skill covers how to lay out, colour and check a
  screen.
- The ``propose-panel`` skill tells the agent to use ``propose_panel`` for the
  library. On a deployment that also has ``request_push``, this keeps the
  agent from starting a host-side request by mistake.

Connect a forge
---------------

The app runs in a container of its own. That container holds the forge token
and opens the requests, so the token never reaches a terminal. No login's
draft store is mounted into it either: the tool reads the draft where the
person is signed in and hands it over.

Put the forge settings in the deployment's ``.env``. The token is a secret and
must not go into a committed file. Then list the variables you set under the
app's entry in ``profile.yml``; that list is what passes them to the
container:

.. code-block:: yaml

   # profile.yml
   apps:
     panel-builder:
       services:
         panel-builder:
           env: [PANEL_BUILDER_FORGE, PANEL_BUILDER_FORGE_URL,
                 PANEL_BUILDER_PROJECT, PANEL_BUILDER_TOKEN]

Run ``osprey build`` and ``osprey up`` again. If you list a variable there and
set it nowhere, OSPREY reports it when the deployment starts.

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
     - A token that can push a branch and open a request. Give it the least
       the forge allows for that: on GitLab a project access token with the
       ``api`` scope and the Developer role, on GitHub a fine-grained token
       limited to this repository, with read and write access to its contents
       and pull requests. Either token can do more than that on the
       repository; protect the base branch on the forge so the token
       cannot write to it.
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

If the deployment reaches the forge through a proxy, add its proxy variables
(``HTTPS_PROXY``, ``NO_PROXY`` and the like) to the same ``env:`` list.

These variables serve screens only. The pull requests that carry accepted
settings changes come from a separate service with its own variables and its
own token (:ref:`profile-change-proposals`).

You can also leave the forge out. The deployment then builds and starts as
usual, people can build screens, and no draft carries a review mark. If
someone asks the agent to share, ``propose_panel`` refuses with a message that
names the variables to set and where to list them, and the agent passes that
on.

A login for building screens
============================

Any login with the Screens tab and this app can build and share screens. If
you want one dedicated place for the job, add a shared login: a chat next to
the Screens tab, with the CANOPY skills and no way to change the machine. Save
this as ``tiers/panels.yml``:

.. code-block:: yaml

   name: Panel Builder
   lists: own                    # the lists below are the whole selection
   default_panel: canopy         # the chat builds, the tab shows
   channel_finder_mode: graph

   hooks: [approval, error-guidance, memory-guard, notebook-update,
           cf-feedback-capture, config-drift, focus-validate, panels-context,
           workspace-delta, control-context, turn-state]
   skills: [canopy-panel-builder, canopy-operator, canopy-screens]
   agents: [channel-finder, facility-knowledge-graph]
   output_styles: [control-operator]
   web_panels: [canopy, channel-finder]
   mcp_servers: {}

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

Then name it under ``modules.web_terminals.shared`` in ``profile.yml`` to put
its card on the landing page, and add ``panels`` to the app's ``shown`` line
(`Turn the app on`_).

Everyone who opens a shared login works in the same draft store. That is why
the example makes each tool that edits a draft ask on every call; on a
personal login you can allow them once for the chat session. This login cannot
write to the control system, so a button or slider on a screen built here is
refused when you press it. To try a screen that writes, open it on a login
whose tier allows writes.

Review a shared screen
======================

This section is for the maintainer who reviews the request.

One request contains:

- the screen, at ``<library>/screens/<target>/<area>/<name>.screen.json``.
  ``<area>`` is the folder the person named (``rf``, ``vacuum-sr``). A
  proposal cannot place the screen anywhere else;
- the drafts the screen embeds or opens, if they sit in the screen's own
  folder or below it. They keep their places relative to the screen, so a page
  and its row template, or an overview and its detail pages, arrive together
  with their references intact;
- the images those screens show;
- one new entry in the library's ``navigation.json``, in a group for proposed
  screens and a subgroup for the area, so the merged screen appears in the
  viewer's menu. A library without that file gets no entry.

Start with the description, which is written for you. It marks every file that
replaces one already on the target branch. Text that comes from the draft or
the chat appears only inside code spans and fenced blocks. Then check the
files:

- the channels the screens can write, and whether any rule can change the
  target of a write at run time;
- the references the app did not follow (a screen outside the proposed
  screen's folder) and the ones that lead nowhere (a screen found neither
  among the drafts nor in the library). The viewer shows nothing in place of a
  missing screen;
- the menu entry, in case you want the screen somewhere else in the menu;
- the library's report. The request does not include ``LIBRARY-REPORT.md`` and
  ``.json``. Regenerate them on the branch (:ref:`canopy-library-report`),
  read the diff and commit it. The report lists everything the library can
  write, run and open with the new screen in it, and ``osprey build`` refuses
  a library whose report does not match its screens.

Do not edit the first line of the description. It is a comment the forge does
not display (``<!-- panel-builder: …``), and the app uses it to find the draft
the request came from. The *In review* mark appears only for a request the app
opened, with that line intact; a request opened by hand or from a fork marks
no draft.

After the merge, the screen is in the library as soon as the deployment's
checkout has it: pull, then build as for any other change to the library.
