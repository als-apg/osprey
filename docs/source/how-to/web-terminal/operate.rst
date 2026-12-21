Run the Web Terminal
====================

Start the Web Terminal from any OSPREY project directory:

.. code-block:: bash

   osprey web

It boots a local server on ``http://127.0.0.1:10100`` and prints a login URL of
the form ``http://127.0.0.1:10100/?token=…``. Your browser opens that URL for
you.

Opening the URL signs you in and then redirects to the clean
``http://127.0.0.1:10100`` address. Every later request rides the cookie it
sets.

The cookie is good for 12 hours by default, and it outlives closing the
browser. On a console other people sit at, shorten it: set
``modules.web_terminals.auth.session_lifetime`` in the deployment's config
(see :doc:`multi-user/login`).

The URL is printed once, but the token in it is the server's own secret. It
keeps working for as long as that server runs, so treat it like a password
rather than a one-shot code.

If ``OSPREY_TERMINAL_SECRET`` is already set in the environment you launch
from, ``osprey web`` uses that value rather than minting one. It says so
instead of printing a URL: the URL was printed wherever that secret came from.
Unset it and start again to get a freshly minted one.

Override the defaults, or point it at another project, with ``--host``,
``--port``, and ``--repo``.

To keep it running after you close the terminal, start it in the background:

.. code-block:: bash

   osprey web --detach     # start in the background
   osprey web stop         # stop it again

In background mode the process id and logs are written to
``var/osprey-web.pid`` and ``var/osprey-web.log`` in the project directory.

The login token lives only in the running process's memory and is never
written to disk. If you lose the printed URL, there is no way to recover it.
Stop the server and start it again (``osprey web stop`` then
``osprey web --detach``) to mint a fresh one.

Browsers already signed in stay signed in across that restart, because their
sessions live in a store on disk. ``osprey web sessions clear`` (with the
server stopped) forgets them.

What you get
------------

The window has a sidebar on the left and two panes:

- **Sidebar** (left) — the list of everything you can open:
  the :ref:`control-target chip <web-terminal-session-posture>` (which
  control target your login is on, and whether it may write), search, the
  **Sessions** row, the **Apps** and **System** sections, and a footer with **Docs**,
  **Feedback** (see :doc:`send-feedback`), **Sign out** (multi-user
  deployments only) and **☰ More**. See
  :ref:`web-terminal-sidebar`.
- **Agent** (right) — the operator chat, or a real terminal running the OSPREY
  agent when you open one from the pane's session switcher (the session title
  at the left of the Agent bar). It survives reconnects, and you can keep a
  few background conversations alive and hop between them.
  Close the pane with its **×**; the **Sessions** row in the sidebar opens it again.
- **Work pane** (middle) — the artifacts and panels you open from the sidebar,
  in tiles you arrange by dragging (`Tiles`_). New artifacts, plots, and data
  files appear under their session in the sidebar (`Sessions and artifacts`_)
  as the agent creates them, with no refresh. Your control-system tools
  (Channel Finder, the Logbook, the knowledge panel, and so on) open here too.
  See :doc:`panels`.

  On a fresh demo deployment the tree is not empty. Its first deploy lays down
  three past sessions from the ``demo-history`` scenario, with their
  transcripts and artifacts. You can open and resume them (see
  :ref:`how-to-run-scenarios`). ``osprey sim apply`` replaces these with the
  sessions of the set it applies, none for a set without ``demo-history``;
  your own sessions are kept.

Copying text works the way it does in a desktop terminal: drag over the
agent's output and the selection is already on your clipboard, with no key to
press.

To grab raw screen text instead (say, while the agent is busy), hold Option
(macOS) or Shift while dragging. Then copy with Cmd+C or Ctrl+Shift+C. Plain
Ctrl+C always interrupts the agent.

Serve the terminal over HTTPS for copying to work in every browser. On a plain
``http://`` page, copying falls back to an older browser mechanism that Safari
may refuse.

.. _web-terminal-settings-page:

The settings page
-----------------

The settings page (**☰ More** › **Settings**, or ``⌘,``) answers, without
opening a file, what the assistant in this terminal may do and what watches
it, and it is where you ask for a change. It shows the values this login's
build runs with. Nothing on the page changes a setting by itself: a change you
propose goes to the admin, the admin turns the changes they accept into a pull
request against the deployment's files, and the change takes effect once that
pull request is merged and OSPREY is rebuilt and restarted (see
:doc:`../build-profiles`).

The page has two panes. On the left is the tree of everything in Settings;
on the right is what you selected. With nothing selected the right pane shows
the overview: one row per part of the page, each with a one-line summary.

.. figure:: /_static/screenshots/settings_overview_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The settings page: the tree on the left with Assistant unfolded to Instructions, Helpers and Skills, and the overview on the right with one row per part and its summary.

   The overview Settings opens on, on the admin login. A dot on a folded row
   says something below it has a change. Captured with OSPREY
   |captured_settings_frame|.

.. figure:: /_static/screenshots/settings_overview_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The settings page: the tree on the left with Assistant unfolded to Instructions, Helpers and Skills, and the overview on the right with one row per part and its summary.

   The overview Settings opens on, on the admin login. A dot on a folded row
   says something below it has a change. Captured with OSPREY
   |captured_settings_frame|.

The tree's top level holds these parts:

- **Assistant** — what the assistant works from. It opens to the
  **Instructions** (the text the assistant reads at the start of every
  session), its **Helpers** (the helpers it can hand work to and what each
  reaches) and its **Skills**. Each text opens to its parts and their headings
  (:ref:`web-terminal-text-change-requests`).
- **Channel limits** — every channel with a limit: its range, largest step and
  unit, and the channels whose writes are refused. A line above the table says
  what happens to a channel that is not listed.
- **Permissions** — every action that can stop for your approval, with one of
  three values: *Asks me first*, *Runs without asking* or *Never runs*. An
  action that never runs is refused every time the assistant tries it, in a
  background job as well, and the assistant tells you so. Channel writes,
  Python runs and plan queueing follow the write switch on the control-target
  chip instead.
- **Checks** — the channel limits check, code review and, under
  **Watchdogs**, each watchdog. Code review and each watchdog show one state:
  *on*, *off in this build*, or *off for your login* with until when and who
  set it. A check held off for your login is shown in amber. On the admin
  login, a check that runs in this build has its own switch under it
  (:ref:`web-terminal-live-switches`).
- **Notes** — the notes the assistant reads at the start of every session,
  each with its date and who wrote it. Notes and the admin's switches under
  **Checks** are the two parts of the page that act at once, with no request
  (:ref:`web-terminal-notes`).

Below a rule come the change requests: **Your change requests**, the changes
you have sent and where each one stands, once you have sent one; on the admin
login, **Incoming change requests**, the requests waiting for an answer, how
many of them loosen a protection, and how many accepted changes are not in a
pull request yet. **Proposed changes** is the last row while you have any.

The word **Settings** at the start of the path line above a detail takes you
back to the overview. A **?** beside a title says in one sentence what that
part is about and what changing it does. When the panel is too narrow for both
panes, the tree folds behind **Browse**.

The search field above the tree, *Find a channel, permission, helper, skill or
heading*, replaces the tree with its answers while it holds text, grouped
under Channels, Permissions, Helpers, Skills and Headings in the texts.
Channels include the ones the limits table does not list, so you can find a
channel to give a limit to. Choosing an answer opens it and selects its row;
clearing the field brings the tree back as it was.

A value that comes from a :ref:`person file <multi-user-person-file>` rather
than the login's tier is marked *this login only*.

The admin login is the one ``web.config_panel.enabled`` marks, which the
``hello-world`` preset and the ``admin`` tier set.

.. _web-terminal-propose-change:

Propose a change
~~~~~~~~~~~~~~~~

A row you may ask to change has controls of its own: a choice, a switch or a
value. What you can propose, and where an accepted change is written:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - What you can propose
     - Where it lands
   * - Whether an action asks you first, runs without asking or never runs,
       and adding a skill from OSPREY's library — for your login only
     - Your login's :ref:`person file <multi-user-person-file>`,
       ``users/<roster name>.yml``
   * - Under **Checks**: what happens to a channel the limits do not list,
       code review (on or off, what it does when it objects, its time limit),
       and turning a watchdog on or off
     - ``profile.yml``, for every login
   * - Turning a skill off for every login (the admin login only)
     - ``profile.yml``
   * - **Channel limits**: one channel's entry changed, added or removed
     - The deployment's channel limits file

Where the deployment's channel limits live in its machine repository, a limits
change is made there: a limits line can be proposed and accepted, but no pull
request is prepared for it.

A row you cannot ask to change offers no control and says who can. A
per-login change needs a login that can keep choices of its own: a shared
login, or one whose access level is decided at sign-in, cannot. An instruction
text is changed in the text itself (:ref:`web-terminal-text-change-requests`).
Turning the channel limits check off, changing many limits at once and letting
the assistant change OSPREY's settings without asking are not offered on the
page.

Each change you make goes into **proposed changes** at the foot of the page,
one line per setting:

- The line is marked **LOOSENS** or **TIGHTENS**, and *acts outside OSPREY*
  when the action reaches beyond it (publishing, registering a panel,
  stopping or removing something, starting a job by hand). The page works the
  mark out from the change; you do not choose it. Turning a watchdog on
  tightens; turning one off loosens. Setting an action to *Never runs*
  tightens; moving it away from *Never runs* loosens, and acts outside OSPREY
  where that action does.
- The line says whom it reaches: every login, or your login only.
- A **Reason** box, marked *(optional)*, takes a note for the admin. No change
  needs a reason. One you give is quoted in the pull request.
- **Undo** drops one line; **Discard all** drops them all.

Setting a value back to what it already is removes its line, and changing one
setting twice leaves one line. Your proposed changes are kept when you reload
the page. A value the setting does not take is refused on the spot, with a
sentence that says why.

.. _web-terminal-send-change-request:

Send a change request
~~~~~~~~~~~~~~~~~~~~~

**Review and send** opens a review of your proposed changes. It names the
admin they go to and whom each line reaches, and it says: *Nothing changes
until the admin accepts, the pull request is merged and OSPREY is rebuilt and
restarted.*
**Send change request** sends them.

**Your change requests** then lists each line as sent, withdrawn, accepted,
declined (with the admin's reason, when they gave one), being prepared or in a
pull request. While a line is unanswered, **Withdraw** takes it back. A sent
request cannot be edited: withdraw it and send a new one.

A request is recorded under the login you are signed in as; on a shared login
that is the shared login. Every login sees only its own requests. They are
kept on disk, through a restart or a rebuild.

Where the deployment has no admin login, you can still propose changes, but
the page offers no send and says that a request has no one to go to. A
terminal run with ``osprey web`` straight on a host, outside a container, has
no proposed changes at all, and the page says they are not available on this
login.

.. _web-terminal-accept-change-request:

Accept a request and prepare the pull request
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the admin login, **Incoming change requests** lists every request waiting
for an answer: who sent it and, for each line, its mark, the value running
now, the value in the files, the value proposed, and the sender's reason when
there is one. Every admin login sees the same list. For each line:

- **Accept** moves it to the accepted list.
- **Decline** closes it, with a reason for declining if you want to give one.
- Some loosening changes are strict, among them removing a channel's limits
  entry. Their button reads **Accept...** and asks you to type the setting's
  name first.
- **Accept all** accepts every waiting line except the ones to look at one by
  one: lines that loosen or act outside OSPREY, strict lines, and lines whose
  setting changed since the request. Those stay in the list.

.. figure:: /_static/screenshots/settings_incoming_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: Incoming change requests on the admin login: one waiting request from alice, a line added to the safety text shown as its before and after, with Accept... and Decline.

   **Incoming change requests**, with alice's change to the safety text
   waiting. A safety text's button reads **Accept...**. Captured with OSPREY |captured_settings_frame|.

.. figure:: /_static/screenshots/settings_incoming_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: Incoming change requests on the admin login: one waiting request from alice, a line added to the safety text shown as its before and after, with Accept... and Decline.

   **Incoming change requests**, with alice's change to the safety text
   waiting. A safety text's button reads **Accept...**. Captured with OSPREY |captured_settings_frame|.

Each line's mark is worked out again against the deployment's current files
when you accept it and when the pull request is prepared. A line whose setting
changed since it was sent shows *changed since the request* with its new mark,
and needs **Confirm again**. Two lines that change one setting are shown as
conflicting.

Your own changes as admin skip the request: **Add to pull request** puts them
straight on the accepted list.

**Prepare pull request** first shows each file the accepted lines land in,
whether it is added or replaced, and flags a line the deployment would refuse.
Confirm, and OSPREY runs the build's checks on those files; if they refuse
them, nothing is opened and the lines are accepted again. Otherwise OSPREY
opens one pull request on the deployment's repository, with one section per
file and each reason quoted under its line. **Open pull request** takes you to
it. Review and merge it on the forge, then rebuild and restart OSPREY for the
changes to take effect.

Accepting works on its own, but preparing a pull request needs the
deployment's forge to be set up (:ref:`profile-change-proposals`). Until it
is, **Prepare pull request** says that pull requests are not set up and the
accepted lines wait.

.. _web-terminal-text-change-requests:

Ask for a change to the assistant's instructions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Read a text.** Under **Assistant**, the **Instructions** and each helper's
and skill's text (**Read its text** on its row) open whole in the right pane,
in reading order. Two lines above the text say what it does and who reads it
when. **Formatted** shows it as the assistant's Markdown renders;
**Markdown** shows it as written. The page remembers your choice for your
login.

.. figure:: /_static/screenshots/settings_text_formatted_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: A helper's text open in the right pane: two header lines, the Formatted and Markdown switch, and the text's parts, each with a caption saying where it comes from and when it is placed.

   A helper's text, Formatted. The greyed box stands for parts this login
   does not get. Captured with OSPREY |captured_settings_frame|.

.. figure:: /_static/screenshots/settings_text_formatted_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: A helper's text open in the right pane: two header lines, the Formatted and Markdown switch, and the text's parts, each with a caption saying where it comes from and when it is placed.

   A helper's text, Formatted. The greyed box stands for parts this login
   does not get. Captured with OSPREY |captured_settings_frame|.

A text is built from parts, and each part has a caption when there is
something to say: where it comes from (*from OSPREY*, *this deployment's own*,
*changed by this deployment*, *yours*), the settings its filled-in values come
from, the condition it is placed under, and the other texts that read it.
Parts placed only for other logins or other kinds of deployment are greyed,
with the reason. A part *made from settings* is shaded and has no editor: it
changes when those settings do.

**Change a text in place.** On a part you may change, **Request a change**
(or **Change the text** on the admin login) opens the part's Markdown in place,
fill-ins as written. **Add to proposed changes** adds the edited part to your
proposed changes, where you send it like any other line; on the admin login,
**Add to pull request** puts it on the accepted list. The part then offers **Edit again**,
**Before and after**, which marks the words that changed, and **Undo**, and its
row in the tree reads *change waiting*. A safety part says that the admin types
its name to accept the change.

.. figure:: /_static/screenshots/settings_editor_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: A part of a helper's text open in its editor: the raw Markdown in a text box, with Cancel and Add to proposed changes below it.

   The opening part of a helper's text, open in its editor on the admin
   login. Captured with OSPREY |captured_settings_frame|.

.. figure:: /_static/screenshots/settings_editor_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: A part of a helper's text open in its editor: the raw Markdown in a text box, with Cancel and Add to proposed changes below it.

   The opening part of a helper's text, open in its editor on the admin
   login. Captured with OSPREY |captured_settings_frame|.

.. figure:: /_static/screenshots/settings_tree_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The tree unfolded to a part of a helper's text marked change waiting; on the right, the part with its before and after, one guideline's changed words marked.

   A part with a change waiting, its before and after open. Captured with
   OSPREY |captured_settings_frame|.

.. figure:: /_static/screenshots/settings_tree_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The tree unfolded to a part of a helper's text marked change waiting; on the right, the part with its before and after, one guideline's changed words marked.

   A part with a change waiting, its before and after open. Captured with
   OSPREY |captured_settings_frame|.

If you leave a text or close the panel with an edit you have not added, the
page asks first: *You have an unsaved change to this text. Discard it?*

Only the person a text belongs to can ask to change the text their login
alone reads, and it needs a :ref:`person file <multi-user-person-file>` for
that login. On the admin side a text line differs from a setting line:

- It carries no **LOOSENS** or **TIGHTENS** mark.
- **Accept all** never takes it; each text line is accepted one by one.
- A change to a safety text needs its name typed before it is accepted.
- If the text changed after the request was sent — an edit in the repository,
  or an OSPREY upgrade that changed OSPREY's text — this is caught when the line
  is accepted and again when the pull request is prepared, and the line must be
  accepted again against the current text.

An accepted text lands in the deployment's repository through the pull request:
a rule in ``agent/rules/<name>.md``, the shared web-terminal text in
``agent/context/base.md``, and a person's own text in
``agent/context/<login>/extra.md``. A text that was OSPREY's becomes the
deployment's own copy, so a later OSPREY change to it is reported by the build
instead of replacing it (:ref:`profile-instruction-text`).

.. _web-terminal-draft-change:

Ask the assistant to draft a change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a container, you can ask your login's assistant for a change — say, to have
an action run without asking you first, or to reword a rule. With its
``draft_setting_change`` tool it can draft any change you could propose on the
page yourself, and nothing else. For an instruction text it reads the text
first and drafts the whole new text; a text made from settings it cannot
draft, and it names the settings to propose instead.

The line appears in your proposed changes tagged *drafted by the assistant*,
and the tag stays with it on the admin's side. A drafted line changes nothing
and is not sent: you review it like any other, and sending it is your step.

.. _web-terminal-live-switches:

Turn a check off for your login
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the admin login, open **Settings** › **Checks**. Under code review, and
under **Watchdogs**, a line *Off for my login*, marked *live*, carries the
check's **Turn off** or **Turn back on** button. The switch goes by the
check's own name: *Code review*, or the watchdog's own name (*Watchdogs* when
several run, as one switch pauses them all). Only a check that runs in this
build has a switch, so a switch can take a check out but not turn on one the
build leaves off; such a check reads *off in this build*. The channel limits
check has no switch, and other logins have none.

A live switch is not a proposed change. It acts at once, it adds no line to
**proposed changes**, and it reaches your login only: every other login keeps
its checks, and nobody else sees your write switches.

**Turn off** opens a dialog that says what goes unwatched meanwhile (with code
review off, the assistant's Python and notebook code runs unreviewed; with the
watchdog off, open holds stay open), and asks two things, both optional:

- **Why**, marked *(optional)*. No switch move needs a reason. One you give is
  shown in the banner and in the check's state.
- **Hours**. Leave it empty and the check stays off until you turn it back on.
  Give a number and the check comes back on by itself once that many hours
  have passed.

While a check is off, its state under **Checks** reads, for example, *off for
your login until 16:00, set by carol*, followed by the reason when you gave
one. A banner on the overview says it too, for example *Code review is
off for your login until 16:00. Set by carol 14:02.* **Turn back on**, in the
banner or under the check, turns the check on again. Every move is recorded in
the audit trail.

A move takes effect without a restart. When in doubt a check reads on: once
its end time has passed, and whenever the switches cannot be read, in which
case the banner says so. A move made with the assistant's own credentials is
refused.

In a multi-user deployment with an admin access level, the ``live-switches``
service keeps the switches outside every terminal, so a switch-off with no end
time lasts through a restart and a rebuild (:ref:`profile-live-switches` says
how it is protected and what it does not cover). A single-user deployment,
and a terminal started with ``osprey web`` straight on a host, keep them in
the terminal process: there a switch-off ends when the terminal restarts, and
the banner says so.

.. _web-terminal-notes:

Notes
~~~~~

**Notes** is your login's notebook: what the assistant reads at the start of
every session, such as how you like a report laid out. Notes change no check
and no limit.

Each note shows its text, its date and who wrote it: *written by carol*, or
*written by the assistant, approved by carol*. A note whose writer was not
recorded shows only its date. A note marked *read when relevant* is kept on a
page of its own, which the assistant opens only when it bears on the work.
The assistant reads only the start of the notebook at session start; when
your notes reach past that point, the detail says so and marks each note past
it *not read at session start*.

**Add a note**, **Edit** and **Delete** act at once, with no request. When a
note changed after you opened it, in another window or by the assistant, the
page reads the notebook again and says so, and nothing is overwritten. A login
has one notebook: on a shared login, everyone signed in to it shares the same
notes.

**The assistant asks before it saves a note.** When it wants to remember
something, the approval prompt shows only the notes it would add, change or
remove, and says so when it would change or remove a note someone added on
this page. Approve, and the note is saved as written by the assistant and
approved by the person signed in, when the terminal knows who that is.
Decline, and nothing is saved. Where nobody can answer, in a dispatched run or
a session that runs without asking, the note is refused with *No one is here
to approve a note.* No setting turns the question off;
:ref:`profile-memory-guard` says what it does not cover.

.. _web-terminal-tiles:

Tiles
-----

The work pane is tiles, and a tile shows one panel. Its header shows the
panel's name, up to three of the panel's icons, **⋯**, **Open in new window**
and **×**.

**⋯**, or a right-click on the header, opens the tile's menu. **This panel**
lists the panel's own actions and any icons a narrow tile has no room for.
**Tile** lists the tile's actions, among them **Open panel** (▸ **Right**,
**Down**, **Replace here**), **Zoom**, **Open in new session**, **Reload** and,
when the panel has a documentation page, **Help**. Shift+right-click shows the
browser's own menu.

**Open in new session** starts a new session and opens that pane in it, on the
left of the Agent pane. The new session has no other pane. The pane opens at
its start page, not at the page it showed. The same row is in the menu of a
panel's row in the sidebar, whether or not the panel is open, and in the menu
of an artifact under a session in the sidebar. An artifact opens as a tile that
shows the notice that it comes from another session. If the agent is working,
OSPREY asks before it ends the turn. If you keep the turn, nothing changes.

To zoom one pane and not the page, hold Ctrl and scroll over the pane. On
macOS, hold Cmd. A pinch on a trackpad does the same. **Zoom** in the tile's
menu sets a level from 75% to 200%. While a pane is not at 100%, its header
shows the level; click the level to go back to 100%. The Agent pane and each
panel keep one zoom, and each artifact keeps its own. The browser remembers
them. Over content that the page cannot listen to (a plot, a table or a
notebook in an artifact), Ctrl+scroll zooms the page; use **Zoom** in the menu
there.

A panel you open — from its sidebar row, from a link, from the **+** menu,
or one the agent opens for you — takes the service tile you used last and
replaces the panel it showed. Nothing resizes,
and the panel it replaced stays in the sidebar, one click away. A panel
already open is brought forward where it is. To open a panel in a tile of
its own, pick **Open in a new tile** from its row's menu, or drag the row
(below).

Drag a whole tile (by its header) or a sidebar row, and drop it on a tile's
edge or on the work pane's edge:

- **Edge**, the outer band of a tile on each side: the tile splits in two, the
  dropped item on that side. No other tile changes size.
- **Dock edge**, the outermost strip of the work pane: a new tile along that
  whole side.

The highlight during the drag is where the item lands. A drop on a tile's
header or centre does nothing. The agent pane is always its own tile: a drop
onto it splits it, and a panel never replaces it.

**×** closes the tile; its space goes to the tile it was split from. The panel
stays in the sidebar, and its row opens it again. The browser you set it in
remembers the arrangement: tiles, the panel each shows, and sizes.

A layout saved by an earlier release with several panels in one tile comes
back showing the panel that was in front. The others are in the sidebar.

.. _web-terminal-one-session:

The chat and the terminal
-------------------------

The Agent pane is the operator chat. To reach the agent's terminal, click the
session title at the left of the Agent bar and pick **Open terminal**, the last
row; **Back to chat** returns. The choice belongs to the browser tab, and a new
tab opens on the chat.

The chat and the terminal are two windows onto one conversation. They share
one session, one write state and one transcript, and only the one you are
looking at runs the agent. The terminal is offered only where the profile
turns it on; see :ref:`config-web-terminal`.

Handing the agent over waits for the work in flight. What you see depends on
what the agent on the other side is doing when you switch:

- **Mid-turn.** The side you arrive in reads *Finishing the running turn*,
  with the time you have been waiting, and offers **Stop and switch now**. Let
  the turn finish and the conversation reappears where it left off, with
  everything said so far already in the log.
- **Idle.** There is nothing to wait for. The side you arrive in reads
  *Restarting the agent…*, with no clock and no stop button. A restart that
  runs past about four seconds turns into the mid-turn wait.

Nothing ends the wait on a clock: only the turn finishing, closing the page,
or **Stop and switch now** ends it. The button interrupts the agent, and stops
it outright if it has not yielded within five seconds. A deployment built
before this wait existed behaves differently; see
:ref:`Upgrading from earlier releases <web-terminal-upgrading>`.

A refusal can meet you instead of the wait:

- *This session is in use in another tab.* means another browser tab holds
  it. Close that tab, or work there instead.
- *The previous agent is still shutting down.* is the one worth retrying, and
  the card offers **Retry**.

The chat and the terminal run the same Claude Code version, the one
``claude_code.cli_version`` names. If the chat is refused because that version
is not installed, the server log says which one to install; see
:doc:`/getting-started/installation`.

.. _web-terminal-chat-queue:

Sending a message while the agent works
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

While a turn runs in the chat, **Send** becomes **Stop** and the composer
stays open. A message entered meanwhile is queued: it waits above the
composer, one row per message, until the agent takes it in.

- **When it is sent.** The agent takes a queued message in after the tool
  calls it is running, inside the same turn. If the turn makes no further
  tool call, the agent answers the message in a turn of its own right after.
- **While a card waits.** A question, an approval or a plan card holds the
  turn, so a queued message is sent after the decision on the card. Enter in
  the composer queues the message; it never answers the card.
- **Taking it back.** The **x** on a row returns that message to the composer,
  until the agent has it.
- **Sending it now.** The button on the first row ends the turn and has the
  agent answer the queue next. It names what that does to a waiting card:

  .. list-table::
     :header-rows: 1
     :widths: 30 35 35

     * - The turn waits on
       - The row reads
       - The button
     * - nothing (the agent works)
       - *Queued · sent after the current step*
       - **Interrupt and ask now**
     * - a question
       - *Queued · sent after the question is answered*
       - **Interrupt and ask now** (declines the question)
     * - an approval
       - *Queued · sent after the decision on the card*
       - **Deny and send**
     * - a plan
       - *Queued · sent after the decision on the plan*
       - **Keep planning and send**

- **Stop.** **Stop** ends the turn without sending the queue: the queued
  messages return to the composer.
- **Slash commands.** A slash command is not queued. It stays in the composer
  and a notice says it runs between turns; send it when the agent has
  finished.

The queue belongs to the session, not to the browser tab. It survives a
reload, shows in every tab you have on that session, and a message can be
taken back from any of them. Another operator's queue is never shown to you.

A message the agent never took in is kept and shown as *Not sent · the turn
ended first*, with **Send** and the **x**. That happens when the agent
process ends or is restarted with messages still queued: a switch to the
terminal, a logout, a restart of the web terminal. The message is still
there when you come back to the session. It is not sent on its own: it goes
out when you press **Send**.

Clearing a conversation
~~~~~~~~~~~~~~~~~~~~~~~

Run ``/clear`` in the terminal to start a new conversation under the same
session. The write state and the control target you are on carry over, and
the chat shows the cleared conversation too.

Beneath the composer, a context meter shows how full the context window is.
From 80 percent it suggests ``/compact`` or a new conversation.
On the same line, a tag shows the name of the model that answers in the chat.
Hover over the tag to see the full model ID. Click it to switch to another
model the provider serves, between turns; it answers from the next prompt.
A new conversation, or a switch to the terminal and back, returns to the
deployment's model.

Attaching a file
~~~~~~~~~~~~~~~~

Attach a file to a message with the paperclip button. You can also paste an
image, or drop a file on the composer. The file is uploaded when you attach
it. An attachment chip shows the file name and its size. To remove an
attachment, select its chip's **x** button. Type your question, then send.
The chat does not send a file by itself. The agent opens the file with its
Read tool.

The chat accepts images (PNG, JPEG, GIF, WebP), PDF files, and plain-text files
(TXT, LOG, CSV, JSON, YAML, Markdown, Python). A file can be 20 MB at most. A
message can carry 10 files. One chat can hold 200 MB of files. A file of
another type, or a file that is too large, is refused. The attachment chip
shows the reason.

The agent reads an attached file from the uploads directory under the agent
data directory. The deployment allows the agent to read that directory, so the
read raises no approval card. A file outside it can still raise one. A file
that you attach but never send is deleted after 24 hours.

.. _web-terminal-session-posture:

The control-target chip
-----------------------

The chip shows which control target the agent writes to and whether it may.
It sits in the sidebar and answers, at a glance, the question every write
depends on: *if the agent writes now, which target does it land on, and may
it?*

It is one row: an icon for the target, the target's name, the write state
with the target's dot before it, and an arrow. It reads like this::

   ⌖ Rehearsal  • asked  ⇕

Put the pointer on the chip to see the same facts as one sentence, for
example *Control system: Rehearsal, writes asked*.

When programs wait for your approval (see
:ref:`web-terminal-approve-program`), a number on the corner of the icon
shows how many. The row gets a second line, for example *2 write requests
waiting · Review*, and an accent outline. The number stays on the icon when
the sidebar shows icons only. With no request, the row has no number and no
second line.

The first part names the control target your login is on, by what it **is**:

- **Live** --- the facility's own. Writes move hardware.
- **Rehearsal** --- a copy of the real machine's controls, same channel names,
  no hardware behind it. Nothing moves.
- **Virtual** --- the virtual accelerator: a physics model with beam in it,
  served from its container or in process. Nothing moves.

A deployment can put its own names on its targets (*Example Research
Facility storage ring* rather than *Live*). What the target is stays behind
the small ⓘ beside its name either way. That tooltip also keeps the controls
server's own technical label.

The second part is **your login's** write switch for that target, and what
the next write would get:

- **writes asked** --- every control-system write asks you first, in the
  approval card.
- **writes allowed** --- the same writes run without a prompt.
- **writes off** --- writes are refused. Reads are untouched: the agent keeps
  its full view of the control system and of the project, and can still run
  analysis, plots and read-only Python.
- **writes locked** --- your write switch is armed, but something the chip cannot lift
  refuses the write. The popover shows the phrase for it and who lifts it.
- **· program** after any of these --- for example **writes off · program**:
  a program's write authorization you approved is in force on this target
  (see :ref:`web-terminal-approve-program`). The word before it is still your
  own switch. The program may write the channels you approved, inside their
  ranges, until it ends, whatever your write switch says. Its dot is a ring around a
  centre rather than a solid dot. The target's *off* control revokes it, and
  the program's next write is refused.

A write switch is one login's. Two logins on the same target each have their own,
and one login's position never changes the other's writes.

Click the chip to open a popover next to the sidebar. It covers **every**
control target the deployment configures, not only the one you are on. A click outside the popover, Escape, or a change of the window or sidebar
width closes it. When a confirm dialog is open over the popover, the first
Escape closes only the dialog.

The target you are on, and the others
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The target your login is on is a card at the top: its name and its write
switch. Every other target is a row below the card with the same shape and
the actions.

What writing to a target means (*Writes move hardware*, or one of the
*nothing moves* lines) sits behind the small ⓘ beside each name, on hover or
keyboard focus. The target's endpoint and the server's own label sit there
too. The controls are:

- **The write switch** --- per target, for every session of this login:
  *off*, *asked* or *allowed*. *Off* is always available. A position your tier
  or a lock forbids is disabled, with the reason on hover.
- **Switch to** --- moves your login onto that target. Where a target switch is
  not available, the button's place is taken by a short phrase for the reason
  --- ``not set up``, ``needs gateway ack`` --- with the server's full
  sentence on the tooltip. On a fresh deployment the real machine reading
  ``not set up`` is the normal state, not a fault: authoring its gateways is
  the go-live edit.

A target that stops answering says so --- ``not answering``, in red, next to
its name. A target that answers says nothing about it. Endpoints, gateway
roles and the age of the last probe stay on the tooltips and in the
confirmation dialogs, where the decision is actually made.

The foot has **Turn all writes off**. In one click, every write switch of your login
goes off, a target no longer configured included, and every program
authorization you approved is revoked. It stops your login's writes only;
other logins keep theirs. It is enabled while any of your write switches is armed or
a program authorization of yours is in force.

.. _web-terminal-approve-program:

Approve a program's writes
~~~~~~~~~~~~~~~~~~~~~~~~~~

A program that writes with nobody at a prompt, such as an optimizer run, asks
for a **write authorization**: these channels, inside these ranges, this many
writes, until this time. To approve a request that names your login:

#. Open the review dialog. Use one of these:

   - Click the second line of the chip, *N write requests waiting · Review*.
   - Click the number on the chip's icon.
   - Click the chip, then click **Review** beside the request under
     **Programs**.

   A panel can also open the dialog on a request that its program made.

#. Select the request in the list on the left. Each request shows its label,
   its number of channels and writes, and the time until it expires.

   The right side shows the selected request. While the current values are
   read, it says *Reading current values*. A target that does not answer
   within a few seconds leaves them *not read*. The request then shows:

   - every channel with the range asked for, the limits-database bound it sits
     inside, and its current value;
   - the number of writes (steps), what the run does at the end (nothing,
     apply the best point found, or restore the values it started from), the
     expiry, the lease the program renews while it runs, the program (holder)
     and the run's label;
   - that a write the limits refuse still costs its step.

   The bottom of the dialog says in one sentence what an approval lets the
   program do.

#. Click **Approve** to issue the authorization, or **Decline** to refuse it.

   Approving is the confirmation for every write the run makes inside it,
   even when your tier is *asked*: the program's writes are not prompted one
   by one. Once approved, the target's word reads **· program** after it.
   The authorization is listed under **Programs** with its steps used of its
   total, when it ends (the time left; hover for the exact time) and
   **Revoke**.

   Declining removes the request from the list. The program stops its wait at
   once with ``auth_revoked`` (*Declined by* your login), and does not wait
   until the request expires. A declined request cannot be approved later;
   the program must ask again.

   After an answer to the last waiting request, the dialog closes and a short
   notice at the control-target row names the answer. While other requests
   wait, the dialog stays open and no request is selected. The right side
   tells you what occurred. To answer the next request, select it in the
   list. This also occurs when the selected request leaves the list before
   you answer it.

#. Press Escape or click **Close** to close the dialog without an answer.

What can go wrong:

- **Approve** is refused, with the reason in the dialog, when any of these
  holds:

  - your tier is ``never`` or cannot be read;
  - this terminal runs read-only;
  - a range is outside the limits database;
  - a channel has no numeric range there, or a current value that is not a
    number;
  - another program already holds one of the channels on this target.

- A program that issued its own authorization while your write switch stood at
  *allowed* is listed under **Programs** too, marked self-issued, and an
  approval refuses to overlap it. It has no **Revoke**: moving the target's
  write switch off *allowed* ends it.
- **Revoke** on an authorization that had already ended says
  *Already stopped*.
- **Decline** is refused only for a request that already has an answer, that
  names another login, or that names a target that this deployment does not
  configure. Your tier and the locks do not refuse it: a decline allows no
  write.

An authorization ends when its steps are used, at its expiry, when the
program stops renewing its lease, or at a stop. One whose steps are used or
whose lease lapsed leaves the chip at once. Nothing renews an ended
authorization; the program asks again.

To stop an authorization, use **Revoke**, the target's *off* control, or
**Turn all writes off**. The program's next write is refused.

The same approval is available without a web terminal through
:ref:`osprey write-authorization <cli-osprey-write-authorization>`.

Turn writes off, or on
~~~~~~~~~~~~~~~~~~~~~~

The write switch is **per target**. Turn the real machine off and work on the
simulator carries on. That is the point: you put the target you are worried
about out of reach without giving up the one you are working on.

**Narrowing** (to *asked*, or to *off*) applies as you click, and nothing
refuses it --- no lock, no read-only run, no second terminal. If a stop cannot
be recorded, you are told plainly that it did not take effect. The chip never
shows an off that was not recorded.

**Widening** asks first. The confirmation names the target and says whether
writes will still prompt.

- Tick *Don't ask again on any target* to skip the confirmation for every
  move to *asked* or *allowed*, the live machine included.
- Shift-click, or *Ask again* in the popover, brings it back.
- If a stop lands while you are confirming, the move does not take effect.
  The chip re-reads and you click again.

**Nothing is restarted.** Every gate reads the write switch at the moment of the
write.

- A narrowing reaches every next write, runs already going included: the
  agent's next tool call, a running notebook cell's or Python run's next
  write.
- A widening reaches the agent's tool writes at their next call. A notebook
  cell or Python run already going keeps the position it started with, and
  the next one follows (:doc:`notebooks`). The confirmation says so.

**What the chip cannot lift.** A write is refused for one reason: the first
that holds. Locks that no click lifts are checked before the write switch. The chip
shows that reason's phrase on the row, and the agent is refused in the same
words.
Each phrase ends by naming the control target --- *(Concerns the
stand-in.)*:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Phrase
     - Who lifts it
   * - *the deployment is running read-only*
     - The deployment admin. The chip cannot.
   * - *this login's write tier does not allow them*, *this login's write tier
       is not known*
     - The deployment admin.
   * - *this scheduled or triggered job runs for no login*
     - The deployment admin. No switch covers it.
   * - *this target's writes belong to another login*
     - Only that login.
   * - *the control target this connector writes to is not known*, *the write
       switch cannot be read*, *the write gateway has not yet followed the
       target switch*
     - Retry, then the deployment admin.
   * - *this run was started with writes held off*
     - Run it again without the pin.
   * - *Writes are off*, *a stop came after the turn-on began*
     - You: move the write switch to asked or allowed.

A position past your login's tier (:doc:`multi-user/tiers`) acts as the tier
until the tier is restored.

Switch to another control target
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Switch to** on a row moves your login onto that target. To
switch:

#. Click **Switch to** on the target's row.

   A confirmation opens. It says where every control read and write goes
   next, and your write switch's position there: the write switch is per
   target, and it does not travel with you. This dialog too can be skipped
   with its own *Don't ask again on any target*.

#. Confirm the move.

   The page that holds the control context runs the same checks the agent's
   own switch runs. It checks that the move is allowed, and that nothing is
   mid-flight on the target you are leaving. It records the outcome. Your
   login's control-system servers then move themselves onto the target and
   report when they have arrived.

#. Watch the row. It reads ``switching…`` until every server has arrived, and
   then ``✓ switched``. A bar under it, and on the chip, counts the steps:
   request sent, accepted, then one per server.

The outcome line leaves the row after about a minute --- an outcome is news
for as long as someone is watching for it.

What can go wrong:

- The row reads ``✗`` with the phrase for the refusal --- the same refusal,
  for the same reason, the agent is given.
- A server that could not make the move says so by name, so you know which
  one to look at.
- If nothing answers within 30 seconds, the row reads ``✗ no answer``:
  nothing that could carry out the target switch was alive to pick it up.
- Ask for a second target switch while one is still landing and it is refused
  rather than queued, naming the servers still working. Wait for the chip to
  settle and ask again.

**Switch to** is the one control a second web terminal of the same login does
not hold. Only the process holding the control context moves the login,
and elsewhere the button's place names the holder. The write switches work
from either.

What the target switch itself is gated on --- the approval prompt, the limits
posture, the archive --- is :doc:`../control-systems/switch-control-target`.

Where the control target and the write state live
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both belong to **the login the terminal acts as**, not to any one session,
and nothing is written to ``config.yml``. Every session, window and notebook
kernel of that login sees the same target and the same write switches.
Turning writes off on a target takes them away from all of them, and a target
or write switch made in one window applies in the other. That is the point ---
a write switch you can only see from the page you happen to be on is not a safety control.

Both are recorded together on disk. They are written as soon as you click and
read back when a server starts. Restarting the container therefore never
quietly widens a write switch or moves a login off the target somebody put it
on. Coming back to the deployment's default target is a target switch like any
other.

That record sits in a directory named for whoever the terminal is acting as:
``var/agent_data/control_target/<name>/control_context.json``. On a multi-user
deployment every user has their own container and their own volumes
(:doc:`multi-user/index`). There, "the deployment" means the stack that user
is working in, and ``<name>`` is that user: alice's settings are in
``control_target/alice/`` on the host. No user's chip decides another user's
writes.

What refuses a write, and how firmly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each write route is refused by the layer that owns it. One of them is
best-effort rather than enforced:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - What the agent tries
     - What refuses it
     - What that means
   * - ``channel_write`` --- any control-system write
     - The connector, before the control system is asked
     - **Enforced.** The writes-check hook denies it first as well, but the
       connector is the layer that holds if the hook does not run.
   * - ``execute`` with ``execution_mode="readwrite"``
     - The Python executor's own gate
     - **Enforced.** The run is refused outright; a ``readonly`` ``execute``
       is unaffected and runs normally.
   * - Any other write tool the writes-check hook covers --- for example the
       Bluesky queue's arming tools, where that server is enabled
     - The writes-check hook
     - **Best-effort.** It is the first hook in the chain and the only
       switch-aware layer those tools have; a hook that fails to run does not
       refuse.

Every layer speaks the phrase from the table above, so a refusal never sends
you to the wrong control. A write switch you turned off sounds like *"Writes are
off; turn it on from the chip in the web terminal. (Concerns the live
machine.)"* --- and the chip is where you move it. A read-only run says the
chip cannot lift it, and a refusal nobody set --- a write switch that cannot be read
--- says to retry, then ask the deployment admin.

.. note::

   **The other surfaces.** The operator chat and websocket run
   their agent through the Agent SDK rather than a terminal, and notebook
   kernels run no agent at all. All of them read your login's write switches at
   write time, so a write switch you set and a move you make reach every one of
   them --- because what the chip changes is your login's record rather than
   anything belonging to the window you are looking at.

   A notebook kernel is the one surface where *when* is worth knowing. Off
   refuses the running cell's next write; a widening, or a move to another
   target, reaches the next cell you run. See :doc:`notebooks`.

   .. _web-terminal-service-door:

   Where a deployment also serves a panel at an address of its own, that
   address is a **service door, not a terminal**. Log in there directly and the
   deployment has no name to put on what you do, so no write switch covers it: a
   plan queued from that page writes nothing (``owner_unknown``). Reaching the
   same panel from its place in the terminal is the named path, and the one the
   chip governs.

.. _web-terminal-sidebar:

The sidebar
-----------

The sidebar is on the left. From top to bottom, it shows:

- The OSPREY mark and the label toggle.
- The control-target chip. It is one row that shows the control target your
  login is on, if the agent can write to it, and the health of the
  services. Click the chip to open the
  :ref:`control-target popover <web-terminal-session-posture>`.
- **Search**. It opens the command palette. The shortcut is ⌘K on macOS and
  Ctrl+K on other systems.
- The groups of panel rows. At first there are three:

  - **Sessions**, the first group, has no heading. It starts with this row:

    - **Sessions** opens the agent pane and your session tree below it
      (`Sessions and artifacts`_); with the pane open, it folds or unfolds
      the tree. Its **+** starts a new session. When the pane is closed, the
      row is dimmed. When the agent waits for your answer, the row shows the
      number of open questions. It is always the first row of the sidebar.

  - **Apps** starts with all other panels that this deployment enables.
  - **System** starts with **Events** (only when the deployment enables the
    events panel) and **Health**.

  In each group, the rows are in your order. **+ Add panel** is always the
  last row of **Apps**. See :doc:`panels`.
- The footer: **Docs**, **Feedback**, **Sign out** and **☰ More**. **Sign
  out** shows only on a multi-user deployment. See
  :ref:`web-terminal-sign-out`.

When the window is short, only the group that holds the session tree
scrolls. The other groups and the footer always stay on the screen.

.. _web-terminal-sessions:

Sessions and artifacts
~~~~~~~~~~~~~~~~~~~~~~

The **Sessions** row lists your sessions, newest first. A session is named
from your first prompt ("naming…" until the name arrives); ``/clear`` starts a
new one. The naming model is told the facility's ``name`` and ``description``
from ``facility/identity.yaml`` (:doc:`/how-to/describe-your-facility`), and
nothing else about the domain. Under a session, its artifacts are grouped by day; **Artifacts by** ▸ **Kind**
sorts them into **Runs**, **Plots**, **Trends**, **Tables**, **Documents**,
**Dashboards**, **Images**, **Data**, plus any kind the deployment registers.
A script run is one row with a dot for **succeeded**, **failed** or **not
run** (none while it runs); its approval preview, code and outputs are its
parts. A run that was never run
opens on its proposed code. **More sessions** loads older ones.

- Click a session name to switch to it: its layout comes back as you left it
  (panels, tiles, sizes, the Agent pane, and each panel's page where the hub
  can read it), with the artifact last open there (its newest if none). An
  older session with no stored layout keeps the layout on screen. The sidebar
  stays as it is.
  Click the current session's name to fold or unfold it. Only the current
  session shows its artifacts; the others stay folded until you switch to them.
  ⌥-click (Alt+click) a session or **Sessions** to expand every session, or
  collapse them all if all are open. The session the agent works in has a
  breathing accent bar.
- A new session starts with only the Agent pane. All the other tiles close,
  and a panel in a window of its own closes with its window. The panels keep
  their sidebar rows, so you can open them again. The session that you leave
  keeps its layout. Each way to start a session does this: the **+** in the
  Agent pane header, **+ New session** in the switcher, the **+** of
  **Sessions**, and **New session** in a menu. ``/clear`` and **Restart
  terminal** do not close tiles.
- Hover a folded session to see its artifacts; click one to show it.
- Click an artifact to show it. This never changes the session.
- Drag an artifact into the work pane to open it in a tile of its own
  (`Tiles`_). The tile always shows that artifact. The details icon in its
  header names the session that made the artifact. When that is not the
  current session, the icon has the warning colour until you click **Got it**
  in the details card.
- The view button beside **+** changes how the session list shows. **Last
  activity** keeps the sessions of today, of the last 3, 7 or 30 days, or all
  of them. **Group by** puts the sessions under date headings or state
  headings; the days are days on the facility clock. **With artifacts only**
  hides the sessions that made no artifact. **Artifact counts** shows or
  hides the count on each row. The current session always shows. A dot on
  the button means that the list is not at its defaults, and **Reset to
  defaults** restores them. The browser remembers your choices.
- The title in the agent tile's header has its own ▾ switcher: your sessions
  with state, age and message count, and **+ New session**.
- While the agent is answering in chat, a switch from any of these asks
  first: **Cancel**, or **Stop & switch**.

Right-click a session to pin, rename, export or copy its ID, or delete a
past session with its artifacts; a run, here or its row in chat, to open its
result, approval preview or code; **Sessions** to start a session or to pick
**Artifacts by** **Activity** or **Kind**. An artifact also has **Open in new
session** (`Tiles`_). Runs and artifacts also have **Delete…**.

Pinned sessions (the pin button on a row) also show in the **Pinned** group
above **Sessions**; right-click its heading to rename or hide it. **Show pinned
sessions**, on the **Sessions** menu or on empty sidebar space, brings it back.

A reload, a new tab or another device resumes your last session and its
layout. So does the first login after ``osprey build``: the session is kept,
and its sidebar row and the Agent tile's header read **rebuilt** until the
agent's next turn in it. At that turn the agent is told once that the
deployment was rebuilt. The conversation still holds what was said under the
earlier build; start a new session to leave that behind. The session's
last-open artifact is shown in the Artifacts panel if that panel is docked,
otherwise revealed in the tree. The tree highlights only the
artifact the Artifacts panel shows. The command
palette finds your sessions and artifacts (by name, kind, or session name);
opening a result enters its session. The Artifacts panel has no sidebar row;
open it from the palette.

.. _web-terminal-sidebar-groups:

Arrange the groups
~~~~~~~~~~~~~~~~~~

You can rename the groups, add your own groups, and move rows between them.

To change a group, right-click its heading (or focus its name and press
Shift+F10). The menu has these items:

- **Rename…**. Type the new name and press Enter. Press Escape to keep the old
  name. A name can have up to 40 characters. An empty name keeps the old one.
- **New group below**. This adds an empty group below this group and opens
  its name for editing.
- **Move up** and **Move down**. These move the group in the sidebar.
- **Collapse group** or **Expand group**.
- **Delete group**. The rows of the group go back to **Apps**. It is
  disabled for **Apps** and **System**, but you can rename them.

Double-click a group's name to fold it down to its heading, and double-click
again to unfold it. **Sessions**, the first group, has no
heading and always stays first. To make it taller, drag the
faint line below it; double-click the line to go back to automatic height.

To move a row to a different group, do one of these:

- Right-click the row and pick **Move to** ▸ and the name of the group, or
  **New group…** to put the row in a new group below its current group.
  Then type the name of the new group.
- Drag the row into the other group. Release it where it must go.

You can move each row except **Sessions**. A group without rows shows "No
panels — move one here from a row's menu".

Your groups are kept in this browser, for your user only. They do not change
the sidebar of other users.

Hide the labels
~~~~~~~~~~~~~~~

To hide the labels, click the toggle at the top of the sidebar, or press ⌘\\
(Ctrl+\\ on other systems). The sidebar then shows only icons. Put the pointer
on an icon to see its name. In this state, a click on **Sessions** opens the
session tree next to the sidebar. To show the labels again, click the toggle
or press the same keys.

.. note::

   When a terminal has the focus, Ctrl+\\ goes to the terminal, not
   to the sidebar. In the terminal, Ctrl+\\ sends SIGQUIT to the running
   program. To hide or show the labels in this state, click the toggle.

You can also press Tab, also after a click inside a panel. Tab does not hide
or show the labels when the cursor is in a text field, in the message box, in
the terminal, in an open menu or dialog, or on a chat card that waits for your
answer. In those places, Tab does its usual work. Shift+Tab moves the focus back, as usual. To turn the Tab key off,
open **More** and clear **Tab shows or hides the sidebar**.

.. _web-terminal-pop-out:

Open a pane in a new window
~~~~~~~~~~~~~~~~~~~~~~~~~~~

To move a pane into a window of its own, click **Open in new window** in its
tile's header, or pick it from the **Tile** section of its **⋯** menu or from
a right-click on its sidebar row. The command palette has
**Open <panel> in new window**. This works for the Agent pane and for each
service panel. The tile leaves the workspace.

The window's bar is the tile's own bar, with **Reattach** at the top right.
The pane's sidebar row shows the reattach icon: a click on the row brings the
window to the front, a click on the icon reattaches the pane. Reattach puts
the pane back where it was. With no room for it, the pane stays in its window
and the terminal shows *No room to reattach <panel>.*

Closing the window closes the pane. Reloading the window (Cmd+R) keeps the
pane in it. After you reload the terminal, the windows are closed and their
panes are back in place. In the window, ⌘⇧L (Ctrl+Shift+L) switches between
light and dark. The terminal's other keyboard shortcuts do not work there.

.. note::

   If the browser blocks pop-ups for this site, the terminal shows
   *Pop-ups are blocked for this site.* and the tile stays. Allow pop-ups for
   the site in the browser, then try again.

   A panel that runs at an opaque origin (a page the agent wrote) cannot open
   in a new window. Its **Open in new window** button and row are disabled.

The More menu
~~~~~~~~~~~~~

**☰ More**, or a right-click on the sidebar footer, shows your user name and
role at the top. It holds the theme
(see :doc:`theming`), **Settings**, the tour and the **Activity log**
(see :ref:`agent-record-read-a-session`).

⌘⇧L (Ctrl+Shift+L on other systems) switches between light and dark. So does
a right-click where the terminal has no other menu.

.. _web-terminal-sign-out:

Sign out
~~~~~~~~

On a multi-user deployment, the sidebar footer has a **Sign out** row above
**☰ More**. To sign out:

1. Click **Sign out**. You can also click the OSPREY mark at the top of the
   sidebar, or pick **Log out** in the command palette.
2. Read the dialog. It asks *Sign out of OSPREY?* and tells you that your
   terminal and agent sessions end, and that the agent stops what it does.
3. Click **Sign out** to sign out. Click **Cancel** or press Escape to stay.

When you sign out, the browser goes to the landing page of the deployment. A
deployment for one user has no **Sign out** row, and the OSPREY mark goes to
the start page.

Where your preferences live
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The browser remembers the theme, the sidebar
labels, the open lists in the sidebar, the sidebar groups, and the panel
layout. A different browser or a different machine starts from the defaults
of the deployment. For the arrangements earlier releases saved, see
:ref:`Upgrading from earlier releases <web-terminal-upgrading>`.

.. _personal-login:

A user's own Claude subscription
--------------------------------

By default every terminal authenticates with the deployment's provider
(``claude_code.provider``), one gateway and one key. Some sites let a
colleague use their own Claude subscription inside the terminal, but forbid
the deployment to hold that person's credential. The route that satisfies
both is the interactive ``/login`` inside the user's own terminal. Its
credential stays in that terminal's config volume.

.. code-block:: yaml

   config:
     claude_code.allow_personal_login: true   # default false

With the key on, a terminal that holds a completed ``/login`` is launched
with the deployment provider withheld: no auth token, base URL or model
variables, and no translation proxy. Claude Code's own credential precedence
then falls through to the subscription.

The decision is made per terminal container at launch, by the presence of the
credential file under that user's ``CLAUDE_CONFIG_DIR``. The file is never
read. A login survives a container restart, because the config volume does.

A terminal without a login routes to the deployment provider exactly as
before, and shows a dismissable card saying ``/login`` is on offer. With the
key off, nothing changes.

.. note::

   The ``/login`` flow inside a terminal container is untested: the first
   site that enables the key does that trial. In a headless container the CLI
   should fall back to its paste-a-code path, which the terminal can carry.

Two consequences follow:

- A login-routed session bypasses the gateway, so it leaves no row in the
  deployment's spend ledger. That is the point.
- ``osprey health`` can no longer treat a failed probe of the agent provider
  as the whole deployment down. With the key on, it stays a warning, naming
  the dispatch worker and the terminals without a login as the ones affected.

The dispatch worker and every other headless path keep the deployment
provider unconditionally.

A login covers the agent only. A few features send their own model request,
outside the agent, and authenticate with the provider's API key and nothing
else:

- session naming, which otherwise leaves a session its first-prompt title;
- logbook compose in the artifact gallery;
- the in-context channel finder (:doc:`/how-to/use-channel-finder`);
- the ARIEL semantic processor and image captions, when enabled;
- the model chat check of ``osprey health --full``.

This holds for any deployment that runs without a provider key, with or
without ``allow_personal_login``. ``osprey validate``, ``osprey build`` and
``osprey web`` each name the enabled features whose key is missing, as
warnings that do not change the exit status. A line reads
``session naming needs ANTHROPIC_API_KEY (not set): sessions keep their
first-prompt title``. ``osprey validate`` reads the profile and not a build,
so it misses a channel finder the profile takes from its preset;
``osprey build`` reports it.

Add the key to the deployment's ``.env`` to use them. A feature whose
provider needs no key, such as a local Ollama server, is not listed.

Documentation and feedback settings
-----------------------------------

Five ``web`` keys aim the sidebar's **Docs** link and **Feedback** button
— including the issue trackers the dialog offers — and bound the feedback
store. The table, the shipped defaults, and what a blank value means are in
:ref:`config-web`.

.. dropdown:: Under the hood
   :icon: gear

   .. tab-set::

      .. tab-item:: Settings

         Two sections in ``config.yml`` are easy to confuse. ``web_terminal:``
         is the terminal **process** — which shell to launch, which directory to
         watch for live files, how many background conversations to keep alive —
         and command-line flags override those for a single run. ``web:`` is the
         browser **UI** the process renders, including the deployment name and
         the bounds on the operator-chat pool; those keys are catalogued in
         :ref:`config-web`.

         One key sits outside both, in the multi-user ``modules.web_terminals``
         block: ``modules.web_terminals.auth.session_lifetime`` sets how long a
         login cookie stays valid, in whole seconds, and defaults to ``43200``
         (12 hours). It is the only key ``osprey web`` reads from that block.

      .. tab-item:: Companion servers

         The panels are powered by small companion servers OSPREY launches for
         you — an artifact gallery always, and a domain server for each enabled
         panel. You normally never touch them.

      .. tab-item:: For developers

         Every feature above is backed by a REST and WebSocket API. The endpoints
         are discoverable directly in the source
         (``src/osprey/interfaces/web_terminal/``); a coding agent working in the
         codebase can wire against them without a hand-maintained list here.

.. _web-terminal-upgrading:

.. dropdown:: Upgrading from earlier releases
   :icon: history

   **Deployments built before the chat–terminal wait.** The wait needs the
   ``turn-state`` hook, which tells the web terminal when a turn starts and
   ends. A deployment scaffolded earlier does not have it: add
   ``turn-state`` to the profile's ``hooks:`` list and run ``osprey build``.

   Without it, switching away from a terminal that might be working never
   waits. It says *The agent may still be working.* and offers only
   **Stop and switch now**. A terminal that was idle all along can still
   take the full five seconds to hand over.

   **The header and status bar.** Earlier releases had a header and a status
   bar that you could arrange. The terminal does not show them, and it does
   not read the bar arrangements that those releases saved.

.. seealso::

   :doc:`theming`
      Choose or design the theme every OSPREY interface uses.

   :doc:`panels`
      Add your own tools as side panels.

   :doc:`send-feedback`
      The feedback dialog these settings configure, and the ``osprey feedback``
      verbs that read the results back.

   :ref:`config-web`
      Every ``web`` key, with its default and what a blank value means.
