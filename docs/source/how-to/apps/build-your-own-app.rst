.. _how-to-apps-build:

==================
Build Your Own App
==================

This page takes an app from nothing to running on your deployment. It starts
from the scaffold ``osprey app new`` writes — a working app whose panel shows
one channel and whose agent tools read it and set it behind an approval — and
then goes through each part you will change to make it your own. The example
app is called ``corrector-trim`` and shows and sets one horizontal corrector's
current; use any name of lower-case letters, digits and dashes.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - The six commands from ``osprey app new`` to a panel in the sidebar
   - What each file of the scaffold does and where your code goes
   - How the manifest's ``approval`` entry turns a tool into a write the
     operator approves
   - Which logins show the app, and which may write with it
   - How to give the agent a skill, and the same reach as the operator
   - How an app carries a subagent, and which parts an app can leave out

   **Prerequisites:** a deployment repository made with ``osprey init``
   (:doc:`/how-to/build-profiles`) that builds and starts; Node and npm on the
   machine where you run ``osprey app check``, for the panel's JavaScript
   checks and tests. Read :doc:`index` first for what the parts of an app are.

Make it run
===========

1. Make it
----------

.. code-block:: bash

   osprey app new corrector-trim

This copies the scaffold into ``apps/corrector-trim/``, rewrites every name in
it (``scaffold-app`` to ``corrector-trim``, the Python package to
``corrector_trim``), and lists the app in ``profile.yml``:

.. code-block:: yaml

   apps:
     corrector-trim: {}

Listing an app is what turns it on; delete the entry to turn it off while the
directory stays. The command also adds ``/apps/*/panel/vendor/`` to
``.gitignore``, for files a build fetches into a panel (`Manifest keys`_,
``vendor``).

2. Point it at a channel
------------------------

The scaffold names no channel of its own — which channel to show is the
deployment's choice. Until ``profile.yml`` gives it one, the panel says so and
a write is refused. The ``config:`` block under the app's entry is free-form;
the build writes it to a file the backend reads at start:

.. code-block:: yaml

   apps:
     corrector-trim:
       config:
         channel: SR:MAG:HCM:01:CURRENT:SP

In the example facility that is the current setpoint of horizontal corrector
01, in amperes, with a range of ±10 A and a readback pair the connector
compares it against. Any key you put there reaches your backend the same way, so a facility-specific
setting — a device list, a tolerance, a model name — goes here rather than into
the code.

3. Check it
-----------

.. code-block:: bash

   osprey app check

This runs what ``osprey build`` checks of every listed app — the contract
number, the manifest, each login's selection, ports, pinned versions, the
import rules over its Python — and then its panel: the panel rules, ESLint
over ``panel/`` and its JavaScript tests under ``tests/``. It builds nothing
and prints every violation with the app and the field it is in. The scaffold
passes as copied.
The first run installs a pinned JavaScript toolchain into your user cache,
which needs ``npm`` and network access once.

An app an installed package ships (:doc:`index`) is checked the same way, and
its violations name the distribution (``<dist>:<module path>/<file>``).

4. Build and start
------------------

.. code-block:: bash

   osprey build
   osprey up -d

``osprey build`` builds the app's Python package into a wheel, renders its
container, assigns its port, writes its config file and adds the panel and
the tool server to every login that shows the app. ``osprey up`` builds the
project image with the wheel installed and starts the container with the rest
of the stack. ``osprey health`` lists it beside the other services.

5. Open it
----------

Open a terminal and look at the sidebar: under **Apps** there is a
**Scaffold** row — the label is ``panel.label`` in ``app.yml``, which
``osprey app new`` leaves for you to change to *Corrector trim*. Click it: the
panel shows the channel's name, its readback and the control target the
readback came from — the one on your :ref:`control-target chip
<web-terminal-session-posture>`. Switch the chip to another target and the
panel follows at its next refresh.

Then ask the agent: *what is corrector HCM01 set to?* It calls
``mcp__corrector-trim__read_channel`` and answers from the same backend. Ask
it to *set the corrector-trim channel to 0.5 A*:

- with the write switch for that target *off*, the call is refused and the agent
  says to arm the switch from the chip;
- at *asked*, an approval card appears in the chat: the app, the tool, the
  machine, and the line *Set SR:MAG:HCM:01:CURRENT:SP to 0.5, now 0.32* —
  the scaffold's prompt, filled from the call and from the backend's state.
  Approve it and the backend writes through the connector;
- at *allowed*, the write runs without a card.

Try the same on a read-only login (``bob`` in the ``demo``
preset): the panel shows the readback, and the agent's write tool is denied.

6. Make it yours
----------------

From here the app is ordinary code. The sections below go through the parts
in the order you will touch them: the manifest, the backend, the tool server,
the panel and its tests, then writes, logins, skills and subagents. Run
``osprey app check`` as you go and ``osprey build && osprey up -d`` to see a change in the
terminal.

The manifest
============

``app.yml`` is the one file OSPREY reads about your app. The scaffold's, as
copied:

.. literalinclude:: ../../../../src/osprey/apps/scaffold-app/app.yml
   :language: yaml

``contract`` is the version of the application contract the app is written
for — the manifest keys, SDK names and panel rules it relies on. OSPREY
refuses an app whose number differs from its own, so an app a change would
break stops at the build (:doc:`/reference/contracts/app-contract`).

The first three blocks describe one part each:

``containers``
   The backend. ``runtime: osprey`` runs the app's Python package on the
   deployment's own image, where OSPREY and its dependencies are already
   installed; ``command`` is what it runs. ``drives_target: true`` gives the
   container the connection to the control system — without it the container
   cannot reach the machine. ``health`` is the route the terminal polls to
   light the sidebar row. ``state`` names a directory that survives restarts,
   for files the app keeps (saved plans or tables, for instance).

``panel``
   The sidebar entry: its ``label``, the container that serves it, and
   ``agent_routes``, the backend routes the agent's tools may call. A route
   with ``GET`` reads; any other method is a write route, and the terminal
   hands write routes to the agent only on a login that arms the app.
   ``launch_token: true`` makes the write route demand a token the terminal
   adds on an armed login only, so nothing else inside the stack can call it.

``tools``
   The tool server: the Python module to run beside the agent, the tools that
   only read, and the tools that write under ``approval``. ``errors`` are the
   two sentences the agent sees when the backend does not answer or refuses.

Each block is optional, and so are ``skills`` and ``agents``; an ``app.yml``
with none of the five is refused. Without ``panel`` the app has no sidebar
row. Without ``containers`` it has no backend: a ``panel`` is refused, and so
is a write tool (an ``approval`` entry) on a login whose tier writes, since it
needs a container with ``drives_target: true``; a ``config:`` block under the
app's entry is refused too, since only a backend reads it. The tool server only
reads or computes and keeps nothing between calls. Anything that holds state is
a backend.

Every key is listed under `Manifest keys`_. Unknown keys are refused, and a
key that belongs to the container's compose file (``volumes``, ``ports``,
``depends_on``) is refused with the place it lives instead.

The backend
===========

``corrector_trim/server.py`` is a FastAPI service. Four routes matter:

- ``GET /`` serves ``panel/index.html``; the panel's other files are served
  from ``static/`` by ``configure_app``;
- ``GET /health`` answers the terminal's poll;
- ``GET /api/state`` is what the panel and the read tool show: the channel,
  the readback and the machine it came from;
- ``POST /api/write`` performs the write.

Two things the backend does on every request are worth seeing in the source,
because your own routes will do the same:

**It answers for the login that asked.** The terminal passes the login's name
to the backend; ``owner_from_header`` reads it and ``owner_target`` turns it
into that login's control target, the one its chip points at. The backend
never chooses a target itself, and the same route answers two operators from
two targets when their chips differ. Two Channel Access targets are the
exception: a process has one Channel Access context, so ``build_connector``
refuses a second until the backend restarts. A backend that must serve both at
once takes its connectors from a ``ConnectorHostPool``, which runs each
target's connector in a process of its own.

**It writes through the connector, under that login.** ``build_connector``
asks OSPREY for a connector to the target; ``bind_owner`` names whose write it
is; ``write_channel_checked`` is the write. The connector asks the write
verdict (tier, switch, session), applies the limits and records the write —
your code does none of that. A refusal arrives as ``ChannelWriteBlockedError``
and the backend passes its sentence on.

A backend connects once and then answers for every login, so it has no one
login's write switch to ask when it connects. Where a target states a read gateway
and a write gateway, its connector takes the write gateway when the
deployment's tier allows writes to that target, and the read gateway
otherwise. The choice allows no write: each one is still decided for the login
it is made under, and a write under no login is refused.

A route that must tell the agent from the operator calls
``caller_kind(request.headers)``, which answers ``agent`` or ``panel``. The
terminal sets that header itself and drops any ``X-Osprey-Caller`` a request
arrives with. ``caller_kind`` trusts it only beside the launch token the
terminal adds (``launch_token: true``, on a login that arms the app) and
raises ``ValueError`` without it.

The scaffold adds one check of its own, and it is the pattern for every
write you add: the write request carries the readback the operator saw on the
card (``readback``), and the backend re-reads the channel and refuses when the
value has moved. The approval was for a write *over* a known state; a state
that changed since is a new decision.

Reading the machine is ``read_channel`` on the connector. For more than one
channel, ``read_multiple_channels``. The facility description — which elements
exist, their channels, a model's response to its correctors — comes from the SDK
(``facility_file``, ``read_facts``, ``model_response_matrix``), so the app
carries no facility knowledge of its own and moves to another facility with the
deployment. The Bluesky bridges the
deployment runs for a target come from ``bridges_for_target(target)``: lane
name to bridge URL, empty when none. A backend container that drives a target
is handed each lane's address inside the deployment's network, so the URLs
answer from the container as they do from the host.

A backend that writes its own audit records files them under
``audit_surface()``: the app's name, which its tool server's records already
carry.

.. _how-to-apps-corpora:

Read a document corpus
----------------------

A backend that shows or searches a set of documents --- procedures, meeting
notes, a manual --- reads them from a corpus the deployment already indexes
(:ref:`qmd-add-a-corpus`). The container lists the corpora it reads:

.. code-block:: yaml
   :caption: apps/procedures/app.yml

   containers:
     procedures:
       runtime: osprey
       corpora: [procedures]

and the profile declares each one with its ``source``, the host directory
holding the documents:

.. code-block:: yaml
   :caption: profile.yml

   config:
     services:
       qmd:
         corpora:
           - name: procedures
             source: ./procedures

``corpus(name)`` then gives the backend both halves:

.. code-block:: python

   from osprey.apps.sdk import CorpusUnavailable, corpus

   procedures = corpus("procedures")
   text = (procedures.path / "vacuum" / "bakeout.md").read_text()
   try:
       hits = procedures.search("bakeout temperature", limit=5)
   except CorpusUnavailable:
       hits = []  # the page still lists and opens documents

``path`` is the corpus's source directory, mounted read-only. ``search``
returns ranked hits, each with ``path`` (relative to the corpus's ``path``),
``title``, ``score``, ``line`` and ``snippet``; the score orders one result
list and means nothing across queries. The hits are ranked by keyword and
vector match, without the sidecar's LLM reranker, so a search box answers at
once on a host with no GPU. ``search`` raises ``CorpusUnavailable``
while the sidecar is down or still building its first index, which on a large
corpus takes a while and does not hold the app's container back; reading
``path`` works throughout.

``osprey validate``, ``osprey app check`` and ``osprey build`` refuse a name
the profile does not declare, and one declared without a ``source`` (a
``prebuilt`` index has no documents to read). The built-in ``okf`` and
``ariel`` corpora are not declared there and cannot be listed. An ``image:``
container binds the directory in its own compose file instead. Only the
backend is handed a corpus: a tool server asks the backend for it.

The tool server
===============

``corrector_trim/tools.py`` runs beside the agent as an MCP server. ``register``
adds one function per tool; the function's docstring is the tool description
the agent reads, so write it for the agent: what the tool does, what each
argument means, what it answers. ``serve_tools(register)`` serves them; an
app that holds something for the server's lifetime (a session, say) passes
``on_shutdown=``, which runs once when the server stops, returned or raised.

A tool does not import the backend. It calls the backend's routes through the
terminal (``_panel_call``), at ``/panel/<app>/<route>``, with the headers
``agent_panel_headers`` provides — so the call carries the login's name and
reaches only the routes ``agent_routes`` declares. The terminal is the one door
to the backend for the panel and the agent alike.

A write tool starts with ``check_approved_call``. It runs the write chain for
this one call on the tool's side — is the tool offered on this login, does the
write verdict allow it, is there an approval record for exactly these
arguments, is the approved machine still the session's — and returns the state
values the approval bound (``approved_readback`` for the scaffold). The tool
sends those to the backend, never what the agent typed. The ``approved_*``
arguments in the tool's signature exist for the approval hook to fill in; the
agent leaves them unset, and a value it sends is replaced.

``make_error`` and ``ApprovalRefused`` are how a tool reports: an unreachable
backend becomes the manifest's ``errors.unreachable`` sentence, a refusal the
``errors.refused`` one, each with the detail appended.

The panel
=========

``panel/index.html`` is a plain page. It loads the terminal's
``/design-system/`` ``tokens.css``, ``base.css`` and ``primitives.css`` first,
so it follows the theme, and then its own ``static/panel.css``. Buttons,
toggles, chips and cards use the ``osprey-*`` classes from ``primitives.css``;
``panel.css`` holds only what is the app's own. ``panel/panel.js`` fetches
``api/state`` every two seconds and writes the fields into the page. Addresses are relative
(``api/state``, not ``/api/state``) because the page is served under the
terminal's ``/panel/<id>/`` prefix.

The scaffold's panel only shows; the write is the agent's tool. A panel that
writes — an *Apply…* button — posts to a write route the same way the tool
does, and the terminal refuses the request on a login that does not arm the
app, before it reaches the backend. Show that state rather than hiding the
control: have the backend's state say whether writes are on, and the panel
say *Writes are off*.

The page says when it can be driven, which a browser test or a recording
waits for: ``index.html`` carries ``<html data-page-ready="pending">`` and
loads ``/design-system/js/page-ready.js`` by its own tag before ``panel.js``,
and ``panel.js`` imports ``markPageReady`` from it and calls it once the first
refresh has drawn, error or not. ``osprey app check`` refuses a panel that
lacks any of the three, or that loads a module of its own ``async``. The wait
ends at ``true`` or ``failed``; ``failed`` means the page cannot be driven.
The same call ends the loading bar the terminal draws on the panel's tile
from the moment the tile opens: ``page-ready.js`` tells the terminal, and the
panel does nothing more for it.

Inside the panel, loading has one look as well, and the template shows it.
While ``panel.js`` waits for its first state it calls
``renderState(pane, { loading: true, message: 'Loading' })`` from
``/design-system/js/panel-state.js``, which draws the same mark and bar as the
tile. A refresh of a value that is on view shows nothing and keeps the value.
Do not draw a spinner of your own; the rule is in *Loading inside a panel* of
the Web Terminal's panel guide.

``tests/panel.test.js`` is a Vitest test of the page's functions in a DOM;
``osprey app check`` runs it. A JavaScript library the panel needs is not
committed: list it under ``vendor`` with its exact version and SHA-256, and the
build fetches it to the path you name — ``panel/vendor/…``, which
``.gitignore`` already covers. The path carries the version, because the
browser caches a vendor file for good: in the file name
(``panel/vendor/uplot-1.6.30.min.js``), or in a directory when the library
loads its other files by fixed names
(``panel/vendor/pdfjs-6.5.438/wasm/jbig2.wasm``).

.. _how-to-apps-writes:

Writes and approvals
====================

A tool under ``tools.approval`` is a write tool. The build lists it in the
tool server's ``writes:``, so every call is judged as a write, in this order:

1. **The tier** — the login's ``control_system.writes``. ``never`` denies the
   tool outright; ``asked`` and ``allowed`` arm the app on that login
   (:doc:`/how-to/web-terminal/multi-user/tiers`).
2. **The write switch** — the operator's position for the session's machine,
   set from the :ref:`control-target chip <web-terminal-session-posture>`.
   *Off* refuses; *asked* shows the approval card and waits for a person;
   *allowed* runs without asking.
3. **The approval entry** — what the card shows and what the call is held to:

   ``prompt``
      The card's text. ``{{ input.<arg> }}`` is a call argument;
      ``{{ state.<key> }}`` a value of the backend's state, fetched from
      ``state_path`` when the card is built. The card also always carries the
      app, the tool, the machine and the switch position. Those take two rows,
      and a terminal shows only the first ten, so open with what the person
      decides on. Each line of the prompt is shown behind a ``>``, and one too
      long for a row goes on behind ``> ↳``. A letter outside the scripts named
      under :ref:`approval prompts <control-target-in-prompts>` is shown by its
      code point, and so is the invisible selector that colours a symbol: write
      ``⚠`` without it. An argument that is a list or a mapping is listed under the
      text (:ref:`how-to-apps-prompt-lists`).
   ``state_path``
      The backend route whose answer is ``state``. The scaffold uses its
      state route. An app that prepares a write in steps is better served by a
      route made for the card, one that answers only while there is something
      ready to write.
   ``display_lines_key``
      A key of that state holding lines to show under the prompt — one per
      channel for a write of several setpoints — so the operator sees every
      setpoint the write will make. The list is never cut: the card shows up to
      500 lines of up to 200 characters each, counted once ``&``, ``<`` and
      quotes are escaped. Over either limit it shows none of them, and a
      ``LIST NOT SHOWN`` row ahead of your text says why; the person can still
      approve. This is the one way to show a list of the state: a
      ``{{ state.<key> }}`` placeholder takes a single value.
   ``bind.state_fields``
      Values of the state copied into the call as ``approved_*`` fields: the
      readback the person saw, the plan id, a digest of the setpoints. The
      tool sends these to the backend, and the backend refuses when they no
      longer match what it holds. A key may be a dotted path into nested
      state (``step.digest``); one that names nothing leaves its field
      unbound.
   ``bind.input_digests``
      A digest over named call arguments, so the arguments the agent sends
      after approval must be the ones that were approved. An app recomputes
      a digest only through the SDK's ``canonical_json`` and
      ``input_digest``, the recipe the check itself uses.
   ``require``
      The ``approved_*`` fields a call must carry (``all_of``, or exactly one
      of each ``one_of`` group). A ``one_of`` group holds readback
      (``bind.state_fields``) names only, never a digest. A call that cannot
      be bound is refused, not asked.

4. **The connector** judges the write once more and records it.

Under *allowed* the same binding happens with no person asked: the card's
content is stamped by the switch, and the tool and backend check it the same
way. The approver on the record is ``human``, ``write_switch`` or
``dispatch_policy``.

The approval hook reads the entry from the render and never runs app code;
the tool server re-checks with ``check_approved_call``; the backend checks the
bound values against its state. Three checks, one declaration.

**A yes to a prompt not shown whole.** A person can approve without having seen
everything. What ``check_approved_call`` returns says so in ``ask_state``:

- ``complete``: the prompt was shown whole.
- ``warned``: the display lines were left out; a value over 500 characters, the
  app's or the tool's name or the gateway address was cut; or the person was
  asked in a terminal and the prompt was longer than a terminal 140 columns wide
  shows. Such a prompt says that it is long and sends the person to the web chat,
  which shows all of it.
- ``None``: OSPREY cannot say that a person was asked, as at *allowed* or in a
  dispatch job.

OSPREY does not know how wide the person's terminal is. In one narrower than 140
columns the end of a prompt can be out of view although the state is ``complete``.

A ``warned`` call still runs. Refuse it in the tool when the write needs a
person who read the whole list:

.. code-block:: python

   if bound.ask_state == "warned":
       raise ApprovalRefused(
           "prompt_not_whole",
           "Not written: the prompt did not show every setpoint. Ask again in "
           "the web chat, or write fewer at once.",
       )

Give the app and its tools short names that together take at most 38 characters.
Longer ones can be cut on the card, and then every yes is ``warned``.

**Dispatch jobs.** An agent run the event dispatcher starts has nobody to show
a card to. A write tool that binds the backend's state never runs in such a
job, a ``confirm`` tool never does, and ``deny_in_jobs: true`` under ``tools``
keeps a job from running any of the app's tools. Set it where every use of the app is an operator's decision.

.. _how-to-apps-prompt-lists:

Lists and mappings in the prompt
--------------------------------

Name the argument in the prompt as any other. This is a tool that writes a set
of recorded values back:

.. code-block:: yaml

   prompt: >-
     Put these values back on {{ state.target }}: {{ input.values }}.
     Leave out: {{ input.skip | default("nothing") }}.
   bind:
     input_digests:
       - {field: approved_values, over: [values, skip]}
   require:
     all_of: [approved_target, approved_values]

The text says where the list is, and every entry follows under it, one per
line:

.. code-block:: text

   Put these values back on va: (input.values, listed below). Leave out: nothing.
   input.values (2):
     - name: QF1, before: 1.25
     - name: "QF 2", before: null

- **What can be listed.** A list of single values, a mapping of single values,
  or a list of such mappings. Text other than a plain name is quoted, so a
  value cannot pass for another field. An empty argument reads *(empty list)*
  or *(empty mapping)*.
- **All of it or nothing.** An argument nested deeper, more than 200 entries on
  one card or more than 12,000 characters of them refuse the call before
  anyone is asked, and the refusal names the argument. This holds at *allowed*
  too. Have the tool take a larger write in parts.
- **null.** An argument that may be ``null`` needs a ``default("..")``; without
  one the call is refused. An argument under ``over`` must be in the call even
  when it is ``null``.

.. warning::

   Showing an argument does not bind it. Name every argument the prompt shows
   under ``bind.input_digests``, or the tool does not check that it runs with
   the values on the card.

.. _how-to-apps-confirm:

Actions outside the control system
==================================

Some tools change something that is not the machine: they open a merge request
for a screen a colleague drafted, file a ticket, send a report. Such a tool
writes no channel, so the write tier and the write switch say nothing about it.
A ``read`` tool would run it with no question asked. Declare it under
``tools.confirm``:

.. code-block:: yaml

   # app.yml
   panel:
     container: backend
     agent_routes:
       - [GET, /api/status]
   tools:
     module: share_screen.tools
     read: [share_status]
     confirm:
       - tool: propose_screen
         prompt: "Propose the draft {{ input.draft_id }} as a merge request: {{ input.title }}"
         route: [POST, /api/proposals]
         bind:
           input_digests:
             - field: approved_request
               over: [draft_id, title]

Every call of a confirm tool is put to the person at the terminal:

- **On every login.** A read-only login and a shared login ask the same
  question as an armed one. The login's ``control_system.writes`` tier, the
  write switch and the ``approval`` policy are not read, and none of them can
  turn the question off.
- **Only a person answers.** A dispatch job never runs the tool, and neither
  does a session whose permission mode shows no prompt; each is refused with a
  sentence saying so. The write switch's *allowed* position does not answer
  for it either. Where the approval hook itself fails, the call is refused.
- **Recorded.** The question and its answer go to the agent record as an
  approval does, with ``approver: human``.

``prompt``
   The card's text, over the call's arguments (``{{ input.<arg> }}``), a list
   or a mapping among them listed as for a write tool. There
   is no ``state``: the card is built from what the agent sent. It always
   carries the app, the tool and the words *Acts outside the control system*.
``route``
   The one write route of the panel's backend the tool calls. The agent
   reaches it on every login that shows the app, with no launch token, and the
   operator's browser does not on a login that does not arm the app. Leave
   the route out of ``agent_routes``: a route is either a confirm tool's or
   opened by the write tier.
``bind.input_digests``
   Digests over named call arguments, as for a write tool. Every digest
   listed is required, so the arguments the tool runs with are the ones the
   person was shown. Bind every argument that decides what the action does.

The tool starts with ``check_approved_call``, as a write tool does. For a
confirm tool it checks that the login offers the tool and that a person
confirmed this call with these arguments, and refuses otherwise; the returned
state has no ``approved_target``, and its ``ask_state`` reads as for a write tool.

.. code-block:: python

   @server.tool()
   async def propose_screen(
       draft_id: str, title: str, approved_request: str = ""
   ) -> dict[str, Any]:
       """Propose one of your CANOPY drafts as a merge request."""
       check_approved_call("propose_screen", {"draft_id": draft_id, "title": title})
       try:
           draft = read_canopy_draft(draft_id)
       except CanopyDraftUnavailable as unavailable:
           raise ApprovalRefused(unavailable.reason, unavailable.message) from unavailable
       return await _panel_call("POST", "/api/proposals", json=_proposal(draft, title))

``approved_request`` is in the signature for the approval hook to fill in, as
a write tool's ``approved_*`` arguments are.

The card is the tool's guard, not the route's. The backend receives the call
from the agent with the login's name on it (`The backend`_) and decides what
that login may ask for. Keep whatever the action needs to act elsewhere (a
token for the other service) in the container: name it under the container's
``env``, and have the deployment list it under ``env.required`` in
``profile.yml`` so that ``osprey up`` refuses to start without it. A name under
``env`` reaches that container and nothing else, not the terminal, the tool
server or the agent.

Read a CANOPY draft
-------------------

A person building a screen by chat has it in their login's draft store until
it is proposed. ``read_canopy_draft(draft_id)`` reads one draft for a tool
server: the screen document and each image it names, byte for byte, as a
``CanopyDraft`` (``screen``, ``images`` and ``missing`` by path in the store).
The tool hands those to its backend; no container is given a login's store.

The function takes an id, never a path, and reads nothing outside the store:
an image path that leaves it, a symbolic link and an SVG are refused, the
screen and each image are held to 5 MiB, and a draft to 256 files and 32 MiB.
On a login that does not show CANOPY it raises ``CanopyDraftUnavailable`` with
the reason ``canopy_not_shown``; the other reasons are ``bad_draft_id``,
``draft_not_found``, ``draft_unreadable``, ``draft_too_large`` and
``image_refused``. A shared login has one store, shared by everyone on it.

A section in the Screens tab
----------------------------

Some apps have only a short list to show, such as the notes of a shift or the
screens of one subsystem. Such an app does not need a tab of its own: it can
add a section to the sidebar of the Screens tab. Declare each section under
``panel.screens_sections`` and serve its content from the backend:

.. code-block:: yaml
   :caption: apps/shift-notes/app.yml

   panel:
     label: Shift notes
     container: shift-notes
     door_only: true                 # no tab; the section is the app's surface
     screens_sections:
       - id: shift-notes             # lower-case letters, digits, hyphens; at most 32
         label: Shift notes          # the section's heading, at most 40 characters
         path: /sections/open        # a GET route of the backend

The viewer fetches the route through the terminal, at
``/panel/<panel id><path>`` under the terminal's own address and with the
person's sign-in. It draws what the route returns:

.. code-block:: json

   {
     "items": [
       {"label": "Injection tuned", "detail": "alice · 2026-03-02",
        "href": "https://notes.example.org/shift/7"}
     ],
     "note": "1 open note"
   }

Each item needs a ``label`` of up to 200 characters. The other keys are
optional:

- ``detail`` is a second line under the label.
- ``href`` is an ``http(s)`` address that opens in a new tab.
- ``screen`` is the id of a screen to open in the viewer.
- ``note``, beside ``items``, is one line under the section's heading.

The viewer draws at most 200 items and renders every string as text. When
there is nothing to show, or the source behind the list is down, answer
``200`` with an empty list and a ``note`` that says so. The section sits in
another tab's sidebar, and an error there would be out of proportion.

A few rules apply:

- A ``path`` consists of plain segments (letters, digits, ``.``, ``_``, ``~``,
  ``-``) and has no query.
- A section id belongs to one app per deployment. The build refuses a second
  app that declares the same id.
- A login gets the section if it shows the app and has the Screens tab. On a
  login without the Screens tab the section is left out and the build does not
  complain, because the app's tools still work there.
- Sections need a CANOPY that reads ``CANOPY_HOST_SECTIONS_FILE``. An older
  CANOPY shows none.

Instead of drawing a section of its own, an entry can add information to the
viewer's *Drafts* section, which has one row per draft in the login's draft
store. Set ``annotates: drafts`` for this. The viewer then draws no section
for the entry and shows what the route returns on the rows of the drafts it
names. The bundled ``panel-builder`` app marks drafts that are in review this
way:

.. code-block:: yaml
   :caption: apps/panel-builder/app.yml

   panel:
     label: Panel Builder
     container: panel-builder
     door_only: true
     screens_sections:
       - id: panel-builder
         label: Panel Builder        # names the entry in messages; not drawn
         path: /sections/drafts
         annotates: drafts           # the only value

.. code-block:: json

   {
     "items": [
       {"screen": "drafts/beam-status", "state": "In review",
        "detail": "Panels › diagnostics",
        "href": "https://forge.example.org/group/project/-/merge_requests/41",
        "hrefLabel": "Open request !41",
        "summary": "Proposed by alice for Panels › diagnostics. It joins the library when a maintainer merges the request."}
     ],
     "draftSummary": "Ask the agent to propose it when it is ready for the library."
   }

Here ``screen`` names the draft's row as ``drafts/<draft id>``. The viewer
skips an item whose draft is not in the store. The other keys are:

- ``state``: the short status on the row.
- ``detail``: a second line.
- ``href`` and ``hrefLabel``: a link that opens in a new tab.
- ``summary``: the sentence shown for that draft.
- ``draftSummary``, beside ``items``: the sentence shown for every draft that
  no item names.

The viewer fetches the route with the person's sign-in. Return only what
concerns the draft store of the terminal that calls, because two stores can
each hold a draft with the same id. ``id``, ``label`` and ``path`` follow the
rules above.

.. _how-to-apps-logins:

Logins
======

``profile.yml`` says which apps the deployment runs and, in each app's
``shown`` line, who sees it. Each login's tier says whether it may write with
the apps it shows.

.. code-block:: yaml

   # profile.yml
   apps:
     corrector-trim:
       shown: [host, tier:readwrite, alice]

The host, every readwrite card and alice's card show the app; no other card
does. A line names any of:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Member
     - Selects
   * - ``host``
     - The host render, ``build/``: the deployment's own profile, with no
       login. A deployment without web terminals has only this render.
   * - ``roster``
     - Every person card. Never the host, never a shared login.
   * - ``tier:<tier>``
     - Every person card the build gives that tier: its ``tier:``, its
       ``role:``'s tier, or ``default_tier``.
   * - a card name
     - That card: a person on the roster or a shared login. A shared login is
       selected only by its name.
   * - ``user:<id>``
     - The person card whose identity is ``<id>``.

With no ``shown`` line the app is shown on the host and on every login whose
file says ``lists: add`` (the default), and hidden under ``lists: own``. A
written line is the whole list: without ``host`` the app is off the host
render, and ``shown: []`` shows it to nobody. A login file carries no
``apps:``; ``osprey upgrade`` moves an older one onto the app's line and lists
what is left to move by hand (:ref:`upgrading-osprey`).

A card whose apps differ from the rest of its tier gets a render and an image
of its own, named after the tier and the app: if alice runs ``readonly``, hers
is ``readonly-corrector-trim``. The tier's other cards keep its render and its
name. ``osprey profile renders`` lists every render a build makes.

A login **arms** an app when it shows it and its tier is ``asked`` or
``allowed``. On an armed login the agent gets the write routes and the panel's
launch token; on any other login the agent gets the read routes only and the
terminal refuses the panel's write requests. A **shared** login
(``logbook``, ``knowledge``, ``channel-finder`` in the preset) arms nothing.

``panel_hidden`` and ``access`` are keyed by the same members:

.. code-block:: yaml

   # profile.yml
   apps:
     corrector-trim:
       shown: [host, roster, controls]
       panel_hidden: {tier:readonly: true}
       access: {controls: [tier:admin]}

Every person card and the shared ``controls`` card show the app, readonly
cards keep its panel off the sidebar, and on ``controls`` only the admins see
the panel.

- ``panel_hidden: true`` keeps the panel off the sidebar: the agent has the
  tools and the skill, and the panel is one "+ Add panel" away rather than a
  tab at login.
- ``access`` says who opens the panel, in the words a shared card's ``access``
  uses (:ref:`multi-user-shared-card`); without it, every user of the card
  does. A user it does not admit does not see the panel in the list and is
  answered as for an unpublished one, and the build refuses a set no browser
  user can match. The agent is judged by the login alone, so the login keeps
  the app's tools and skill. The key never decides a write.

For ``panel_hidden`` and ``access``, where several members select one card,
the most specific wins: a card name or ``user:``, then ``tier:``, then
``roster``; two of the same rank must agree.
An ``extends:`` base or a variant overlay replaces the ``shown`` line below it
rather than adding to it, and merges ``panel_hidden`` and ``access`` member by
member.

Per-deployment container settings
=================================

Three things about a container are the deployment's and not the app's, so
they are set in ``profile.yml`` under ``apps.<name>.services.<key>``:

.. code-block:: yaml

   # profile.yml
   apps:
     lattice:
       services:
         lattice:
           network: host
           env: [EPICS_CA_ADDR_LIST]
           mounts:
             - {source: /nfs/physics/lattices, target: /lattices}
             - {source: /usr/local/oag/bin, target: /opt/oag/bin}

``network``
   ``bridge`` (the default) or ``host``
   (:ref:`deployment-network-attachment`).

``env``
   Host environment variable names passed into the container, added to the
   manifest's.

``mounts``
   Host directories or files bound into a ``runtime: osprey`` container,
   always read-only: a lattice repository on a network share, a physics
   code's binaries the project image does not carry. ``source`` is an absolute
   host path, written out (no variable); ``target`` is an absolute container
   path outside ``/app`` and ``/osprey``. A source that does not exist fails
   the start. The build refuses a source that holds, or lies inside, the
   deployment's guarded-run, limits, control-context or identity paths. An
   ``image:`` container states its binds in its own compose fragment.

.. _how-to-apps-skills:

Skills and agent parity
=======================

A skill is a ``SKILL.md`` the agent reads to know when and how to use a set of
tools. An app carries its own: list the name under ``skills:`` in ``app.yml``
and write ``skills/<name>/SKILL.md`` in the app's directory. The scaffold
ships one, which ``osprey app new`` renames with the app. The build installs
it into every login that shows the app, so the agent that has the tools also
has the instructions. A listed skill without its file, or a skill name two
apps share, fails the build. So does ``hooks`` in a listed skill's
frontmatter, or a frontmatter that does not close on a line that is exactly
``---``: an app ships no hook code.

**The parity rule.** Everything the operator sees in the panel, the agent can
read through a tool; everything the operator can press, the agent can do
through a tool or an argument. The panel and the tool server are two front
ends to one backend, so parity needs no second implementation: each panel
element maps to a backend route, and each route the panel uses has a tool.
A route can still tell the two apart: an agent's tool call arrives as
``agent`` and a panel call as ``panel`` (`The backend`_).

.. raw:: html
   :file: ../../_diagrams/app-parity.html

Design the skill from a parity table, one row per panel element:

.. list-table::
   :header-rows: 1
   :widths: 30 30 20 20

   * - Panel element
     - Tool or argument
     - Route
     - ``tools``
   * - a value it shows
     - the read tool, and the field it answers
     - ``GET``
     - ``read``
   * - a control that writes no channel
     - a tool, or an argument of one
     - any
     - ``read``
   * - a control that writes a channel
     - the write tool
     - ``POST``
     - ``approval``
   * - a control that acts outside the control system
     - the confirm tool
     - ``POST``
     - ``confirm``

Then:

1. **One read tool answers the whole screen**, in the panel's terms: the
   values per element, the statuses, and why a control is disabled, in the
   sentence the panel shows. The agent then answers *what does the panel
   say* and *why can't I apply* without guessing.
2. **Every control is a tool or an argument.** Toggles and menus become
   arguments (a checkbox *Include neighbours* is an argument
   ``include_neighbours``);
   buttons become tools. A gesture that only edits input — drag,
   nudge — needs no tool when the agent can pass the resulting values. A
   convenience the operator relies on is an argument, so the agent builds the
   same input the same way (an amplitude and a shape, not the setpoints
   they produce).
3. **Publish the operator's input.** What the operator has set but not yet
   sent is on screen too. The panel posts it to a route that writes no
   channel, and the read tool returns it, so the agent never has to ask what
   the operator is looking at. The route is the operator's: leave it out of
   ``agent_routes``.
4. **Classify by what is written, not by the method.** A route that writes
   no channel — compute a plan, drop it, rebuild a model — backs a ``read``
   tool even when its method is ``POST``; the terminal still hands ``POST``
   routes to the agent only on a login that arms the app. A route that
   writes a channel backs an ``approval`` tool, bound to what the operator
   saw (`Writes and approvals`_). A route that changes something outside the
   control system, on another service, backs a ``confirm`` tool
   (`Actions outside the control system`_).
5. **Write the skill from the table**: which tool for which request, the
   arguments in the facility's terms, how to read each status, what each
   refusal means, and the order — look, plan, show, then ask to write. Name
   each tool's panel equivalent, so the agent can tell the operator where to
   look. Say what the agent does not get (view settings such as zoom) and
   why.

The scaffold's ``SKILL.md`` is the smallest case of this: one table of tool,
panel equivalent and whether it writes, then the order of calls and what a
refusal means. :doc:`/contributing/agent-skills` gives the format.

.. _how-to-apps-subagents:

Subagents
=========

A subagent is an agent the main agent hands a task to. It works in its own
context with its own tool list and returns an answer, so a task that reads a
lot — a search, a comparison over many records — does not fill the main
conversation. An app carries its own: list the name under ``agents:`` in
``app.yml`` and write ``agents/<name>.md`` in the app's directory, one file
per agent. The build installs it into every login that shows the app.

.. code-block:: markdown

   ---
   name: trim-history
   description: Finds and summarises earlier trims of a corrector.
   tools:
     - mcp__corrector-trim__list_trims
     - mcp__corrector-trim__read_trim
   delegates:
     - list_trims
     - read_trim
   delegation: >-
     For questions about earlier trims, delegate to trim-history; do not
     call {delegated_tools} yourself.
   ---

   You answer questions about earlier trims of one corrector. ...

The frontmatter keys, required unless marked optional:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Meaning
   * - ``name``
     - The agent's name; the file name without ``.md``.
   * - ``description``
     - What the agent is for; the main agent routes by it.
   * - ``tools``
     - The tools the agent may call; a tool of the app is
       ``mcp__<app>__<tool>``.
   * - ``delegation``
     - The note the main agent's brief carries for this agent: when to hand
       it a task.
   * - ``delegates``
     - Optional. Tools of the app the main agent is told to leave to this
       agent; their names replace ``{delegated_tools}`` in ``delegation``.
   * - ``summary``, ``disallowedTools``, ``maxTurns``
     - Optional, as in OSPREY's own agent files.

The text below the frontmatter is the agent's instructions, copied as written.

Four keys an agent file may carry elsewhere are refused in an app:

- ``model`` — the deployment sets each agent's model
  (``claude_code.agent_models``);
- ``hooks`` — an app ships no hook code; it declares facts in ``app.yml`` and
  OSPREY's hooks act on them;
- ``mcpServers`` — an app's tools are its ``tools:`` server;
- ``permissionMode`` — the login's tier and the write switch decide.

A listed agent without its file, an agent name two apps share, and a name of
one of OSPREY's own agents each fail the build.

An app needs neither a skill nor a subagent. Use a skill when the main agent
should do the task itself and needs to know how; use a subagent when the task
is better done out of the main conversation; an app may carry both.

Test your app
=============

The app's own tests build a deployment the way ``osprey build`` does and run
the backend against one login's render. Installing the framework gives them
three pytest fixtures from ``osprey.apps.sdk.testing``: ``synthetic_deployment``
makes a deployment, ``rendered_tree`` makes one and builds it, and
``corpus_stand_in`` stands in for a document corpus (below). The first two take:

- ``apps`` — each app's name and its source directory;
- ``facility`` — the ``facility`` tree. The default, ``plain_tree()``, is
  one quadrupole and one BPM; ``measured_tree()`` is two models wired for the
  built-in measurement kinds, for a test to extend with its own kind's records;
- ``logins`` — each login and its ``control_system.writes`` ceiling, one
  ``tiers/`` file each (default: ``operator`` at ``asked``);
- ``profile`` — profile keys laid over the generated ``profile.yml``, such as
  the app's ``config:``.

Every login runs on the simulator served in process. ``serve(login)`` gives
the app container's environment on that login's render; build the backend
inside it and call it with the header the terminal sends:

.. code-block:: python

   from pathlib import Path

   from corrector_trim.server import create_app
   from fastapi.testclient import TestClient

   APP_DIR = Path(__file__).resolve().parents[1]


   def test_state_reads_the_configured_channel(synthetic_deployment):
       deployment = synthetic_deployment(
           apps={"corrector-trim": APP_DIR},
           profile={"apps": {"corrector-trim": {"config": {"channel": "Q1:RB"}}}},
       )
       served = deployment.serve("operator")
       with served.environment(), TestClient(create_app()) as client:
           state = client.get("/api/state", headers=served.headers()).json()
       assert (state["channel"], state["target"]) == ("Q1:RB", "va")

A backend whose container declares ``drives_target`` judges a write by the
tier of the owner the request names. ``serve`` gives it that tier the way a
build does, as ``control_system.login_tiers`` of the served configuration:
each owner the panel's grant admits (``served.secrets``), at the login's write
ceiling. The backend's own ``control_system.writes`` is the highest tier in
that map, in a deployment and under ``serve`` alike: the root render's tier
is the root agent's and does not hold a backend back. So the owner of a backend served on a login at ``asked`` or
``allowed`` may write, with no configuration written by the test;
``served.tiers`` is the map. A write also needs the owner's write switch for the
target at ``asked`` or ``allowed``. The position is in the owner's record,
``served.record_path(owner)``; with no record there it is ``off``, as in a
deployment.

To test what the backend answers for an owner it may not write for, state
that owner's tier: ``tiers={owner: "never"}``, or ``tiers={owner: None}`` for
an owner whose tier is not known.

.. code-block:: python

   from osprey.apps.sdk import LAUNCH_TOKEN_HEADER


   def test_a_write_is_refused_for_an_owner_at_never(synthetic_deployment):
       deployment = synthetic_deployment(
           apps={"corrector-trim": APP_DIR},
           profile={"apps": {"corrector-trim": {"config": {"channel": "Q1:SP"}}}},
       )
       (owner,) = deployment.serve("operator").secrets
       served = deployment.serve("operator", tiers={owner: "never"})
       with served.environment(), TestClient(create_app()) as client:
           state = client.get("/api/state", headers=served.headers()).json()
           refused = client.post(
               "/api/write",
               json={"value": 0.5, "target": state["target"], "readback": state["readback"]},
               headers={**served.headers(), LAUNCH_TOKEN_HEADER: served.launch_token},
           )
       assert refused.status_code == 403
       assert "write tier does not allow" in refused.json()["detail"]

The build behind ``serve`` is real, so what ``osprey build`` refuses fails the
test with the build's own message. Run pytest with the app's directory
on the import path, so the test can import the app's package.

The simulator in process holds its time-driven models still: an injection
chain serves its start values and a request takes no shot. A test of an app
that asks for shots states ``evolve`` in the ``config:`` of the ``profile``
it hands the fixture, and the backend's connector then runs them, with no
container:

.. code-block:: python

   profile = {"config": {"control_system.connector.virtual_accelerator.evolve": True}}

A shot lives in the connector that took the request, so read its outcome
through the same backend; :ref:`Shots in process <va-in-process-evolve>` says
what a second connector sees.

A backend that reads a corpus (`Read a document corpus`_) is tested with no
sidecar: ``corpus_stand_in`` makes ``corpus(name)`` answer from a directory
of your own and a list of hits until the test ends.

.. code-block:: python

   from osprey.apps.sdk import CorpusHit

   def test_search_lists_the_matching_procedure(corpus_stand_in, tmp_path):
       (tmp_path / "bakeout.md").write_text("# Bakeout\n")
       corpus_stand_in(
           "procedures",
           tmp_path,
           [CorpusHit("bakeout.md", "Bakeout", 1.0, 1, "1: # Bakeout")],
       )
       ...

Every search returns those hits, cut to the asked ``limit``;
``unavailable=True`` makes every search raise ``CorpusUnavailable`` instead.
Outside pytest the same thing is the context manager
``osprey.apps.sdk.testing.corpus_stand_in``.

Dependencies
============

``pyproject.toml`` is the app's package. The scaffold lists no dependencies:
FastAPI, uvicorn, httpx and the connectors are already in the image. Add what
your app needs under ``dependencies`` — ``numpy``, for instance — and the
build installs it with the wheel. A package that would change a version the
framework pins is refused by ``osprey app check``.

The panel's files and the skill are included in the wheel by the
``force-include`` block, so the installed package carries them. When you
delete ``panel/`` or ``skills/``, delete its line there too.

Manifest keys
=============

An app ships no hook code; it declares facts in ``app.yml`` and OSPREY's
hooks act on them: ``tools.approval`` for a write, ``tools.deny_in_jobs`` for
a job-only refusal, ``tools.errors`` for the agent's guidance. ``osprey app
check`` and the build refuse a ``hooks`` key, a ``hooks/`` directory at the
app's root and a ``.claude/`` directory anywhere in it, each with rule
``no_hooks``.

Every level refuses unknown keys. Defaults in brackets.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Key
     - Meaning
   * - ``contract``
     - Required. The application contract number the app is written for
       (`The manifest`_).
   * - ``name``
     - The app's name, ``[a-z0-9-]+``; also its directory, its panel id and
       its tool server's name.
   * - ``summary``
     - One sentence about the app.
   * - ``containers``
     - Optional. Required by ``panel``, and by a ``tools.approval`` entry on
       a login whose tier writes.
   * - ``containers.<key>``
     - One container; the key is its service name. Exactly one of
       ``runtime: osprey`` (the app's package on the project image) or
       ``image:`` (any image, with its compose fragment under
       ``compose/<key>/``).
   * - ``containers.<key>.command``
     - What a ``runtime: osprey`` container runs.
   * - ``containers.<key>.health``
     - The health route, polled by the terminal.
   * - ``containers.<key>.drives_target`` [false]
     - The container reaches the control system.
   * - ``containers.<key>.reads_target`` [false]
     - The container reads the control system in a read-only run: every
       write it makes through a connector is refused. A container sets at
       most one of ``drives_target`` and ``reads_target``.
   * - ``containers.<key>.control_identity`` [false]
     - The container's process identity names the person behind the write
       to the control system (the Channel Access user), instead of the
       shared ``osprey`` account.
   * - ``containers.<key>.state``
     - A directory kept across restarts, relative to the deployment's state
       zone.
   * - ``containers.<key>.corpora``
     - The qmd corpora a ``runtime: osprey`` container reads and searches,
       each declared under ``services.qmd.corpora`` with a ``source``
       (`Read a document corpus`_).
   * - ``containers.<key>.env``
     - Host environment variable names passed into the container.
   * - ``containers.<key>.port``
     - A fixed port; otherwise the build assigns one.
   * - ``panel.label``
     - The sidebar row's text.
   * - ``panel.icon``
     - The sidebar row's icon, one of the names the terminal draws (see
       :doc:`../web-terminal/panels`). Without it the row wears the generic
       one.
   * - ``panel.description``
     - The sentence the sidebar row's tooltip shows under its text.
   * - ``panel.help``
     - The panel's Help page: a path under the deployment's docs root
       (no ``..``), or an ``https://`` URL.
   * - ``panel.container``
     - The container that serves the panel.
   * - ``panel.entry`` [``/``]
     - The route the panel opens at.
   * - ``panel.launch_token`` [false]
     - The write routes demand a token the terminal adds on an armed login.
   * - ``panel.read_timeout_s``
     - Seconds a proxied request may take; for a route that performs a long
       action, such as a write of many setpoints with read-back.
   * - ``panel.agent_routes``
     - ``[METHOD, /path]`` pairs the agent's tools may call; ``GET``,
       ``HEAD`` and ``OPTIONS`` read, every other method writes.
   * - ``panel.door_only`` [false]
     - The panel gets no tab. The terminal still proxies it at
       ``/panel/<id>/`` and serves its ``agent_routes`` like any panel's, but
       no login is offered it: there is no sidebar row and no panel menu
       entry, and it cannot be a preset or the ``default_panel``.
       ``osprey profile panels`` shows it as ``door``. Use it for an app whose
       tools need a container and that shows itself only as a section of the
       Screens tab.
   * - ``panel.screens_sections``
     - Up to eight sections the app adds to the sidebar of the Screens tab
       (CANOPY), each ``{id, label, path}``; see `A section in the Screens
       tab`_. An entry with ``annotates: drafts`` draws no section and adds
       its information to the rows of the viewer's Drafts section.
   * - ``panel.roster_grant``
     - Required when a roster card shows the panel: ``{}`` hands each such
       card's secret to the panel's container, and on a single-user
       deployment it names the one operator, so the panel's writes are
       recorded under ``deployment.host_identity``. The build refuses the
       panel without it.
   * - ``tools.module``
     - The Python module run as the tool server.
   * - ``tools.read``
     - Tools that only read.
   * - ``tools.approval``
     - Write tools, each with its approval entry (`Writes and approvals`_).
   * - ``tools.confirm``
     - Tools that act outside the control system, each ``{tool, prompt,
       route, bind}``; a person confirms every call
       (`Actions outside the control system`_).
   * - ``tools.deny_in_jobs`` [false]
     - No dispatch job runs any of the app's tools.
   * - ``tools.shown_when`` [``always``]
     - ``panel``: the tool server is present only where the login shows the
       panel.
   * - ``tools.errors.unreachable``, ``tools.errors.refused``
     - The sentences the agent sees for a backend that does not answer, and
       for a refused call.
   * - ``audit_identity`` [``name``]
     - The name the containers' spool and state directories file under;
       refused on an app with no container.
   * - ``vendor``
     - Files fetched into the app at build: ``{url, into, sha256}`` or
       ``{package, version, file, into, sha256}`` (an npm package through
       the CDN).
   * - ``skills``
     - The skills the app carries, each ``skills/<name>/SKILL.md``.
   * - ``agents``
     - The subagents the app carries, each ``agents/<name>.md``
       (`Subagents`_).

The command reference is :ref:`osprey app <cli-osprey-app>`; the SDK's names
are listed in ``osprey.apps.sdk``.
