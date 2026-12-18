Panels
======

A **panel** is a self-contained, themed mini-app the Web Terminal shows
beside the chat. OSPREY's own tools — Channel Finder, the Logbook, the
knowledge reader, the artifact gallery — are all panels, and you can add your own.
A panel that takes its colors from the shared design tokens (:doc:`theming`)
matches your theme automatically, in light and dark, with no extra work.
Most facility dashboards bring their own colors. A service like that follows
the theme only once it opts in; `Theming a URL-backed panel`_ is what it needs
to do.

Enable OSPREY's built-in panels in ``config.yml``:

.. code-block:: yaml

   web:
     panels:
       ariel: true
       channel-finder: true
       system-health: true

Panels that need a section as well as a tick
--------------------------------------------

For most panels that line is the whole gesture. Two of them need a second
one, a config section of their own. Each is a tab onto a service that has to
be configured before there is anything to show, and OSPREY will not guess at
its address. Listing the panel without its section leaves the tab **dark** —
no error, one line in the log saying the panel is unavailable.

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Panel
     - Also needs
     - What lives in that section
   * - ``channel-finder``
     - ``channel_finder:``
     - The pipeline and the channel database behind it — see
       :doc:`/reference/contracts/channel-finder`.
   * - ``okf``
     - ``facility_knowledge:``
     - ``bundle_path``, the compiled knowledge bundle the KNOWLEDGE tab serves.
       With a ``services.graphdb`` corpus the tab also draws the facility
       graph (:ref:`graph-view`).

The shipped ``demo`` preset ships the sections for KNOWLEDGE and
CHANNELS, which is why both work out of the box.

Where the panels live
---------------------

Panels have a row in the sidebar on the left of the window.
**Sessions** is the first row and has no heading. **Artifacts** has no row: its
artifacts are in the session tree, and the palette opens the panel.
**Events** (when the deployment enables it), **Health** and **Roster** (for a
login that selects it) are in the **System** section. All other panels are in the **Apps** section, which ends
with **+ Add panel**. See :ref:`web-terminal-sidebar`.

Dragging sidebar rows
---------------------

Drag an Apps row up or down to change the order. The order is the same for
everyone on the same terminal, and it stays after a reload.

To open the panel as a new tile instead, drag its row onto the work pane. The
tile opens where you drop it: on a tile's edge, or along an edge of the work
pane. A drop on a tile's header or centre does nothing (see
:ref:`web-terminal-tiles`).

Taking panels out of the sidebar
--------------------------------

To remove a panel row, right-click it or use the **×** of the row. You can
undo this for a few seconds.

A panel can be open without a sidebar row (``web.panels.<id>.hidden: true``):
open it from **+ Add panel** or the command palette, and right-click its tile
to pin it to the sidebar.

Naming a panel and choosing its icon
------------------------------------

Every panel takes two optional keys in its ``web.panels.<id>`` block that say
how it presents itself. ``label`` is its name: the sidebar row, the tile, the
**+ Add panel** menu, its ``osprey health`` row and the profile card all show
it. For a panel you declare, it is the name you give it; for a built-in panel
it replaces OSPREY's own wording (``LOGBOOK``, ``CHANNELS``, ``KNOWLEDGE``,
``SCREENS``, ``JUPYTER``, ``Health``), so a facility that calls its logbook
something else says so once:

.. code-block:: yaml

   web:
     panels:
       ariel:
         label: eLog            # a built-in panel, renamed
       canopy:
         label: Screens
         icon: monitor
       grafana:
         label: Trends          # a URL-backed panel
         url: http://127.0.0.1:3000
         icon: chart-column

In a build profile these are ``config:`` lines
(``web.panels.ariel.label: eLog``). The label you write is shown as written,
so an acronym keeps its capitals (``label: LLRF``). Title case is how the
sidebar reads the names the framework supplies: a built-in panel's own label
(``LOGBOOK`` reads *Logbook*) and the id of a panel that has no label.

``icon`` is the glyph of the panel's sidebar row. It names one of the icons
the terminal draws:

``activity``, ``agent``, ``bash``, ``bluesky``, ``book-open``, ``camera``,
``chart-column``, ``chart-line``, ``chart-scatter``, ``clipboard-list``,
``cpu``, ``file-text``, ``hexagon``, ``layers``, ``library``, ``monitor``,
``notebook``, ``radiation``,
``radio``, ``settings``, ``sliders``, ``stethoscope``, ``terminal``,
``users``, ``workspace``, and the rest of the set in
``interfaces/design_system/static/js/icons.js``.

A panel that names none keeps its own: each built-in has one, and a panel you
declare wears the generic ``workspace`` glyph. ``osprey build`` refuses a name
the terminal does not draw and lists the ones it does. An application's panel
takes the same two facts from its ``app.yml`` (``panel.label``,
``panel.icon``).

When a panel stops answering
----------------------------

Panels with a health check are polled every 10 seconds. One that has answered
and then misses two polls in a row dims its sidebar row, which stays clickable
and reads "not answering since <time>" in its tooltip. Its open tile shows a
warning strip with the same time across the top. The tile greys the page below
the strip, so the out-of-date view is not mistaken for a live one. The page
underneath is left exactly as it was, stays readable, and can still be
scrolled and clicked, because a slow backend often still serves what is
loaded. Both clear on the next answer. A panel that has not answered since
the page loaded keeps its greyed-out entry and does not open.

This applies to panels that have a health check: Jupyter, Screens, Health, and any
URL-backed panel whose entry names a ``health_endpoint``.

Clicking a dimmed entry closes its tile as usual, but the panel cannot be
opened again until its backend answers.
If the agent points a panel that is not answering at a new page, the page
loads on the backend's next answer.

Panels backed by a URL
----------------------

An entry under ``web.panels`` can also declare a **URL-backed panel** — a tab
that shows another web service inside the terminal. This is how the EVENTS
dashboard and the BLUESKY tab ship in the
``demo`` preset (a build that includes those stacks registers
the entries for you):

.. code-block:: yaml

   web:
     panels:
       events:
         label: Events
         url: http://127.0.0.1:10010   # the backing service
         path: /dashboard              # optional: page the tab opens (default /)
         health_endpoint: /healthz     # optional: lets the hub report status

The key you write the entry under (``events`` here) is the panel's id. The
terminal serves the tab under that id, so the id has to be spellable in a URL.
It may hold letters, digits, ``.``, ``_`` and ``-``, and must begin with a
letter or a digit. An id outside that is refused when the terminal starts,
and ``osprey validate`` names it in the profile first.

The hub shows the service as a tab and proxies requests to it from the same
origin, so the browser never needs direct access to the backing port. The tab
is the named path. The backing service may also be reachable at an address of
its own. Where it is, a login there names nobody, and what it does is
governed by nobody's chip; see
:ref:`service door, not a terminal <web-terminal-service-door>`.

A service hosted under a sub-path of its own writes its asset and API
references root-absolute. In the tab, those references would resolve against
the terminal's address rather than the service's. The proxy rewrites them
into the tab instead. The ``path`` you configured is rewritten for you; name
any further prefix the service serves with ``rewrite_prefixes``:

.. code-block:: yaml

   web:
     panels:
       pvinfo:
         url: https://controls.example.org
         path: /pvinfo/
         rewrite_prefixes: ["/pvinfo"]   # the bundle's own router base

Each list applies to the panel that declares it, so a prefix one service needs
is never rewritten in another's pages.

A proxied request waits 30 seconds for the service to answer. A service that
answers slower (a long computation behind one request) sets its own bound with
``read_timeout_s``, in seconds; ``null`` lifts it. The bound applies to that
panel only, and a panel that omits the key keeps the 30 s default:

.. code-block:: yaml

   web:
     panels:
       optics:
         url: https://optics.example.org
         read_timeout_s: 300   # optional: seconds, or null for unbounded

Theming a URL-backed panel
--------------------------

A service you did not write for OSPREY keeps its own colors when you hang it
in a tab, and the terminal will not restyle it for you. What the terminal does
do is tell the service, at every moment, which theme the operator is looking
at. It is then a small change in the service to follow along. This is the
whole of what it is told. Everything below is **version 1** of the contract
(``CONTRACT_VERSION`` in the design system's ``frame-params.js``), so a service
that follows it keeps working as later versions add to it.

**The theme arrives in the address.** The terminal opens the panel at the URL
you configured with two parameters added:

.. code-block:: text

   ?embedded=true&theme=retro-dark

``theme`` is the theme to paint with. ``embedded=true`` says the page is
running inside the terminal rather than on its own. That is the cue to hide
your own logo and page chrome. The terminal already draws a header around the
tab, and without this you get two. Read both *before the page first paints*, or the operator sees
your default colors flash before yours settle on theirs.

**The theme is one of eight names.** ``light`` and ``dark`` for the main
family, then ``desy-light``, ``desy-dark``, ``high-contrast-light``,
``high-contrast-dark``, ``retro-light`` and ``retro-dark`` (:doc:`theming`
describes the families). OSPREY's own pages put the name on the ``<html>``
element as ``data-theme="retro-dark"`` and let their stylesheet key off it.
A service is free to map the eight names onto whatever its own styling
expects. It is also free to treat an unfamiliar name as its nearest light or
dark default.

**A change while the tab is open arrives as a message.** When the operator
switches theme, the terminal posts to the panel's frame:

.. code-block:: javascript

   { type: 'osprey-theme-change', theme: 'high-contrast-dark' }

A panel is always served from the terminal's own address, so the message is
same-origin. Check that before acting on it — ``if (event.origin !==
window.location.origin) return;`` — and repaint. A panel
that runs at an opaque origin (see `Panels you add run at an opaque origin`_)
receives only the theme message, and checks ``event.source === window.parent``
instead of the origin.

**The tokens come from the terminal, not from your copy.** A page embedded as
a panel can load OSPREY's design tokens with a plain root-absolute reference:

.. code-block:: html

   <link rel="stylesheet" href="/design-system/css/tokens.css">

The proxy rewrites that to the terminal's own copy of the design system. So
the colors a panel paints with are the ones the terminal is running, not
whichever ones the service's own build happened to ship. Every OSPREY color is
a CSS variable there. All eight themes are defined in that one file, so a
service that restates its colors in terms of those variables gets the whole
theme switch for free.

**The fonts come from the terminal too.** Like ``/design-system/``, the
terminal serves ``/static/fonts/fonts.css`` to every embedded panel, so a
URL-backed panel links it and does not vendor the fonts:

.. code-block:: html

   <link rel="stylesheet" href="/static/fonts/fonts.css">

Two boundaries are worth saying out loud:

- **Nothing happens on its own.** The terminal only *tells* the panel the
  theme. A service that never reads the parameter, the message, or the tokens
  is embedded successfully and stays exactly the color it always was.
- **No credentials cross the proxy.** On the way to your service, the
  terminal strips the operator's cookies and ``Authorization`` header. On the
  way back, it strips headers that would act on the terminal's address; see
  the note under `Adding your own panel`_. A service that authenticates its own
  callers that way cannot be driven as a panel, themed or not.

The loading bar on a tile
-------------------------

From the moment a panel's frame is created, and again when the panel is
reloaded, its tile shows a thin loading bar along its top edge. A tile that is
still blank after 0.4 s also shows *Loading* and the panel's name; once the
page's document is parsed and on view only the bar remains, over the panel,
even while an image or a stream in the page is still arriving. A tile that is
still blank after 8 s says that the load takes longer than usual. A panel the
terminal may not read (one at an opaque origin, a proxied service's own
interface) shows the bar alone, with no text over it.

The bar ends when the panel says it can be driven. A panel that calls
``markPageReady()`` needs nothing more: ``page-ready.js`` posts the end state
to the terminal. A page that does not use that script can post the same
message itself:

.. code-block:: javascript

   window.parent.postMessage(
     { type: 'osprey-page-ready', state: 'ready' },  // or 'failed'
     window.location.origin,
   );

The terminal takes the message only from the frame that is loading, at its
own origin or, for a panel at an opaque origin, at the origin ``null``. It
reads ``canopy-host-page-ready`` with the same payload as the same thing.
``failed`` ends the bar as well and leaves the panel's own error in view. A
page that never reports still ends the bar: a page with no
``data-page-ready`` mark, or one the terminal may not read, is done when its
frame has loaded, and over a page that is on view the bar ends without a word
after 20 s. If the page has not arrived after 15 s, on a first load or a
reload, the tile's *not answering* notice replaces the bar.

Loading inside a panel
----------------------

Loading has the same look in every panel as on the tile: the mark, one line
of text and the same bar. One call of the design system makes it, in the pane
that waits:

.. code-block:: javascript

   import { renderState } from '/design-system/js/panel-state.js';

   renderState(pane, { loading: true, message: 'Loading entries' });

Three rules go with the call:

- A region that waits for its first data (it loads, connects, searches or
  starts) shows the loading state. A panel draws no spinner of its own and
  writes no bare *Loading...* line.
- A region that already shows data keeps it while it reads again. It shows
  nothing, or at most the bar on its top edge
  (``loadingBar({ edge: true })`` from ``/design-system/js/loading.js``). It
  is never blanked.
- A result is called empty only after its load has finished. Until then the
  region is loading.

A pane that is built as one string takes the same element from
``loadingStateHtml('Loading entries')``. The design system's own reference,
``DESIGN.md`` section 12.3, has the full rule.

Handing keyboard focus back
---------------------------

A frame cannot move focus in the page around it, so a panel whose own Tab
order runs out would trap the keyboard inside it. A panel hands focus back by
posting to its parent when Tab (or Shift+Tab) leaves its last (or first)
element:

.. code-block:: javascript

   window.parent.postMessage(
     { type: 'canopy-host-focus-exit', direction: 'forward' },  // or 'backward'
     window.location.origin,
   );

The terminal also reads the older ``osprey-focus-exit`` until
canopy-screen-runtime 0.2.0, whose viewers stop sending it. It then
focuses the next (or previous) element of its own page, in
document order relative to the panel's tile — after ``backward``, that is the
tile's header. It acts only on a message from its own origin and from the
frame of a panel it shows.

Controls in the tile bar
------------------------

An embedded panel draws no header of its own. It sends its tile-bar items with
``contributeHeader(items)`` from the design system's ``header-contrib.js``
and hears clicks with ``onHeaderAction(callback)``. Each send replaces the
last. A panel sends two kinds:

- ``{kind: 'icon', id, icon, title}``: an icon button in the bar. ``icon`` is
  a name from ``icons.js``, and ``title`` is its tooltip. The bar shows at
  most three. The rest, lowest ``priority`` first, become rows of the tile's
  **⋯** menu.
- ``{kind: 'menu', id, items: [{id, label}]}``: rows in the **This panel**
  section of the tile's **⋯** menu. An entry can set ``checked``,
  ``disabled``, ``danger`` (listed last) and ``separator`` (a line
  above it).

Everything else a panel needs goes in its own toolbar, inside the panel.

The Roster panel
----------------

**Roster** shows which login opens which panel: one row per panel, one column
for the host render and for every render a build makes from ``tiers/`` (a
card's own render included), with the cards each column stands for. A cell is
the tab the login opens on, a tab, a panel reachable from the panel menu only, a door (a panel that serves an application but has no
tab), or nothing. Selecting a cell names the file whose line
decides it.

Select it like any other panel:

.. code-block:: yaml

   web_panels:
     - roster

No bundled login selects it; a deployment adds it to the login its
maintainers use, typically ``tiers/admin.yml``. The panel has no server: ``osprey build`` writes the page into a render that
selects it, so it shows the deployment as it was last built, which is what the
running terminals were made from. ``osprey profile panels`` prints the same
table from the files as they are now (see :doc:`/reference/cli`).

A profile that already gives a custom panel the id ``roster``, with a
``web.panels.roster.url``, keeps that panel.

The Bluesky panel
-----------------

One tab covers a plan end to end, served by the ``bluesky-web`` sidecar.
**BLUESKY** (``/bluesky/``) has three views behind the **Plans** | **Queue** |
**Results** switch in its toolbar. In all three, the queue's state stays on
screen as a status chip in that toolbar. **Stop** and **Abort** sit beside the
chip whenever a plan is moving or the state is in doubt.

**Plans** is where a plan is composed. It binds to the same shared draft the
OSPREY agent edits. A field the agent sets glows in the form as it lands, and
a field you change by hand flows back to the agent. **Run** puts the exact
revision on screen into the plan queue. On an armed queue, that runs it at
once. On a stopped queue, the button reads **Add to queue**.

**Queue** is the control panel: **Start**, **Stop** and **Abort** in the
toolbar, the waiting plans with their reorder/remove controls, and the runs
that have finished, each removable. **Clear waiting plans** and **Clear
history** are in the tile **⋯** menu; each asks you to confirm at the top of
its card. Picking any run opens it under Results. :doc:`/how-to/bluesky/queue`
covers what those controls do.

**Results** shows the selected run's record and its live figure, with the raw
data table collapsed underneath and a one-click CSV export.

The Optimizer panel
-------------------

**OPTIMIZER** (``/optimizer/``) is the tab where you review, start and follow
an optimizer run. The ``optimizer-web`` sidecar serves it. The tab shows the
list of runs on the left, the selected draft or run in the middle and its
details on the right. The OSPREY agent drafts a run, and only a person starts
one. :doc:`/how-to/optimizer/optimizer-tab` describes each screen.

The panel needs an ``optimizer:`` section and an ``optimizer_web:`` section
in the profile. :ref:`optimizer-turn-on` gives the steps.

Channel suggestions in plan forms
---------------------------------

A plan-form field that asks for a channel completes what you type: a popup
lists matching channel names — substring matches first, looser fuzzy matches
when those run dry. Arrow keys move through the list, **Enter** takes the
highlighted name, **Escape** dismisses it. The suggestions only suggest — a
name typed in full is accepted whether or not it appears in the list.

In every channel-finder mode, the names come from the project's facility
file (``facility/``). ``osprey build`` writes a snapshot of its channels
next to the generated config, and the panel reads that snapshot. There is no
control-system traffic, and nothing to keep in sync at run time. A project
with no facility file shows no suggestions and is otherwise unchanged.

The feature is on by default, tuned under ``web.channel_suggestions`` in
``config.yml``:

.. code-block:: yaml

   web:
     channel_suggestions:
       enabled: true         # the default
       max_channels: 50000   # the default

``max_channels`` guards the browser, not the build. Every panel load fetches
the whole snapshot, so a catalog holding more channels than the limit is
skipped instead of shipped. The build log names the limit it hit, and the
form falls back to plain fields. Raise the limit to cover a larger facility,
or set ``enabled: false`` to turn the feature off and write no snapshot at
all. A build profile overrides these keys from its ``config:`` block in the
dotted form, for example ``web.channel_suggestions.max_channels: 200000``.

One staleness rule to know: editing the facility tree changes the build
fingerprint, so ``osprey up`` refuses until you rebuild — the snapshot cannot
silently go stale.

Adding your own panel
---------------------

The easy path is the guided ``/osprey:panel`` skill — a coding agent follows it
to produce a panel that already meets every rule. It ships in the ``osprey``
plugin; installing it is on :doc:`/contributing/agent-skills`.

What the skill produces, and the test that pins panel discovery, are the panel
seam in :doc:`/contributing/extending-osprey`.

Once the panel is written and validated:

#. Drop its folder under your project's ``panels/`` directory.
#. Turn on discovery:

   .. code-block:: yaml

      web:
        allow_runtime_panels: true    # off by default

   On the next start, every valid panel under ``panels/`` shows up as a tab.
   Invalid ones are skipped, so one bad panel never breaks the others.
   ``osprey build`` prints a warning with every reason
   (``web_terminals.panel_not_served``) for each invalid panel in the render it
   builds. The panels list, ``GET /api/panels``, carries every panel the
   running web terminal skipped under ``refused``, including one added after
   the build. A finding that only reports does not count: the panel is served
   and the log names it.

.. warning::

   Turning on ``allow_runtime_panels`` serves **whatever panels are on disk**.
   The Web Terminal authenticates every request, so only a signed-in operator
   reaches them — but it makes no judgement about what a panel does. Treat
   ``panels/`` as trusted code, and leave discovery off on a deployment where
   more people can drop a folder there than you would hand the terminal to.

.. note::

   A panel that reaches a backend does so through the web terminal's panel
   proxy, and the proxy is deliberately strict about credentials. On every
   request it forwards to a panel backend, it strips the ``cookie``,
   ``authorization``, and ``x-osprey-terminal-secret`` headers. It re-injects
   the operator secret *only* toward backends declared as loopback in your
   config.

   The practical consequence: a backend that authenticates its own callers
   with a cookie or an ``Authorization`` header cannot be driven as a custom
   panel. Grafana is one example. The proxy will never pass those credentials
   through to it.

   A panel OSPREY starts itself is the one exception, and it is served rather
   than granted. The notebook sidecar (:doc:`notebooks`) mints a token per
   launch. The proxy attaches it to each request on the way to the loopback
   backend, so the token never reaches the browser.

   The return direction is just as strict. A panel's response is served from
   the terminal's own address. So any header that would act on *that* address
   rather than on the panel is stripped: ``Set-Cookie``, ``Clear-Site-Data``,
   ``Refresh``, ``WWW-Authenticate``, and CORS (``Access-Control-*``). A backend
   therefore cannot log the operator out, send them off to another site, or pop
   a login box that looks like the terminal's own.

   A redirect is relayed rather than followed. The browser re-requests the new
   address, and that request is authenticated like any other. The exception is
   a redirect that points at a third site. It is refused with a ``502``, so
   that a terminal URL never forwards an operator somewhere the panel picked.

.. _web-terminal-panels-opaque-origin:

Panels you add run at an opaque origin
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A panel under ``panels/`` and a panel registered while the terminal runs are
bytes an agent can write, so the terminal never runs them as itself. Which
panels this covers is decided by where they come from, not by anything the
panel declares. Panels OSPREY ships, and URL-backed panels declared under
``web.panels``, keep their usual frame.

- **It cannot reach operator routes.** The panel is framed without
  ``allow-same-origin`` or ``allow-forms`` and served with a sandboxing
  ``Content-Security-Policy``. So it runs at an opaque origin, and the
  operator's cookie never rides its requests. A request to an operator route
  is refused, and so is a form post.
- **It uses relative URLs for its own files.** The terminal frames the panel at
  a capability address bound to the operator's login. Only URLs relative to
  the entry page (``./app.js``, ``data.json``) are sure to stay under that
  address. A root-absolute reference to the panel's own files can leave that
  address, and is refused there.
- **The terminal's own assets still load.** ``/design-system/…`` and
  ``/static/fonts/…`` are served to an opaque panel. So it imports the theme
  module and links the tokens exactly as above, and the theme still follows the
  operator's.

Panel layouts ("presets")
-------------------------

A **layout** is a named arrangement of panels an operator applies in one
click. A layout says, for example, "the machine-setup view is these panels, in
these tiles." Define layouts under ``web.presets`` (``panel_presets`` in a
build profile). Each key is the menu label and each value is the tiles:

.. code-block:: yaml

   web:
     presets:
       "Machine setup":
         split: row
         items:
           - tabs: [channel-finder]
             size: 2
           - split: column
             items:
               - tabs: [system-health]
               - tabs: [okf]
       "Logbook review":
         split: row
         items:
           - tabs: [ariel]
           - tabs: [artifacts]

A tile is ``tabs`` — the engine's field name, always a list of one panel id —
with an optional ``size`` (a positive weight against its siblings); a tile
shows its one panel, so ``showing`` may be omitted. A tile names one panel: to
show several, put them side by side in tiles of their own. A tile that names
several is refused, and the profile build says so (``puts several panels in
one tile``). A split is ``split: row`` or ``split: column`` with ``items``,
which are tiles or splits. A layout never names the Agent pane. The list form
``"Logbook review": [ariel, artifacts]`` is not read: the profile build
refuses it and says what to write instead.

Each layout appears under a **Layouts** section at the top of the panel ``+``
menu. Picking one replaces the service tiles with the layout's and leaves the
Agent pane where it is; every panel not in the layout leaves the sidebar.
Members must be enabled built-in panels or custom panels you have declared; an
unknown id is dropped with a warning, and a layout with no valid members is
skipped. When no ``web.presets`` are configured — the default — the ``+`` menu is
unchanged, so layouts never add clutter to a deployment that has not opted in.

The OSPREY agent applies the same layouts with ``arrange_workspace``, by name
and without asking. The ``add_panel_to_rail`` / ``remove_panel_from_rail``
tools ask the operator to approve each call on a stock build.
``list_panels`` reports the configured layouts so the agent can honor a request
like "set up for machine setup."

Panel tools the agent uses
--------------------------

The agent changes the dock the way you do, with the same rules: every drop you
can make, it can make. The panel tools come in two kinds. The ones that say
what is on screen are auto-allowed. The ones that add or remove a sidebar row
ask the operator first.

What is on screen:

- ``list_panels`` — report four things:

  - the panels this deployment has
  - the dock's tiles, with the panel each shows (the terminal included)
  - the panes in windows of their own (the Agent pane included)
  - the configured layouts

- ``open_panel`` — put a panel on screen. By default it opens in a new tile
  split off the service tile used last. ``place="replace"`` puts it in that
  tile instead, and the replaced panel keeps its sidebar row. ``tile`` and
  ``edge`` choose where. A panel already open is brought forward where it is.
  It gets a sidebar row if it had none.
- ``open_panel_set`` — open several panels in one call, side by side in tiles
  of their own.
- ``arrange_workspace`` — apply a configured layout, or an exact one, in place
  of the service tiles; the terminal keeps its place. A layout tile holds one
  panel: one with several is refused ``one_panel_per_tile``.
- ``drop_panel`` — drop a new panel, an open panel or a whole tile. It can
  land on a tile's edge, along a whole side of the dock, or between two tiles.
  A drop on a tile's centre is refused ``one_panel_per_tile``.
- ``close_panel`` — close a panel's tile, leaving its sidebar row.

The agent never moves or closes the terminal, and never moves or closes a
panel you put in a window of its own; ``open_panel`` brings that window
forward.

Sidebar rows, each one approved by the operator (the tool names keep the
older word *rail* for the row list):

- ``add_panel_to_rail`` — give a panel a sidebar row, so one click opens it.
- ``remove_panel_from_rail`` — take a panel's sidebar row away, and its tile
  off screen with it.
- ``register_panel`` — add a sidebar row at runtime for an upstream URL the
  terminal proxies.

:doc:`/architecture/mcp-servers` lists these beside the rest of the workspace
server's tools.

.. dropdown:: Going deeper — how panels work
   :icon: package

   You only need this to write a panel by hand or wire a new one into the hub;
   the ``/osprey:panel`` skill and the source (which the panel validator and its
   browser test suite back) are the real reference. The rough idea:

   .. tab-set::

      .. tab-item:: Authoring rules

         A panel is one HTML entry point plus a ``manifest.json`` (its id, label,
         entry file, and version). Two rules make it theme itself for free, and a
         validator enforces both: it must **boot the shared theme before the page
         paints** (so it never flashes the wrong colors), and it must use **only
         design tokens** for color — never a raw hex value. It must also say
         when it can be driven: ``<html data-page-ready="pending">``, the
         page-ready script loaded first, and a ``markPageReady()`` call. A
         module of its own loaded ``async`` is refused. Copy OSPREY's
         reference panel and you start compliant.

      .. tab-item:: Serving & discovery

         Discovered panels are served straight from disk, with no proxy. They
         run at an opaque origin, not the terminal's own; see
         :ref:`web-terminal-panels-opaque-origin`. Discovery is
         **fail-closed**: a panel that breaks a rule is not served. The
         exception is a rule that only reports, such as a class with no CSS
         rule: its finding is logged and the panel is served. The
         ``allow_runtime_panels`` switch is deliberately off by default because
         it is also what lets the agent register panels at runtime. Turning it
         on is your explicit decision to trust the panels the terminal makes
         available.

      .. tab-item:: Embedding contract

         The hub and its panels coordinate over a small shared contract — enough
         for a panel to pick up the current theme and to hide its own logo when
         embedded, so it sits flush inside the hub instead of showing two titles.
         The browser test suite is the exact, up-to-date spec; this is only the
         shape of it.

.. seealso::

   :doc:`theming`
      The design tokens panels style against.

   :doc:`operate`
      Running the terminal that hosts them.
