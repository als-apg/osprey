.. _how-to-canopy-library:

Share CANOPY Screens
====================

The **library** is the set of CANOPY screens every user of a deployment sees.
It is a directory of the deployment repository, so a screen joins it the way
code does: someone reviews the change, commits it, and the next build ships it
to every terminal. This page is for the person who looks after the
deployment. Using the panel is on :doc:`use-screens`.

.. raw:: html
   :file: ../../_diagrams/canopy-library.html

There are two ways in. A **user** builds a screen with the agent in their own
CANOPY and asks to share it; an administrator reviews the request and accepts
it. A **developer** runs a CANOPY on their own machine and edits the library in
the source tree directly. Both end in the same kind of commit.

.. dropdown:: What You'll Learn
   :color: primary
   :icon: book

   - What the library holds, and why every change regenerates its report
   - How to review and accept a screen a user shared
   - How to build screens on your own machine
   - How to remove a screen, or undo an accepted one

   **Prerequisites:** a deployment that shows the CANOPY panel (see
   :doc:`set-up`), kept in git, as ``osprey init`` sets it up. The examples
   use ``~/my-assistant`` for the deployment.

The library and its report
--------------------------

``web/canopy/library`` holds:

- ``screens/``: one ``<id>.screen.json`` per screen, and the images the
  screens show. A screen's id is its path below ``screens/``, such as
  ``sr/rf/overview``.
- ``LIBRARY-REPORT.md`` and ``LIBRARY-REPORT.json``: the **report**. CANOPY
  generates it from the screens. It lists, per screen, the channels it can
  write, the commands it can run, and the displays and web addresses it can
  open. It is what a reviewer reads: the diff of ``LIBRARY-REPORT.md`` shows
  what a change lets people do to the machine.
- ``navigation.json``, optional: the order and grouping of the screens in the
  viewer's sidebar (see :ref:`canopy-library-navigation`).

Nothing else belongs in that directory, and ``osprey build`` refuses any other
entry by name. Screens a tool generates on the host stay out of git and are
served beside the committed ones as a screen set
(:ref:`canopy-library-screen-sets`).

One rule keeps the two honest: **every change to the screens is one commit
together with the regenerated report**. ``osprey build`` checks that the report
still matches the files before it builds anything, and the image build has
CANOPY recompute the report and compare.

A deployment made from the ``demo`` preset starts with the example facility's
screens, filed by machine area and listed in the sidebar in the order of the
library's ``navigation.json``:

- ``facility/overview``: a plan of the machine that opens each part's screen.
- ``injector/``: ``gtl/gtl``, ``booster/booster`` and ``bts/bts``.
- ``storage-ring/``: ``orbit-feedback``, ``rf-phoebus/storage-ring-rf``,
  ``vacuum-caqtdm/storage-ring-vacuum`` and ``sectors/sector-01`` to
  ``sectors/sector-12``.

They are a starting point to replace with your facility's own.
``rf-phoebus/storage-ring-rf`` is a Phoebus display that PyDMConverter
converted from the Display Builder files (``.bob``) in
``web/canopy/sources/storage-ring/rf-phoebus``, beside the library.
``vacuum-caqtdm/storage-ring-vacuum`` is a caQtDM display converted the same way
from the ``.ui`` files in ``web/canopy/sources/storage-ring/vacuum-caqtdm``.
After editing those, convert them again and regenerate the report (:ref:`canopy-library-report`):

.. code-block:: bash

   python -m pydmconverter web/canopy/sources web/canopy/library/screens bob --target react --override
   python -m pydmconverter web/canopy/sources web/canopy/library/screens ui --target react --override

.. warning::

   ``osprey init --force`` replaces the deployment's ``web/`` directory, the
   library included. Commit the library first.

Accept a screen a user shared
-----------------------------

This section describes the review on the host. If your deployment reviews
changes to its library as merge requests or pull requests, users can share
from the chat instead: the agent opens a request for the draft and you review
it on the forge. See :doc:`/how-to/apps/build-a-screen-by-chat`.

A user asks the agent to share a screen. The agent's ``request_push`` files a
**push request** in that user's own data: the screen, every screen and image
it needs, where it should go, and a note. Nothing is published yet. The user
gets a request id and passes it to you.

You review it on the host, from inside the deployment, as the user who owns
``web/canopy/library``. Do not use ``sudo``: under Docker, put that user in the
``docker`` group instead. The review runs under the deployment's container
runtime, Docker or rootless podman. A rootless podman host must use cgroup v2
with the ``memory`` and ``pids`` controllers delegated to that user. Anywhere
else podman starts a container without its memory and process limits (on
cgroup v1 it drops both), so the review refuses to run there.

.. code-block:: bash

   cd ~/my-assistant
   python -m osprey.integrations.canopy.push list                      # every pending request
   python -m osprey.integrations.canopy.push show bob/0123456789abcdef  # the review

``show`` checks the request again from scratch, because nothing a user sends is
trusted, and prints the review. Read all of it:

- the files that would land, and whether any would **replace** a library file;
- what the new screens can do: channels they write, commands they run,
  displays and addresses they open;
- what changes for screens already in the library;
- every other piece of text in the screens, so nothing hides in a label;
- on the last line, a **digest** that stands for exactly this request against
  the library as it is now.

If you agree, accept it with that digest and your name. ``--reviewer`` must be
a user allowed to edit the deployment, such as one on the admin tier. It is
recorded as your word, not checked like a password.

.. code-block:: bash

   python -m osprey.integrations.canopy.push accept bob/0123456789abcdef \
       --reviewer carol --digest <the digest show printed>

Add ``--replace`` when the review said a file would be replaced. If the
request or the library changed since ``show``, ``accept`` refuses: run
``show`` again. ``accept`` writes the files and the regenerated report into
the library, then prints the commands that finish the job: the ``git``
commands for one commit of the library, and how this deployment builds. Run
them.

If you do not agree, reject it with a reason the user can act on:

.. code-block:: bash

   python -m osprey.integrations.canopy.push reject bob/0123456789abcdef \
       --reviewer carol --reason "writes SR:RF:PHASE:SP without a confirmation"

Both decisions are logged in ``var/canopy/push-log.jsonl``. From another
directory, put ``--repo ~/my-assistant`` before the verb.

.. note::

   In this release the CANOPY payload carries no screen-format specification,
   so the review cannot check a screen against the format's schema. ``show``
   and ``accept`` say so in a ``spec_unavailable:`` line. Everything the review
   lists about writes and commands is computed all the same; the schema part is
   your reading alone.

If ``accept`` is interrupted, the library no longer matches its report, and
``osprey build``, ``show`` and ``accept`` refuse until you repair it. The
refusal lists the files that differ and prints two ways out: discard the
half-written files, or keep them and regenerate the report. Follow it.

.. _canopy-library-dev-server:

Build screens on your own machine
---------------------------------

A developer can edit the library directly, with Claude Code and a CANOPY server
on their own machine. No OSPREY stack runs: channels show mock values, so a
screenshot shows the layout, not the machine.

1. Install the CANOPY and PyDMConverter wheels that ``osprey build`` copied
   into the render (``build/canopy-*.whl`` and ``build/pydmconverter-*.whl``) into
   a fresh virtual environment, with the browser for screenshots. Use exactly
   these: the image build recomputes the report with the same CANOPY.

   .. code-block:: bash

      python3 -m venv ~/canopy-dev/venv
      ~/canopy-dev/venv/bin/pip install "<canopy wheel>[mcp]" <pydmconverter wheel>
      ~/canopy-dev/venv/bin/python -m playwright install chromium

2. Install the agent's skill into a scratch project, and make an access token
   that only you can read:

   .. code-block:: bash

      ~/canopy-dev/venv/bin/python -m canopy_mcp.skill install ~/canopy-dev/project
      (umask 077 && python3 -c 'import secrets, sys; sys.stdout.write(secrets.token_urlsafe(32))' > ~/canopy-dev/access.key)

3. Start the server on the library of the source tree:

   .. code-block:: bash

      umask 022                    # screen files readable by all, writable by you
      unset CANOPY_PUSH_DIR        # this server takes no push requests
      CANOPY_ACCESS_TOKEN_FILE="$HOME/canopy-dev/access.key" \
      CANOPY_DRAFTS_DIR="$HOME/my-assistant/web/canopy/library" \
      CANOPY_VIEWER_DIST="$HOME/my-assistant/build/canopy_payload/viewer" \
      CANOPY_VIEWS_DIR="$HOME/canopy-dev/views" \
      CANOPY_CACHE_DIR="$HOME/canopy-dev/cache" \
      CANOPY_PV_MODE=mock \
      CANOPY_BROWSER_SANDBOX=1 \
      ~/canopy-dev/venv/bin/python -m canopy_mcp --http --port 8765

   ``CANOPY_DRAFTS_DIR`` makes the library the store the tools write to.
   ``CANOPY_VIEWS_DIR`` keeps saved views out of it, since the library holds
   only screens and its report. ``CANOPY_CACHE_DIR`` does the same for the
   listing of the screens the server keeps between runs: without it the
   server writes that file to ``.cache/`` inside the store it serves, and a
   library that holds a ``.cache`` directory is refused by the report check
   and by ``osprey build``. If you started the server without it, delete
   ``web/canopy/library/.cache`` before you regenerate the report.

4. Register the server with Claude Code, export the token, and start Claude
   Code in ``~/canopy-dev/project``. The single quotes store the placeholder,
   not the token:

   .. code-block:: bash

      claude mcp add -s local --transport http canopy-dev http://127.0.0.1:8765/mcp \
          --header 'X-Canopy-Access: ${CANOPY_DEV_ACCESS:-}'
      export CANOPY_DEV_ACCESS="$(cat ~/canopy-dev/access.key)"

   Now build, port and check screens with the agent; the skill tells it how.

5. Regenerate the report (next section), read its diff, and commit the library
   alone:

   .. code-block:: bash

      git -C ~/my-assistant add -- web/canopy/library
      git -C ~/my-assistant status --ignored -- web/canopy/library   # nothing may be ignored
      git -C ~/my-assistant commit -m 'canopy: add sr/rf overview' -- web/canopy/library

   A file git ignores would be missing from the commit but present in the
   image; the ``status --ignored`` line catches it.

6. Build. For a deployment that builds its images locally, run ``osprey
   build`` and then ``osprey up``. For one that pulls them from a registry,
   push the commit, let the pipeline build the images, then run ``osprey up``.

.. _canopy-library-report:

Regenerate the report
---------------------

Run this after every change to the screens, and after every CANOPY upgrade
even when no screen changed, because a newer CANOPY may compute the report
differently:

.. code-block:: bash

   ~/canopy-dev/venv/bin/python -m canopy_mcp.report ~/my-assistant/web/canopy/library --served-at library --write

Use a virtual environment built from the wheels of the payload the deployment
builds with (step 1 above): a report written by another CANOPY version can fail
the image build. Regenerating makes the report vouch for whatever is in the
library, so look at the files first. Then read the diff of
``LIBRARY-REPORT.md`` and commit it with the screens as in step 5. An empty
diff needs no commit.

Remove, restore or undo a screen
--------------------------------

There is no push command for these. Each is a change to the source tree: make
it with git, regenerate the report, commit and build as above.

.. code-block:: bash

   # remove a screen
   git -C ~/my-assistant rm -- web/canopy/library/screens/sr/rf/view.screen.json
   # bring one back as it was at an earlier commit
   git -C ~/my-assistant restore --source=<sha> -- web/canopy/library/screens/sr/rf/view.screen.json

Read the report diff before you commit: a screen that opened the one you
removed now lists a reference that no longer resolves.

To undo an accepted request, revert its commit. Revert several one at a time,
newest first. Every library commit rewrites the report, so reverting an older
one stops on a conflict in the two report files. Put the committed report
back each time, and regenerate it once at the end:

.. code-block:: bash

   git -C ~/my-assistant revert --no-commit <accept commit>
   git -C ~/my-assistant checkout HEAD -- web/canopy/library/LIBRARY-REPORT.json web/canopy/library/LIBRARY-REPORT.md
   # ...repeat both lines for each commit, then:
   git -C ~/my-assistant revert --quit
   git -C ~/my-assistant status       # every screen you are rolling back is staged

Then regenerate the report, commit the library and build. A conflict in a
screen file means a later commit changed that screen: decide what it should
hold and ``git add`` it before the next revert. Going back to an older image
is not a rollback: the next build ships what git holds.

.. _canopy-library-navigation:

Order the sidebar
-----------------

Without further input the viewer's sidebar shows the library as its folder
tree. To choose the order, the names and the grouping yourself, write
``web/canopy/library/navigation.json``, beside ``screens/``:

.. code-block:: json

   [
     {"screen": "library/overview", "label": "Start here"},
     {"label": "Magnets", "screen": "library/magnets/all", "children": [
       {"screen": "library/magnets/sector-1", "label": "Sector 1"},
       {"screen": "library/magnets/sector-2", "label": "Sector 2"}
     ]}
   ]

The file is a list of entries. A leaf names a screen as ``library/<id>``, with
an optional ``label``. A group has a ``label`` and ``children``, and may name a
``screen`` of its own, which its name then opens. An entry takes no other key.
Commit the file like any other change to the deployment; it is not part of the
report, so changing it alone needs no regenerated report.

``osprey build`` reads the file and refuses a library whose navigation the
viewer would not draw as written: a file that is not a JSON list of such
entries, one over 256 KiB, nested deeper than 8 levels or holding more than
2000 entries, a label over 120 characters, or a ``screen`` the library does not
hold. The file has to be a regular file; a symlink or a directory of that name
is refused. An entry may name a screen of a
:ref:`screen set <canopy-library-screen-sets>`; the build holds it to the
set's directory.

.. _canopy-library-screen-sets:

Serve screens the host generates
--------------------------------

Some screens are written by a tool, not by a person: one per rack, per
device or per channel group, generated from the facility's own data, in the
thousands, and regenerated whenever that data changes. Such a set does not
belong in git or in the image. Keep it in a directory on the host and declare
it in the profile as a **screen set**:

.. code-block:: yaml

   config:
     web.panels.canopy.screen_sets:
       generated: var/canopy/generated
     web.panels.canopy.home_screen: generated/home/overview

Each entry maps a folder name to a directory, relative to the repository root
or absolute. Every web terminal that shows CANOPY binds the directory
read-only as ``screens/<folder>/`` of its library, so the file
``var/canopy/generated/home/overview.screen.json`` is the screen
``generated/home/overview``: in the sidebar, as a home screen, in
``navigation.json`` and in a facility collection, like a committed one. A terminal
sees a regenerated set without a restart. A path under ``var/`` is already
outside git in a deployment ``osprey init`` set up; ignore any other
directory inside the repository yourself.

The folder name is one name, and the committed library must not hold
``screens/<folder>``: the build refuses a set that would hide committed
screens. The directory must lie outside ``web/canopy/library``.

``osprey build`` and ``osprey validate`` judge ``home_screen`` and
``navigation.json`` against the committed library and the declared sets
together, and ``osprey build`` judges the screens of the facility collections
the same way. On a machine that does not hold a set's directory, such as a
laptop or a CI runner, an entry of that set cannot be judged; the build goes
through and names what it left unjudged in a warning. On the host, where the
directory exists, a missing screen is refused like any other. ``osprey up``
creates a missing directory empty and warns that the set holds no screen, so
the terminals start before the set was ever generated.

Three things stay with you:

- Generating the set, and regenerating it, is your tool's job. OSPREY reads
  the directory and never writes into it.
- The report does not cover a set, and neither does review of a shared
  screen. Nobody reads the diff of a generated set, so what its screens can
  write is decided by the generator. Every write from a screen still passes
  the writes gate of the user's project (:ref:`canopy-write-from-a-screen`).
- A set is served in the web terminals. ``osprey web`` on your own machine
  shows the committed library only.

Facility collections
--------------------

A **collection** opens several screens and tools together in one view. The
deployment's own collections are JSON files in ``web/canopy/collections``,
one ``<id>.json`` each, and every user sees them read-only. ``osprey build``
and the image build fail on a collection that names a screen neither the
library nor a :ref:`screen set <canopy-library-screen-sets>` holds. The image
holds no set, so the image build leaves a set's screens to ``osprey build``
on the host and says how many it left. The format is CANOPY's own; see its
documentation on collections. The ``demo`` preset ships one,
``demo``, which opens by default: the overview, orbit feedback,
and Trace, the correlation plot and the waveform view, each already showing
channels of the example facility.

When the build refuses the library
----------------------------------

``osprey build`` refuses a library, with one line per problem and its fix,
when:

- the report is missing, or no longer matches the files (the line lists every
  file added, changed or missing);
- the report was written in a format this OSPREY release does not read;
- the library holds something other than screens, images, the report and
  ``navigation.json``: a
  symlink, a dotfile, a leftover ``.*.tmp`` file, two names that differ only
  in case, or an SVG (SVG is markup a browser runs; convert it to a raster
  image);
- ``navigation.json`` is not a navigation the viewer draws as written, or
  names a screen that neither the library nor a screen set on this machine
  holds (see :ref:`canopy-library-navigation`);
- a facility collection names a screen that neither the library nor a
  screen set on this machine holds;
- a screen set is named like a folder the committed library holds under
  ``screens/`` (see :ref:`canopy-library-screen-sets`);
- a file is not readable by other users, or is writable by them. The refusal
  prints the ``chmod -R o+rX,o-w`` command that fixes it.

.. seealso::

   :doc:`index`
      The CANOPY panel: turning it on, writes, the agent, upgrades.

   :doc:`../deploy-a-facility`
      The deployment repository, its image source and the build pipeline.
