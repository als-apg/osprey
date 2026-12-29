.. _canopy-set-up:

Set Up and Run CANOPY
=====================

For the person who deploys: turn the panel on, build the payload it needs,
size the host and upgrade.

**Prerequisites:** a deployment built with ``osprey build`` (see
:doc:`../deploy-a-facility`).

Turn it on
----------

OSPREY does not build CANOPY. It takes a ready-made **payload**: a directory
with CANOPY's Python packages and web pages, built from the canopy repository.

1. **Build the payload** with the canopy repository's
   ``scripts/build-payload.sh`` (its ``--help`` lists the inputs). Build it at
   the commits this OSPREY release was tested against, which this command
   prints with everything else the build needs:

   .. code-block:: bash

      python -m osprey.integrations.canopy --pins

   A payload built at any other canopy or PyDMConverter commit stops the
   build. :ref:`canopy-build-payload` walks through it from the public
   repositories.

2. **Name the payload** in the deployment's ``.env``:

   .. code-block:: text

      OSPREY_CANOPY_PAYLOAD=/srv/canopy/payload

3. **Add the panel to** ``profile.yml``. A deployment made from the
   ``demo`` preset already has it, and the web terminal opens on
   it at the example facility's ``facility/overview``: skip this step. For any
   other profile, add ``canopy`` to ``web_panels``, its three skills to
   ``skills``, and the build step that copies the payload into the deployment:

   .. code-block:: yaml

      web_panels:
        - canopy
      skills:
        - canopy-panel-builder   # build and check screens
        - canopy-operator        # open and arrange what the panel shows
        - canopy-screens         # which screen shows which device
      lifecycle:
        pre_build:
          - name: canopy-payload
            timeout: 30
            run: '"{python}" -m osprey.integrations.canopy.stage'

4. Run ``osprey build`` and ``osprey up``. The **SCREENS** panel is in the
   sidebar.

If ``OSPREY_CANOPY_PAYLOAD`` is unset, the build leaves the panel and its
skills out and says so in one line. To leave the panel out of one tier, list
``canopy`` under ``exclude.web_panels`` and the three skills under
``exclude.skills`` (see :doc:`../build-profiles`).

.. _canopy-build-payload:

Build the payload from public sources
-------------------------------------

Every input is public on GitHub, in the ``als-apg/canopy-osprey-mirror-*``
repositories:

- ``canopy-osprey-mirror-canopy``: CANOPY, and the builder,
  ``scripts/build-payload.sh``.
- ``canopy-osprey-mirror-pydm-converter-tool``: PyDMConverter.
- ``canopy-osprey-mirror-screen-runtime``: the screen viewer.
- ``canopy-osprey-mirror-react-trace``: Trace.
- ``canopy-osprey-mirror-sdk-js``: the JavaScript SDK. Its release carries
  the packs the build installs.

A mirror's default branch is not the pin. Build each repository at the
commit ``--pins`` names, never a branch head.

The build needs git, Node.js, pnpm **11.1.1** exactly (the version the
commits' ``packageManager`` names; the builder refuses any other pnpm on
``PATH``), uv, python3 and curl.

1. Print the pins from an OSPREY clone. This runs with a bare ``python3``,
   before anything is installed:

   .. code-block:: bash

      python3 src/osprey/integrations/canopy/proven.py --pins > pins
      pin() { sed -n "s/^$1=//p" pins; }

   Each repository has a ``<name>=<commit>`` and a ``<name>.mirror=<url>``
   line. ``builder`` is the canopy commit whose ``build-payload.sh`` runs
   (on branch ``builder.branch``). ``SDK_PACKS`` and ``pnpm`` are the
   build's settings. ``canopy.version`` and ``PyDMConverter.version`` are the
   versions the build is expected to give the two wheels.

2. Clone the mirrors in full, with their tags: the builder refuses a shallow
   clone, and derives each wheel's version from the tag reachable from its
   pin. The canopy clone is the builder: check out ``builder`` there, and the
   build takes the canopy pin from the same clone by ``CANOPY_SHA``:

   .. code-block:: bash

      for name in PyDMConverter canopy-screen-runtime react-trace canopy-sdk-js; do
        git clone "$(pin "$name.mirror")" "$name"
      done
      git clone "$(pin builder.mirror)" canopy
      git -C canopy checkout --detach "$(pin builder)"

3. Build. Every repository is built at the commit named here, whatever is
   checked out:

   .. code-block:: bash

      PYDM="$PWD/PyDMConverter" PYDM_SHA="$(pin PyDMConverter)" \
      RT="$PWD/canopy-screen-runtime" RT_SHA="$(pin canopy-screen-runtime)" \
      SDK="$PWD/canopy-sdk-js" SDK_SHA="$(pin canopy-sdk-js)" \
      SDK_PACKS="$(pin SDK_PACKS)" \
      TRACE="$PWD/react-trace" TRACE_REF="$(pin react-trace)" \
      CANOPY_SHA="$(pin canopy)" \
        bash canopy/scripts/build-payload.sh /srv/canopy/payload

   ``SDK_PACKS`` is the SDK release URL; the builder fetches its packs and
   checks them against the release's ``SHA512SUMS``. Check the result:
   ``canopy_version`` and ``pydm_version`` in the payload's ``STAGED.json``
   equal ``canopy.version`` and ``PyDMConverter.version``. If the build
   reports that no tag is reachable from a pin, fetch the tags from that
   repository's mirror (``git -C <clone> fetch --tags``) and build again.

4. Set ``OSPREY_CANOPY_PAYLOAD=/srv/canopy/payload`` in the deployment's
   ``.env``. ``osprey build`` refuses a payload whose Trace would send its
   requests to the site root instead of to CANOPY, as one from a builder
   older than ``builder`` does: rebuild it with the pinned builder.

5. Install OSPREY from its clone **editable**, and build and start with
   ``--dev``, so the images carry that checkout rather than a PyPI release:

   .. code-block:: bash

      pip install -e <osprey-clone>
      osprey build --dev
      osprey up --dev

   A non-editable install of an unreleased checkout cannot be pinned, and
   ``osprey build`` stops with *Cannot pin osprey-framework*.

The ``demo`` preset seeds an archive on the first ``osprey up``; size the
host for it (:ref:`archive size <demo-archive-size>`).

Settings
--------

The panel's optional settings are flat keys under ``config:``, for example the
screen CANOPY opens first and the channel Trace starts with:

.. code-block:: yaml

   config:
     web.panels.canopy.home_screen: facility/overview
     web.panels.canopy.trace_default_query: pv=SR:DIAG:BPM:03:POSITION:X&range=-1h

``osprey build`` refuses a ``home_screen`` the library does not hold. Screens
that a tool on the host generates, and that are too many or change too often
to commit, are served beside the library as a
:ref:`screen set <canopy-library-screen-sets>`. Every key
is in :ref:`the configuration reference <config-web-panels-canopy>`.

Size the host
-------------

Each CANOPY takes about 270 MiB, and one runs for every login whose tier shows
the panel, whether or not the tab is open. The agent's screenshot tool starts
a headless browser that adds up to 450 MiB while it is in use.
``web.panels.canopy.vole_bytes_max`` caps the live-value buffers of one
CANOPY, and ``web.panels.canopy.max_array_elements`` the longest waveform it
passes on to a screen: 100,000 elements unless set, and a longer waveform is
shown cut to that length. For a wall display that many people watch, use one
shared card: ten users on one screen are ten sets of subscriptions on the
control system.

.. _canopy-upgrading:

Upgrade CANOPY
--------------

A CANOPY upgrade is an OSPREY upgrade plus a new payload:

1. Upgrade OSPREY to a release tested against the new CANOPY, and read its
   pins with ``python -m osprey.integrations.canopy --pins``.
2. Build a new payload at those commits and point ``OSPREY_CANOPY_PAYLOAD`` at
   it.
3. Regenerate the library's report with the new CANOPY and commit it, even if
   no screen changed (:ref:`canopy-library-report`).
4. Run ``osprey build`` and ``osprey up``.

The rebuild restarts every terminal and ends open agent sessions, so announce
it. Personal stores, saved views and pending push requests live in the users'
agent data and are kept.

To go back, keep the old payload directory: install the OSPREY release it was
built for, point ``OSPREY_CANOPY_PAYLOAD`` at it again, revert the report
commit of step 3, and rebuild.

.. seealso::

   :doc:`share-screens`
      Add, review, remove and roll back shared screens.

   :ref:`The configuration reference <config-web-panels-canopy>`
      Every ``web.panels.canopy`` key.
