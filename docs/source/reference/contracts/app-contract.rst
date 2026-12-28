.. _reference-app-contract:

=========================
The Application Contract
=========================

An application relies on names OSPREY may change. So that such a change stops an app at
the build, not while it runs, the app declares in its ``app.yml``, with ``contract: N``,
the version of the application contract it is written for, and OSPREY refuses any
manifest whose number differs from the one it implements: contract **1**, the value of
``osprey.apps.contract.APP_CONTRACT``.

What the contract covers
========================

One number covers four layers. The list is exhaustive: what this page does not list is
not promised.

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Layer
     - What it holds
     - Where it is defined
   * - Manifest
     - The keys of ``app.yml``, with their types; the frontmatter keys of an app's
       ``agents/<name>.md``
     - ``osprey.apps.manifest.AppManifest``; ``osprey.apps.agents.AppAgent``
   * - Python
     - The names of ``osprey.apps.sdk.__all__``, ``osprey.apps.sdk.testing.__all__``
       and ``osprey_facility.kinds.__all__``; the public modules of
       ``osprey_connectors``
     - The ``osprey-framework`` package (``osprey.apps.sdk``), the ``osprey-facility``
       package (``osprey_facility.kinds``) and the ``osprey-connectors`` package
   * - Panel
     - The panel rules; the exports of ``page-ready.js``; the ``osprey-*`` primitive
       classes; the design tokens; the ``type`` of each ``osprey-*`` message the
       terminal posts to a panel
     - ``osprey.interfaces.design_system.panels.validator``;
       ``/design-system/js/page-ready.js``, ``/design-system/css/primitives.css`` and
       ``/design-system/css/tokens.css`` as the web terminal serves them;
       ``panel-iframe-sync.js``, the web terminal's own script
   * - Process
     - The headers an app's server receives (``X-Osprey-Owner``,
       ``X-Osprey-Session``, ``X-Osprey-Caller``, ``X-Launch-Token``); the ``OSPREY_*``
       environment variables handed to its container and tool server
     - ``osprey.apps.contract.APP_HEADERS``; ``osprey.apps.projection.APP_ENVIRONMENT``

The ``OSPREY_*`` variables are ``OSPREY_APP_BIND``, ``OSPREY_APP_CONFIG``,
``OSPREY_APP_CORPORA``, ``OSPREY_APP_NAME``, ``OSPREY_APP_PORT``,
``OSPREY_APP_STATE_DIRS``, ``OSPREY_AUDIT_IDENTITY``, ``OSPREY_CONFIG``,
``OSPREY_CONTROL_CONTEXT_TREE``, ``OSPREY_EXECUTION_MODE`` (``readonly`` in a
``reads_target`` container), ``OSPREY_GUARDED_RUN_DIR``, ``OSPREY_QMD_<NAME>_URL``,
one per corpus a container declares, ``OSPREY_SESSION_ID`` (inherited by the tool
server from the agent's session), ``OSPREY_SPOOL_DIR``, ``OSPREY_TERMINAL_ACCEPT_ROSTER_SECRETS``,
``OSPREY_TERMINAL_ROSTER_OWNERS`` and ``OSPREY_TERMINAL_SECRET_<user>``, one per roster
user of a panel grant. Names an app declares under ``env:`` are its own.

Not promised:

- environment variables without the ``OSPREY_`` prefix (``CONFIG_FILE``,
  ``EPICS_CA_*``, ``TZ``, ``<APP>_LAUNCH_TOKEN``);
- mount paths and the shape of mounted files;
- the template context of a container's compose fragment;
- underscore-led modules.

Container roles
===============

A container states what it does to the control system with one of two keys of
``app.yml``. Each is false by default, needs ``runtime: osprey``, and a container sets
at most one of them.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - What the container is given
   * - ``containers.<key>.drives_target``
     - The connection to the control system and what an owned write is judged by:
       the deployment's config with the login→tier map, the control-context tree and
       the guarded-run directory. Its writes are judged per login.
   * - ``containers.<key>.reads_target``
     - The connection to the control system, in a read-only run: the deployment's
       config without the login→tier map, and the control-context tree, from which
       ``owner_target`` answers the machine a request's login is on. It holds no
       guarded-run directory. Every write it makes through a connector is refused
       as ``readonly_run``, whatever the tier or switch say. On the compose bridge
       it reaches a co-deployed simulator or stand-in by its service name, and
       Channel Access through the target's name server; when none can be derived
       it starts without one.

A container that sets neither is not connected to the control system.

The bump rule
=============

Removing, renaming or retyping anything this page lists, or changing what it means,
raises the number by one in the same change. Adding does not. A rule that newly refuses
something an app could do before is a breaking change. The change adds its row to the
`History`_. The rule is the one :doc:`facility-json` follows for its header.

The refusal
===========

``osprey build``, ``osprey app check`` and ``osprey validate`` read the number before
anything else in the manifest. A mismatch is the only finding reported for that
manifest, beside the profile's own errors. The line names the file, then
``contract:``, then one of four forms, each followed by this page's address:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Declared
     - Message
   * - Nothing
     - ``not declared; this OSPREY implements contract N. Add "contract: N" to app.yml.``
   * - Not an integer
     - ``<value> is not an integer; this OSPREY implements contract N. Add "contract: N"
       to app.yml.`` ``contract: true``, ``contract: 1.0`` and ``contract: "1"`` are
       not integers; the message shows them as ``True``, ``1.0`` and ``'1'``.
   * - Lower
     - ``the app is written for contract M; this OSPREY implements N. Update the app to
       contract N.``
   * - Higher
     - ``the app is written for contract M; this OSPREY implements N. Upgrade OSPREY.``

For an installed app the file named is ``<module path>/app.yml (installed by <dist>
<version>)``.

What holds the contract
=======================

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Held by a test
     - Held by review
   * - Every manifest key keeps its name and type; every agent frontmatter key, SDK
       name, ``kinds`` name, ``page-ready.js`` export, primitive class, panel message
       type, header and ``OSPREY_*`` variable is still there
     - The ``osprey_connectors`` modules; the token names; the signature and meaning of
       a name that stays; a stricter rule

The build's import check
========================

``osprey build`` and ``osprey app check`` refuse an app that imports OSPREY outside the
modules above (rule ``import_boundary``), imports from them a module that does not
exist (``import_missing_module``) or a name its module does not define
(``import_missing_name``), or has a relative import that leaves its package
(``relative_import_escape``). A source file that does not parse cannot be checked and
is refused too (``unreadable_source``). They judge the packages installed where the
build runs. A release image pins ``osprey-framework`` to the build's version but
resolves ``osprey-connectors`` and ``osprey-facility`` from the index, the newest the
framework admits, so an app can still fail at start in an image whose packages differ
from those the build judged.

History
=======

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Number
     - What it broke
   * - 1
     - Every app: ``contract`` is a required key of ``app.yml``.
       ``osprey.apps.sdk`` no longer exports ``closed_orbit_models``,
       ``model_members``, ``Member``, ``ModelMembers``, ``prewrite_verdict``
       and ``WriteVerdictView``; ``model_response_matrix`` and
       ``ResponseMatrix`` stay.

Before contract 1
-----------------

These changes broke apps before the number existed, each in the release named:

- ``require.one_of`` accepts readback names only (2026.11.0).
- Hook code in an app is refused (2026.11.0).
- A panel must load ``page-ready.js`` and call ``markPageReady()``; a missing
  ``theme-boot.js``, a missing fonts link and raw hex colours are refused (2026.11.1).
- ``single_user_alias`` is removed; ``roster_grant: {}`` names the one operator
  (2026.11.1).
- The measurement-kinds module moved out of the framework to
  ``osprey_facility.kinds`` (2026.12.0; the module ships in ``osprey-facility``
  2026.11.0).
