.. _reference-profile:

===========================
Build Profile — profile.yml
===========================

Every key a build profile's ``profile.yml`` accepts, what the build does with
it, and what the deployment does with the result. For what a profile *is* and
how to write one — the concepts, the worked walkthrough, ``extends``
composition, and troubleshooting — see :doc:`/how-to/build-profiles`.

Profile YAML reference
======================

.. list-table::
   :header-rows: 1
   :widths: 22 12 14 52

   * - Field
     - Type
     - Default
     - Description
   * - ``name``
     - string
     - *required*
     - Human-readable profile name. It is display text only; no container,
       volume or image is named from it.
   * - ``project_name``
     - string
     - *required*
     - The deployment's name on a host. It names the compose project, its
       volumes (``<project_name>_<volume>``), the ``:local`` images, the web
       containers and the login renders (``<project_name>-<name>``).
       ``osprey init`` writes it from the folder name, normalized to a valid
       compose project name; after that it is a tracked value, and the folder
       the repository is checked out into plays no part. It must already be a
       valid compose name (lowercase letters, digits, ``-`` and ``_``, starting
       and ending with a letter or digit); the build refuses any other spelling and prints
       the normalized one. A second checkout that runs on the same host as the
       first sets its own value in a variant overlay (see
       :ref:`profile-host-variants`). Changing it renames the deployment, and
       the volumes follow the new name.
   * - ``machine``
     - string
     - ``None``
     - The facility directory of a mounted machine repository, relative to the
       profile directory (e.g. ``vendor/example-machine/facility``). The
       machine facts then come from there, and the deployment's ``facility/``
       keeps only ``knowledge/``, ``ariel/`` and ``benchmarks/``. Must resolve
       inside the repository (see :ref:`profile-self-contained`) and is folded
       into the profile hash; only the root profile may
       state it (see :doc:`/how-to/control-systems/machine-repository`).
   * - ``extends``
     - string
     - ``None``
     - A bundled preset name, or a path relative to this file, to inherit from.
       The parent is deep-merged under this file, recursively; a cycle is
       refused. A login file may not spell it, and an override that would
       give a materialized profile a parent is refused (see
       :doc:`/how-to/build-profiles`).
   * - ``provider``
     - string
     - *required*
     - LLM provider. Names an entry in ``providers.yml``, the catalog beside
       ``profile.yml`` (see :ref:`profile-provider-catalog`). A name that file
       does not declare is refused, and the message lists the names it does.
       The build aborts if none is set.
   * - ``model``
     - string
     - ``None``
     - A model id the provider serves. Omitted: the provider entry's
       ``default_model``.
   * - ``channel_finder_mode``
     - string
     - ``None``
     - Channel finder pipeline (``hierarchical``, ``middle_layer``,
       ``in_context``, ``graph``). ``graph`` searches the deployment's graph
       store instead of a channel database, so it needs a ``services.graphdb``
       block (see :ref:`profile-graph-mode`).
   * - ``connector``
     - string
     - *from preset*
     - Control-system connector (``virtual_accelerator``, ``epics``, …).
       Shorthand for ``config: {control_system.type: ...}``, so it can be
       set from the command line as ``--set connector=epics``. Setting both
       spellings on one command line is an error rather than a silent
       last-one-wins; a custom connector is still addressed by its dotted
       module path under ``config``.
   * - ``port_base``
     - integer
     - absent
     - Shorthand for ``config: {deployment.port_base: ...}``, the first port of
       the deployment's thousand-port block (see :ref:`reference-ports`). It
       must be an integer the port layout accepts. When ``config:`` also sets
       ``deployment.port_base``, dotted or nested, even in a child profile,
       this value wins without a warning.
   * - ``web_panels``
     - list
     - ``[]``
     - Panels the web workspace offers beside the terminal. A framework
       panel is named by its id; your own is a list entry plus its address
       under ``config:`` (``web.panels.<id>.url`` and its siblings).
   * - ``default_panel``
     - string
     - ``None``
     - Panel id the web terminal opens on. Must be an entry in
       ``web_panels``, a panel every render serves, or the panel of an
       application the login shows. Renders ``web.default_panel``.
   * - ``panel_presets``
     - mapping
     - ``{}``
     - Named web-terminal layouts, as label to dock layout: a tile
       ``{tabs: [<panel id>], size?}`` or a split
       ``{split: row|column, items: [...]}``, never naming the terminal. A tile
       holds one panel, so ``showing`` may be omitted, and a tile naming several
       fails the build. The
       ``label: [ids]`` list form fails the build with the layout to write.
       Renders ``web.presets``.
   * - ``config``
     - mapping
     - ``{}``
     - Dot-notation settings for the generated ``config.yml``. A materialized
       profile carries the whole block its preset ships, so this is where the
       deployment's declarative configuration is read and edited. A handful of
       keys are the build's to write rather than yours; spelling one here is
       refused (see :ref:`profile-derived-keys`).
   * - ``exclude``
     - mapping
     - ``{}``
     - Entries to subtract from what this profile would otherwise bring
       (see :ref:`profile-exclude`).
   * - ``hooks`` / ``skills`` / ``agents`` / ``output_styles``
     - list
     - ``[]``
     - Built-in artifacts to install. Your own files go in the matching
       convention directory instead.
   * - ``mcp_servers``
     - mapping
     - ``{}``
     - MCP server definitions to inject (see :ref:`profile-mcp-servers`).
   * - ``services``
     - mapping
     - ``{}``
     - Container services the deployment runs (see :ref:`profile-services`).
   * - ``deploy_services``
     - boolean
     - ``true``
     - ``false`` marks an attached project: one that uses a services stack
       another OSPREY project on the same host deploys. Its service sections
       are still parsed and validated, but the build scaffolds no
       ``services/`` directory and writes no ``services.*`` blocks.
   * - ``deploy``
     - mapping
     - absent
     - Where the project is built, pushed and run: ``ci``, ``host``,
       ``registry``, ``image_source`` and ``external_projects``.
       ``osprey scaffold ci`` renders the CI files from
       it. When the profile configures web terminals, the build also writes
       its image source, and its registry URL when ``config:`` names none, into
       the rendered config the web-terminal stack reads (see
       :doc:`/how-to/deploy-a-facility`).
   * - ``virtual_accelerator``
     - mapping
     - absent
     - Declares a simulator the deployment runs — and, optionally, a
       second copy of it standing in for the live target
       (see :ref:`profile-virtual-accelerator`).
   * - ``va_archiver``
     - mapping
     - absent
     - Declares a stored archive for a simulator: a MongoDB store and a
       recorder the deploy stands up, seeds and records into
       (see :ref:`profile-va-archiver`).
   * - ``dispatch``
     - mapping
     - absent
     - Deploys the event dispatcher and its workers
       (see :ref:`profile-dispatch-block`).
   * - ``bluesky``
     - mapping
     - absent
     - Deploys the Bluesky stack (see :ref:`profile-bluesky`).
   * - ``bluesky_web``
     - mapping
     - absent
     - Deploys the ``bluesky-web`` sidecar that serves the ``plan``,
       ``results`` and ``health`` panels. Its one key, ``port``, defaults to
       the port layout's ``bluesky_web`` slot (see :ref:`reference-ports`).
   * - ``optimizer``
     - mapping
     - absent
     - Deploys the optimizer service and its Redis job store
       (see :ref:`profile-optimizer`).
   * - ``optimizer_web``
     - mapping
     - absent
     - Deploys the ``optimizer-web`` sidecar that serves the ``optimizer``
       panel and relays its writes to the optimizer service; needs an
       ``optimizer:`` block. Its one key, ``port``, defaults to the port
       layout's ``optimizer_web`` slot (see :ref:`reference-ports`).
   * - ``change_proposals``
     - mapping
     - absent
     - Deploys the ``change-proposals`` service, which turns the settings
       changes the admin accepted into one pull request on the deployment's
       repository (see :ref:`profile-change-proposals`).
   * - ``nextcloud_bridge`` / ``gchat_bridge`` / ``teams_bridge`` / ``slack_bridge``
     - mapping
     - absent
     - Deploys one chat bridge, which hands messages to the event dispatcher,
       so it needs a ``dispatch:`` block. Keys: ``trigger``, a trigger the
       ``dispatch.triggers`` file declares (default ``nextcloud-question``,
       ``gchat-question``, ``teams-question`` or ``slack-question``), and
       ``mentions`` (default ``true``). Credentials are runtime variables,
       never profile keys (see :ref:`how-to-chat-bridges`).
   * - ``artifact_server``
     - mapping
     - ``{}``
     - Overrides merged into the rendered ``artifact_server`` block of
       ``config.yml``: ``host``, ``port``, ``auto_launch`` and ``extension_types``
       (see :ref:`config-artifact-server`).
   * - ``agent_record``
     - mapping
     - embedded backend
     - Where the deployment's agent record is kept, how long, and who reads it.
       Written into the rendered ``config.yml`` under ``agent_record`` (see
       :doc:`/how-to/health-and-monitoring/agent-record`).
   * - ``watchdogs``
     - mapping
     - ``{}``
     - The deployment's watchdogs, by name; each one's files live in
       ``agent/watchdogs/<name>/`` in the repository
       (see :ref:`profile-watchdogs-block`).
   * - ``apps``
     - mapping
     - ``{}``
     - The applications the deployment runs, by name; each one's files live in
       ``apps/<name>/`` beside the profile or in an installed package (see
       :doc:`/how-to/apps/index`). ``apps.<name>.shown`` lists the members
       the application is shown to: ``host``, ``roster``, ``tier:<tier>``, a
       card name, ``user:<id>``; ``[]`` is nobody, and with no line it is
       shown on the host and under ``lists: add``. ``panel_hidden`` and
       ``access`` map members to ``true``/``false`` and to an access set.
       Root profile only; a login file carries no ``apps:``
       (:ref:`how-to-apps-logins`). The tier alone decides writes.
   * - ``lists``
     - string
     - ``add``
     - Login files only: ``add`` lays the login's lists over the deployment's,
       ``own`` takes them from the file alone (see :doc:`/how-to/build-profiles`).
   * - ``lifecycle``
     - mapping
     - ``{}``
     - Commands to run at build phases (``pre_build``, ``post_build``,
       ``validate``).
   * - ``env``
     - mapping
     - ``{}``
     - Variables the deployment needs: ``required``, ``defaults``,
       ``pinned``. ``env.pinned`` lists variables ``.env.shared`` decides and a
       host may not override; a deploy refuses rather than start on a
       contradicting value (see :ref:`deployment-pinned-env`). Same name pattern
       as ``required``, and a machine-minted name cannot be pinned.
   * - ``dependencies``
     - list
     - ``[]``
     - Python packages to install into the project venv.
   * - ``environment``
     - mapping
     - ``{}``
     - Base interpreter the project environment is built from
       (see :ref:`profile-environment`).
   * - ``osprey_install``
     - string
     - ``local``
     - How to install OSPREY in the project venv: ``local``, ``pip``, or a
       PEP 508 spec.
   * - ``python_env``
     - string
     - ``project``
     - Python used by MCP servers: ``project``, ``build``, or an absolute path.
   * - ``provenance``
     - mapping
     - *written*
     - Which preset this profile was materialized from, that preset's hash, and
       the hash of the ``providers.yml`` beside it. Written by the
       materialization; ``osprey validate`` and ``osprey build`` say when that
       preset has changed since (see :ref:`profile-preset-drift`). A
       ``deviation_marker`` key an earlier release read is accepted and
       ignored; ``osprey init --revalidate`` removes it.


Configuration overrides
=======================

The ``config:`` section uses **dot notation** to set any key in the generated
``config.yml``. Nothing is inherited from underneath it: a profile
``osprey init`` materialized carries every key its preset configures, each on
the line that documents it, so reading the block is reading the deployment's
configuration. ``osprey config --defaults`` prints the wider ledger — every key
the framework reads and what it falls back to when no line spells it.

.. warning::

   Always write overrides as **dotted keys**, one per line — never as nested
   YAML. A nested block counts as *one* override whose value replaces the entire
   subtree. ``config: {claude_code: {aliases: {opus: claude-opus-5}}}`` wipes out
   everything else under ``claude_code`` (servers, permissions, …), silently.
   The dotted form ``claude_code.aliases.opus: claude-opus-5`` changes just that
   setting.

.. code-block:: yaml

   # The channel-finder paradigm is a top-level field, not a `config:` key: the
   # build renders `channel_finder.pipeline_mode` and the per-mode pipelines
   # from it, and spelling either under `config:` is refused.
   channel_finder_mode: middle_layer

   config:
     # Control system: which backend the deployment talks to. Required — see
     # the posture floor below.
     control_system.type: virtual_accelerator
     # The tier key: how far a login's write switch may go. `never`, `asked` or
     # `allowed` (silence is `never`); each login still arms a machine from the chip.
     control_system.writes: asked
     # Limits checking. This pair is the deployment's, and every type
     # inherits it: `exclusive` = only channels in the limits file can be
     # written, `optional` = channels in the file are held to their limits and
     # every other channel is written with no limits ...
     control_system.limits_checking.enabled: true
     control_system.limits_checking.mode: exclusive
     # ... while a per-type block replaces it whole for one type, and does not
     # fall back to the keys above. Both settings have to be stated: one alone
     # is refused by `osprey build` and `osprey validate`.
     control_system.connector.virtual_accelerator.limits_checking.enabled: true
     control_system.connector.virtual_accelerator.limits_checking.mode: optional

     # Archiver: where history is read from. Required alongside a control
     # system.
     archiver.type: mongodb_archiver

     # Set your real facility zone: it governs how the agent reads operator
     # times (parsed as facility-local) and renders every timestamp — not
     # just a display label.
     system.timezone: America/Los_Angeles

     # Approval policy for the tools the write switch does not govern
     approval.enabled: true
     approval.default_policy: always

That is the shape ``osprey init --preset demo`` writes, with the
timezone changed and a per-type limits block added. Pointing the same deployment at a real machine
(``control_system.type: epics``) is a larger edit than the one line, because
the ``va_archiver:`` block the preset ships records the virtual accelerator,
which would no longer be the default target. ``osprey build`` refuses it rather than
rendering it. The tier key needs no change: it is target-blind
(:ref:`write-safety-config`). See
:doc:`/how-to/control-systems/use-virtual-accelerator`.

.. note::

   **Connector types whose name contains a dot** are the one place the flat form
   does not work. A custom connector is named by its module path, and the build
   splits only the *first* key of each ``config:`` entry on dots — so
   ``control_system.connector.mypkg.SiteConnector.limits_checking.enabled``
   renders the type's module path as two nested keys, ``mypkg`` and
   ``SiteConnector``, instead of the one key the connector is actually called.
   ``osprey build`` and ``osprey validate`` refuse that entry by name rather
   than letting it render somewhere nothing reads. Write such a type as its own
   map key under a dotted prefix, which is the one spelling that puts the block
   where the connector looks for it:

   .. code-block:: yaml

      config:
        control_system.connector:
          mypkg.SiteConnector:
            limits_checking:
              enabled: true
              mode: exclusive

   **That entry replaces the whole rendered connector section.** ``connector``
   is the last key of the dotted prefix, and a leaf is assigned verbatim — so
   the mapping has to carry every connector block the deployment needs, not only
   the custom type's. Copy the ``virtual_accelerator`` and ``epics``
   blocks, with their gateways, ports and probe channels, out of the
   ``control_system.connector.*`` keys this profile already spells under
   ``config:``, or from a prior render's ``config.yml``.
   Nothing outside ``connector`` is disturbed, and nothing refuses a mapping
   that leaves a block out: the deployment simply comes up without the addresses
   that block held.

   What is never right is a bare ``control_system:`` mapping beside flat
   ``control_system.*`` keys — the bare top-level key is the only spelling that
   does not merge, since deeper dotted prefixes are walked into rather than
   assigned over. It replaces the whole rendered section, so which of the two
   reaches ``config.yml`` depends on key order. ``osprey build`` and ``osprey
   validate`` refuse that pair by name too. Built-in types have no dots and take
   the flat form.


.. _profile-layer-scope:

What a tier file and a person file may set
==========================================

A multi-user deployment renders each login from up to three files, merged in
this order: ``profile.yml``, then the login's file under ``tiers/`` (its
access level), then — for a person who has one — the person file
``users/<name>.yml`` (:ref:`multi-user-person-file`). Each later file wins
where it may set something.

Every config key has a **scope**, the narrowest file allowed to set it:

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Scope
     - Means
     - Set in
   * - ``deployment``
     - One value for every login: the roster, connections, images, the
       time zone, service paths
     - ``profile.yml`` only
   * - ``tier``
     - One value per access level: the write ceiling
       (``control_system.writes``), the approval switch and default, hook
       declarations (``claude_code.hooks``), simulation models
     - ``profile.yml`` or a file under ``tiers/``
   * - ``login``
     - One value per person: per-action approval choices
       (``approval.tools.<tool>``)
     - Any of the three, a person file included

A key nested under another takes the scope of the nearest key that has one.

The ``control_system.target_switch`` block is the exception. Its ``start``,
the target a tier's logins start on, is ``tier`` scope and refused in
``profile.yml``, where ``control_system.type`` is the start
(:ref:`switch-login-start`). Its other keys, ``live_gateway_acknowledged``,
``drain_timeout_s``, ``probe_timeout_s`` and ``probe_interval_s``, are
``deployment`` scope: the gateway table and the machines' timing are the
same for every login.

**A tier file** carries the top-level keys :doc:`/how-to/build-profiles` lists
for a login, and under ``config:`` any key of scope ``tier`` or ``login``.
``osprey build`` and ``osprey validate`` refuse a key of scope ``deployment``,
naming its line and ``profile.yml`` as its home.

**A person file** carries two top-level keys and nothing else:

- ``config:`` — keys of scope ``login`` only, each ``always`` (ask first),
  ``skip`` (run without asking) or ``refuse`` (never run), for an action the
  person's tier serves. ``approval.tools.setup_patch`` and the tools the write
  switch decides are refused.
- ``skills:`` — skills to turn **on**: a library skill by its bare name, or
  one of the deployment's own as ``skills/<name>``, kept at
  ``agent/skills/<name>/SKILL.md``. A skill that grants tools of its own, or
  edits the deployment's settings on a tier without the setup tool, is
  refused. Turning a skill off is done in the tier file.

Anything else is refused, naming the line. ``osprey validate
users/<name>.yml`` checks one person file.


.. _profile-derived-keys:

Keys the build renders
======================

A few config keys are not yours to state. The build writes them from the
project layout, the port layout, ``providers.yml``, or a top-level profile
field — so a ``config:`` line for one of them is a second home for one fact,
and the render would silently win. So ``osprey build`` and ``osprey validate``
refuse that line by name and say what supplies the value instead:

.. code-block:: text

   config: channel_finder.pipeline_mode is rendered by the build; the top-level
   `channel_finder_mode:` field sets it. Remove it from profile.yml.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Rendered key
     - Set it here instead
   * - ``claude_code.provider``, ``logbook.composition.provider``,
       ``ariel.enhancement_modules.semantic_processor.provider``
     - the top-level ``provider:`` field
   * - ``claude_code.default_model``,
       ``ariel.enhancement_modules.semantic_processor.model.model_id``
     - the top-level ``model:`` field
   * - ``channel_finder.pipeline_mode``, ``channel_finder.pipelines``
     - the top-level ``channel_finder_mode:`` field
   * - ``web.default_panel``
     - the top-level ``default_panel:`` field
   * - ``web.presets``
     - the top-level ``panel_presets:`` field
   * - ``api.providers``
     - ``providers.yml`` beside the profile (:ref:`profile-provider-catalog`)
   * - ``project_name``
     - the top-level ``project_name:`` field
   * - ``project_root``, ``build_dir``, ``file_paths``, ``agent_data.base_dir``
     - nothing — the build takes them from the repository it renders into
   * - ``execution.environment.python`` / ``.packages`` / ``.inherit_exclude``
     - the ``environment:`` block (:ref:`profile-environment`)
   * - ``artifact_server.port``
     - ``config: deployment.port_base``, which moves the whole port block

Each entry claims every key beneath it, in every spelling: a dotted key, a
dotted prefix over a mapping, a fully nested block, or any mix reaches the same
rendered leaf and is refused the same way.

``web.panels.<id>.enabled`` is the one exception. It is derived from
``web_panels:`` too, but a ``config:`` line that *agrees* with the selection is
accepted; only one that contradicts it is refused.

.. _profile-provider-catalog:

The provider catalog — providers.yml
====================================

``providers.yml`` sits beside ``profile.yml`` and lists every model provider
the deployment can name. ``osprey init`` writes it; ``osprey build`` renders the
whole file into ``api.providers`` in ``build/config.yml``; the profile's
top-level ``provider:`` field picks one entry by name.

.. code-block:: yaml

   providers:
     my-gateway:
       api_key: ${MY_GATEWAY_API_KEY}
       base_url: https://my-gateway.example.org/v1
       default_model: claude-sonnet-5
       models:
         - claude-opus-5
         - claude-sonnet-5
         - claude-haiku-4-5

``base_url``, ``default_model`` and ``models`` are required. ``api_key`` is
optional and is normally an ``${ENV_VAR}`` reference resolved at run time from
the repository's ``.env`` — keys are never written into this file. ``models``
lists the ids the gateway serves, spelled as it spells them, and
``default_model`` — one of them — answers when the profile names no ``model:``.
``api_protocol:
anthropic`` marks an Anthropic-native endpoint rather than an
OpenAI-compatible one. ``supports_images: true`` or ``false`` says whether
images reach the model on the provider's OpenAI route. Absent, the provider's
own declaration answers. ``context_window`` is the served model's context
window in tokens, which the agent compacts against.

Three rules follow from the catalog being the one home for these facts:

- A ``config: api.providers.*`` key is refused, naming ``providers.yml`` as the
  place to declare the provider.
- ``provider:`` naming an entry the file does not declare is refused, and the
  message lists the names it does declare.
- The file is yours to edit, like ``profile.yml``: ``osprey validate`` refuses
  and lists no difference from the catalog OSPREY ships.
  ``osprey init --revalidate`` keeps every value in the file and adds the
  entries and keys OSPREY added since the repository last took the catalog.
  An entry or key you deleted is not added back.

.. _profile-posture-floor:

The posture floor
=================

Five config keys have no safe unstated answer, so ``osprey build`` refuses a
deployment that leaves one of them silent rather than letting a reader's
fallback decide. The refusal names the dotted key and ``profile.yml``. The gate
reads the *rendered* config, so a key a preset's ``config:`` block spelled, an
injector wrote, or a tier inherited counts as stated.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Required when
   * - ``control_system.type``
     - the ``controls`` MCP server resolves enabled — without a type the
       connector factory picks the backend the deployment talks to
   * - ``archiver.type``
     - the ``controls`` MCP server resolves enabled — without a type the
       archiver factory picks the history the deployment reports
   * - ``approval.enabled``
     - the ``approval`` hook is in the profile's ``hooks:`` list; this key is
       whether it prompts for a tool the write switch does not govern
   * - ``approval.default_policy``
     - the ``approval`` hook is in the profile's ``hooks:`` list; this key is
       what it does with an ungoverned tool nothing named
   * - ``hooks.debug``
     - always

A render that switches the controls server off — every bundled shared login
does — is asked for neither control-system key: it has no
control system to state a type for.

.. _profile-code-review:

Code review
===========

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Key
     - Default
     - Value
   * - ``code_review.enabled``
     - ``false``
     - ``true`` or ``false``; a present section with no ``enabled`` key reads as off
   * - ``code_review.level``
     - ``block``
     - ``flag`` or ``block``
   * - ``code_review.prompt``
     - ``agent/code_review/reviewer.md``
     - The reviewer's prompt file; a relative path is anchored at the repository root
   * - ``code_review.modes``
     - ``[readwrite]``
     - The execution modes reviewed on a Python run
   * - ``code_review.time_limit``
     - ``60``
     - Seconds one review may take

The feature requires the ``code-review`` and ``memory-guard`` hooks in the profile's ``hooks:``
list. A change in the rendered ``config.yml`` applies on the next call, and only ``time_limit``
needs ``osprey build`` and a session reload. :doc:`/how-to/control-systems/code-review` sets
it up; :ref:`architecture-safety-chain-code-review` says what it does.

.. _profile-preset-drift:

Preset updates
==============

A profile ``osprey init`` wrote records the preset it came from under
``provenance:``. From then on the profile is yours: no difference from the
preset is refused or listed, whether you changed a value, added a key or dropped
a list member. ``osprey init`` also keeps a plain copy of what the presets
produced, so OSPREY can tell a preset's later changes from your edits. When a
preset bundled with your OSPREY has changed since the repository last took it,
``osprey validate`` and ``osprey build`` print one line saying so, and
``osprey init --revalidate`` applies the changes. It applies a change only
where you kept the preset's old value, and leaves your own edits alone. The
same holds for each tier file, against the bundled tier it names, and for
``providers.yml`` and ``triggers.yml``. An application copied into ``apps/`` is
code: when the preset's copy changes, ``--revalidate`` says so once and copies
nothing.

A repository with no saved copy of its presets has no record of what they said
when it was written. When its preset has changed since, the first run writes
every ``config:`` key the preset documents and the profile lacks, each under the
comment the preset documents it with, and lists whatever else differs. It only
adds: no value already in the file is touched. The preset is the one recorded
under ``provenance:``, or the one you name:

.. code-block:: bash

   osprey init --revalidate                            # preset from provenance:
   osprey init --revalidate --preset demo              # or name it

Your deployment's own selections are left for you and named in the output. A
repository in an older format is brought up with ``osprey upgrade`` first
(:ref:`upgrading-osprey`).

.. _profile-mcp-servers:

MCP server injection
====================

The top-level ``mcp_servers:`` key declares the MCP servers a build wires into
the agent. The build records each entry in the rendered ``config.yml`` (under
``claude_code.servers``) and renders it from there into ``.mcp.json`` (server
configuration) and ``.claude/settings.json`` (tool permissions) — so a later
``osprey build`` re-renders them instead of losing them. For the procedure, see
:doc:`/how-to/agent-interfaces/add-mcp-server`.

The agent loads only the servers this build renders into ``.mcp.json``: every
launch passes ``--strict-mcp-config`` with that file, so a Claude Code plugin's
server or a claude.ai connector never starts, and declaring a server here is how
you give the agent one. A server whose name puts its tools under
``mcp__plugin_`` or ``mcp__claude_ai_`` is refused at build, because those
namespaces are denied on every launch.

.. code-block:: yaml

   mcp_servers:
     my_server:
       command: "{current_python_env}"
       args: ["-m", "my_server"]
       env:
         CONFIG: "{project_root}/build/config.yml"
         API_KEY: "${MY_API_KEY}"
       permissions:
         allow: ["safe_tool"]
         ask: ["write_tool"]

Remote servers declare a ``url`` instead of a ``command``, plus an optional
``transport`` — ``http`` (streamable-HTTP, the default) or ``sse`` (legacy
Server-Sent Events):

.. code-block:: yaml

   mcp_servers:
     matlab:
       transport: http
       url: "http://localhost:8008/mcp"
       permissions:
         allow: ["mml_search"]

``command`` and ``url`` are mutually exclusive, and stdio servers must not set
``transport`` (launching via ``command`` *is* the transport). A ``port:`` may
stand in for a whole ``url``: for an HTTP service the deployment publishes on
one port, ``port: 8008`` derives ``http://localhost:8008/mcp``. It is
mutually exclusive with ``command`` for the same reason ``url`` is, and it
cannot stand in for an ``sse`` server's ``url``: ``transport: sse`` always
requires an explicit ``url``, whether or not a ``port`` is given, because an
event stream does not live at the derived ``/mcp`` path. The derived block the
build records alongside a ``port:`` names the container URL under the server's
own key — so name the compose service after the ``mcp_servers:`` key or that
URL points at no host.

**Placeholders:** ``{project_root}`` resolves at build time to the absolute
project path, and ``{current_python_env}`` to the interpreter the framework's
own MCP servers run under (the project venv under the default
``python_env: project``; see the key table above), which is what a Python
server shipped with the profile should launch under too. ``${ENV_VAR}`` is
preserved for the container or shell to resolve at runtime.

**Permission wiring:** for a server named ``my_server`` with
``allow: ["safe_tool"]``, the build adds ``mcp__my_server__safe_tool`` to the
allow list.

Each entry under ``mcp_servers:`` takes these keys:

.. list-table::
   :header-rows: 1
   :widths: 18 12 70

   * - Key
     - Default
     - Meaning
   * - ``command``
     - ``""``
     - The executable that launches a stdio server. Excludes ``url`` and
       ``port``; a server needs ``command`` or ``url`` (or ``port``).
   * - ``args``
     - ``[]``
     - Arguments passed to ``command``.
   * - ``env``
     - ``{}``
     - For a ``command`` server, variables set in the server's environment.
       The placeholders above resolve in the values.
   * - ``permissions``
     - ``{}``
     - ``allow`` and ``ask`` lists of the server's tool names. The build adds
       ``mcp__<server>__<tool>`` to the matching permission list.
   * - ``url``
     - absent
     - The address of a remote server. Excludes ``command``.
   * - ``transport``
     - ``http``
     - ``http`` or ``sse``, for a ``url`` server only. A ``command`` server that
       sets it is refused.
   * - ``port``
     - absent
     - The one port an HTTP server publishes, an integer in 1--65535. With no
       ``url``, it derives ``http://localhost:<port>/mcp``. Excludes
       ``command``, and cannot stand in for an ``sse`` server's ``url``.
   * - ``hooks``
     - ``{}``
     - ``{pre_tool_use: [<preset>, ...]}``: hook presets (``approval``,
       ``limits``) attached to every tool of the server. ``pre_tool_use`` is
       the only event; any other is refused, as is a value that is not a list
       of names. An unknown preset name is refused, and so is ``writes_check``:
       declare ``writes`` instead.
   * - ``writes``
     - absent
     - The server's write tools, as bare names: no ``mcp__`` prefix, no
       wildcard or pattern, each listed once. The build gates each one with the
       writes-check and approval hooks. A tool missing from the list that is
       in ``permissions.ask``, or in ``permissions.allow`` with a destructive
       marker in its name, fails the build until it is listed. ``[]`` declares
       that no tool writes; absent leaves gating to the server's ``hooks`` and
       ``permissions``. The build never asks the server for its tool list, so
       a name it does not serve is not caught.
   * - ``condition``
     - absent
     - A render-context key that must be truthy for the server to render. A
       server an application projects with ``shown_when: panel`` carries
       ``panel:<panel id>``.
   * - ``app``
     - absent
     - The application the server is projected for, by name (``[a-z0-9-]+``);
       absent for any other server.
   * - ``confirms``
     - absent
     - The server's tools that act outside the control system, as bare tool
       names: each call is put to the person at the terminal whatever the
       write tier. Written by the projection of an application's
       ``tools.confirm``, and refused on a server that names no ``app``.

A key the entry does not define is refused; the error lists the keys an entry
takes.

Shipping the server's code
--------------------------

Put the package in the profile's ``agent/mcp_servers/`` directory — one directory
per server. The build copies it to ``build/_mcp_servers/`` in the project, so the
launch command finds it:

.. code-block:: text

   my-facility/
     agent/
       mcp_servers/
         my_server/
           __init__.py
           __main__.py
           server.py

.. code-block:: yaml

   mcp_servers:
     my_server:
       command: "{current_python_env}"
       args: ["-m", "my_server"]
       env:
         OSPREY_CONFIG: "{project_root}/build/config.yml"
         PYTHONPATH: "{project_root}/build/_mcp_servers"
       permissions:
         allow: ["safe_tool"]

The directory name and the ``mcp_servers:`` key are independent: the directory
delivers the code, the key launches it.


.. _profile-tool-permissions:

Tool permissions
================

By default OSPREY blocks a handful of general-purpose tools — ``Bash``,
``Edit``, ``WebFetch``, ``WebSearch``, ``Monitor`` (background shell commands),
``EnterWorktree`` (a new git worktree on disk), and every Claude Code plugin's
and claude.ai connector's MCP tools (``mcp__plugin_*``, ``mcp__claude_ai_*``) —
so a stock control-operator agent cannot shell out or browse the web. These defaults
are overridable per facility from ``config:``, using dotted keys:

.. code-block:: yaml

   config:
     claude_code.permissions.remove_deny: ["WebSearch", "WebFetch"]  # drop from the deny list
     claude_code.permissions.allow: ["WebSearch"]                    # then allow outright
     claude_code.permissions.ask: ["WebFetch"]                       # or route to human approval

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Effect
   * - ``remove_deny``
     - Remove entries from the deny list. Matches an entry **exactly** — the
       string has to be the one being denied, character for character.
       Removing a write-capable tool that nothing else gates fails the build,
       and removing ``Edit`` wires the framework's edit guard —
       see below
   * - ``deny``
     - Add facility-specific deny entries
   * - ``allow``
     - Add allow entries (no approval prompt)
   * - ``ask``
     - Add entries that route through human approval
   * - ``remove_ask``
     - Remove entries from the ask list

.. admonition:: Deny wins, and it wins at runtime too
   :class: important

   Permissions resolve as **deny > ask > allow**, and a static ``deny`` entry
   cannot be overridden during a session — an in-session "allow once" will not
   unblock it. Use ``ask`` for tools you want gated but still reachable. For the
   same reason, listing a tool under ``ask`` or ``allow`` does nothing until you
   also remove it from the deny list.

.. admonition:: You cannot un-gate a tool that can write
   :class: warning

   ``Bash``, ``Edit``, ``Write``, ``NotebookEdit``, ``Monitor`` and
   ``EnterWorktree`` can write files or shell out, so ``osprey build`` refuses a profile in which one of them is neither
   in ``permissions.deny`` nor matched by a ``PreToolUse`` hook matcher. A
   ``remove_deny: ["Bash"]`` with nothing put in its place is therefore a build
   failure, not a silent widening. (The shipped presets gate ``Write`` and
   ``NotebookEdit`` with the ``memory-guard`` hook rather than denying them; see
   :ref:`profile-memory-guard`.) ``Edit`` is the exception: lifting it needs no
   hook of yours, because the build wires its own (see
   :ref:`profile-edit-guard`).

   The build checks that a covering rule *exists*, not that the hook behind it
   refuses anything: a ``PreToolUse`` hook that exits 0 without a
   ``permissionDecision`` allows the call. A tool whose only cover is a matcher
   your own profile declares therefore builds with a warning — check that hook
   really denies. Matchers are read the way the agent runtime reads them: the
   bare tool name, a ``|`` alternation, any regex that matches the name
   (unanchored), or ``*``/``.*``/empty for every tool.

.. _profile-memory-guard:

The memory guard
----------------

The ``memory-guard`` hook gates ``Write`` and ``NotebookEdit``, the two
file-writing tools the deny floor leaves reachable:

- ``Write`` reaches only the agent's notebook: ``MEMORY.md`` and the topic
  notes directly in Claude Code's memory directory for the project, plus the
  plan file while the session is planning. Every other target is refused.
- A write to the notebook is a note, and the hook lets none through without
  the person's approval. It asks, showing only the notes the write adds,
  changes or removes, and says so when it changes or removes a note someone
  added on the settings page (:ref:`web-terminal-notes`). An approved note is
  recorded as the assistant's, approved by the terminal's login when the
  session knows it. Where nobody can answer --- a dispatch run, or a session
  in ``bypassPermissions``, ``dontAsk`` or any mode outside ``default``,
  ``auto``, ``acceptEdits`` and ``plan`` --- the write is refused. No setting loosens
  this, and no login drops it: as a ``PreToolUse`` guard the deployment
  selects, it reaches every login render (:ref:`profile-custom-hooks`).
- ``NotebookEdit`` is held to the agent-data ``artifacts/`` and ``notebooks/``
  trees.

Each ask and each refusal is recorded on the ``hook_memory_guard`` surface of
:doc:`the agent record </reference/contracts/audit-trail>`.

.. admonition:: What the memory guard does not do
   :class: warning

   - A shell writes the notebook without asking. A render with ``Bash``
     reachable --- the development-box waiver
     :ref:`dangerously_allow_bash <config-dangerously-allow-bash>` among
     them --- bypasses note approval along with every other path check.
   - The python executor refuses executed code that writes Claude Code's
     projects tree, notebook included, even inside the agent-data root. That
     refusal is defence in depth, not a boundary: code built to evade the
     executor's guard can still write there.

.. _profile-edit-guard:

Lifting ``Edit``
----------------

``remove_deny: ["Edit"]`` gives the agent the file-patch tool. The build then
wires the framework's ``edit-guard`` hook on ``Edit`` in that render. The lift
selects it, not the ``hooks:`` list: a profile cannot lift ``Edit`` and leave
the guard out, and a render whose configuration does not lift it carries no
guard. The profile
declares no hook of its own for this.

.. code-block:: yaml

   config:
     claude_code.permissions.remove_deny: ["Edit"]

The guard refuses an edit to any of these, and records the refusal on the
``hook_edit_guard`` surface of the :doc:`agent record </reference/contracts/audit-trail>`:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Path
     - Why
   * - Any path with a ``.claude`` component, in the render, in a
       subdirectory, in the home directory or anywhere else; everything under
       ``$CLAUDE_CONFIG_DIR`` and the managed-settings directories
     - Settings, hooks, rules, skills, agents and commands: what Claude Code
       reads to decide what the agent may do
   * - Any file named ``.mcp.json``, ``.claude.json``, ``CLAUDE.md`` or
       ``CLAUDE.local.md``
     - The servers the agent reaches, Claude Code's own state, and its
       standing instructions
   * - The rendered ``config.yml``
     - The control target, the write switch, the limits and the approval
       policy are read from it
   * - Everything the python executor refuses executed code (the render zone
       ``build/``, ``profile.yml`` and the profile's source directories, the
       agent record and its spool, the state zone, runtime-minted material,
       and every path under ``protected_paths``)
     - One list for both writers, so a file agent code may not write is not
       one the agent can patch instead --- see
       :ref:`python-executor-protected-paths`
   * - ``control_target/`` under the agent-data root
     - The per-session control context: the write switch lives there
   * - Any file named ``.env`` or ``.env.*``
     - The deployment's secrets and settings

Every other path gets no opinion from the guard and goes on to the ordinary
permission flow, where ``Edit`` is asked of a person unless the profile allows
it. The agent-data root (``var/agent_data``) is the zone meant for the agent's
own files.

The guard reads the path the way the filesystem will. A relative path is
anchored on the session's working directory, ``..`` is collapsed, and the path
is judged both as written and with every symbolic link followed, so a link in a
writable directory that points at a protected file is refused and so is a
protected name that is itself a link. Names are compared without regard to
case or Unicode form. An edit the guard cannot place is refused: an unreadable
hook payload, a call with no path, a path that cannot be resolved, a link loop,
and a deployment whose ``config.yml`` lacks the protected-path list (run
``osprey build``).

.. admonition:: What the guard does not do
   :class: warning

   It is a path check on one tool, not a sandbox.

   - It does not see a **hard link** to a protected file, and it cannot stop a
     file being swapped for a link between its check and the edit.
   - It has no opinion on files outside the table whose content is code: a
     script the deployment runs, a package in the interpreter's environment, a
     shell start-up file. Those reach the permission flow. Keep ``Edit`` under
     ``ask`` unless every such file is out of the agent's reach.
   - Claude Code treats a hook that cannot start or that times out as a
     non-blocking error, and the call goes on to the permission flow. The guard
     fails closed on everything it decides itself, not on an interpreter that
     is missing.
   - It gates ``Edit`` only. ``Write`` and ``NotebookEdit`` stay with the
     ``memory-guard`` hook, and executed Python with the executor's own layer.

   The boundary that holds against an agent set on crossing it is the operating
   system's: run the agent as a user that does not own the render or the
   profile sources.

``Bash`` gets no such guard, and lifting it still needs a hook the profile
declares, which builds with a warning. A shell writes a file by a hundred
routes no path check can enumerate (a redirect, ``sed -i``, ``python -c``, a
variable that holds the path), so a framework hook that inspected commands for
protected paths would refuse the obvious spelling and pass the rest. That
would be assurance the build cannot back. A render with a reachable shell is
bounded by the operating system or a container, not by a hook.

.. _profile-deny-assembly:

How the deny list is assembled
------------------------------

The ``permissions.deny`` array in the rendered ``.claude/settings.json`` is
built from three sources, in this order:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Source
     - How it is treated
   * - The framework's deny defaults
     - Minus anything the profile lists under ``remove_deny``
   * - The profile's own ``deny``
     - Minus anything the profile lists under ``remove_deny`` — a profile may
       subtract what a profile added
   * - The write kill switch
     - Appended last and **never** filtered

The third source is the one to know about. A profile whose tier is
``control_system.writes: never`` does not merely stop the write path at run
time; it also puts the framework servers' write tools into the rendered deny list. Those entries are
generated, not authored, and no ``remove_deny`` reaches them. A ``never`` profile that also writes
``remove_deny: ["mcp__controls__channel_write"]`` still renders that deny —
which is the point. A read-only posture that a later edit could quietly lift
would not be a posture at all.

An armed tier renders differently. The login's write switch decides each write
at run time, so nothing is denied up front. A write tool whose rule carries
both the writes-check hook and an approval hook leaves ``ask``: with the switch
off, writes-check refuses it before any operator is offered an approval for a
write the switch forbids; at *asked*, the approval hook asks. A tool missing
either hook keeps its static ``ask``. The boundary is carried per call by the
safety hook and by the connector behind it (:ref:`write-safety-config`). The
static deny is the stronger of the two, so reach for a ``never`` tier whenever
the requirement is "this tier can never move anything".

.. admonition:: Permission lists grow across ``extends``; taking an entry out is explicit
   :class: important

   The permission lists under ``config:`` — ``deny``, ``ask`` and their
   ``remove_*`` companions — **union** with the ones they inherit. A child
   profile or a tier can add to an inherited permission list; to
   take an entry out it has to say so, with ``remove_deny`` / ``remove_ask``
   (which match by substring) or with ``exclude: config:`` naming the exact
   entry (see :ref:`profile-exclude`).

   That is why a preset that wants to withhold a privilege from every tier and
   grant it back to one writes the floor as ``deny``, and lets the privileged
   tier lift it with ``remove_deny``. Writing the floor the other way round —
   putting the tool under ``ask`` at the base and expecting a child to
   ``remove_ask`` it — does the opposite of what it looks like: the base's
   ``remove_ask`` would union into *every* child, including the one meant to
   keep the approval prompt, and strip that prompt away. ``deny`` is
   subtractable per tier, which is the direction a floor has to work in.

   The bundled ``demo`` preset is built exactly this way: its
   base denies the agent's own deployment-editing tool, and the ``admin``
   tier is the single delta that removes that deny. Writing the floor is
   not only a convention. A web terminal served without a login by a tier
   that can edit the deployment is refused by ``osprey validate``, ``osprey
   build`` and ``osprey up`` alike, wherever the deployment has a login page
   at all — with ``auth.method`` at ``token`` (the default) or ``none`` there
   is no wall to be exempt from, and the same exposure is reported as an
   advisory instead. On a profile that
   wrote no floor at all, where every tier holds everything, the only
   remedy that refusal can offer is to write one. See
   :doc:`/how-to/web-terminal/multi-user/tiers`.

.. _profile-services:

Services
========

The ``services`` section defines facility containers the deployment runs
alongside OSPREY's built-in ones.

.. code-block:: yaml

   services:
     typesense:
       template: ops/services/typesense  # relative to the profile directory
       config:
         port: 8108
         api_key: "${TYPESENSE_API_KEY}"

The ``template`` directory must contain at least ``docker-compose.yml.j2``. A
profile-relative template must resolve inside the repository (one outside is
refused, see :ref:`profile-self-contained`), and its contents are folded into the
profile hash. It is copied into the project's ``services/`` tree, and the
service is registered in ``config.yml``. Optional ``config`` values land under ``services.<name>``.

A service directory placed in the profile's ``ops/services/`` convention directory is
carried across the same way and marked as yours — that is what
``osprey scaffold claim services/<name>`` produces.

One ``config`` key is read by the build itself: ``network``, which is either
``bridge`` (the default — the service joins the compose network and publishes
the ports it wants reachable) or ``host`` (it shares the host's network
namespace, which is what a service needs to see broadcast traffic or reach
ports other software publishes on the machine). Your template has to render the
setting for it to mean anything, and ``osprey build`` refuses a service that
declares ``network: host`` whose render does not carry it. See
:ref:`deployment-network-attachment` for what host mode changes and for
``dispatch.network``, the single knob that covers the event dispatcher and its
workers.

A second ``config`` key the build reads is ``env``: a list of host environment
variable NAMES the service passes through to its container, in the order you
write them.

.. code-block:: yaml

   services:
     typesense:
       template: ops/services/typesense
       config:
         env: [TYPESENSE_TELEMETRY, TYPESENSE_LOG_LEVEL]

Names only, never values — each becomes a ``NAME: ${NAME}`` the deploy env
chain fills in, so rotating a value is an edit to ``.env`` and a restart. A name
nothing sets arrives as an empty variable rather than an absent one.

The site proxy is not something to list here. ``HTTP_PROXY``, ``HTTPS_PROXY``
and ``NO_PROXY`` reach every container from the env chain on their own; see
:ref:`deployment-site-proxy`.

The event dispatcher and its workers take the same axis as ``dispatch.env``,
one list for both halves, because the build writes both of their service blocks
itself:

.. code-block:: yaml

   dispatch:
     triggers: my_triggers.yml
     env: [EPICS_CA_MAX_ARRAY_BYTES]

Writing ``env:`` on either half's own service block is refused for the same
reason ``network:`` there is: the build would overwrite it. The Channel Access
search variables need no entry here: the build hands them to the dispatcher
whenever a trigger uses ``source: epics_ca``
(:ref:`Reaching the Machine <dispatch-reaching-the-machine>`).

A third ``config`` key the build reads is ``http``, default false: it says the
service answers HTTP on the port it publishes, and the deploy summary prints
its address as a link instead of a bare ``host:port``. Leave it out for a
service that speaks any other protocol.

A fourth pair of ``config`` keys says what a service on the host network binds.
``listens`` defaults to true; ``listens: false`` says the service opens no
listening socket. ``bind_env`` defaults to none; it names the environment
variable the service's compose template renders its bind address into. The two
may not be combined, and both are read only under ``network: host``: ``osprey
up`` reads the bind address from the rendered compose file to decide whether the
deployment is reachable from other machines, and skips a service that listens on
nothing in its host-port check. OSPREY's bundled services declare their own, so a
declaration on one is refused unless the service is claimed with ``osprey
scaffold claim services/<name>``.

.. _profile-dispatch-block:

The ``dispatch:`` block
=======================

``dispatch:`` is a closed block: every key it accepts is listed below, and an
unrecognised one fails the build rather than being dropped into a default.
``triggers`` is the only required key --- writing the block at all is what opts
the deployment into the event dispatcher and its workers.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - Key
     - Default
     - What it does
   * - ``triggers``
     - *(required)*
     - Bundled trigger-file name, or a path relative to the profile. A file
       beside the profile wins over a bundled one of the same name; editing it
       marks the build out of date, and a bundled file never does.
   * - ``worker_count``
     - ``1``
     - How many dispatch workers the build deploys.
   * - ``workspace_mode``
     - ``isolated``
     - ``isolated`` gives each run its own workspace; ``shared`` puts every run
       in one.
   * - ``max_concurrent_runs``
     - ``2``
     - Runs a worker executes at once.
   * - ``max_queue_depth``
     - ``50``
     - Queued runs held before the dispatcher starts refusing new ones.
   * - ``dispatcher_port``
     - *(from the port layout)*
     - Host port the dispatcher publishes. Unset resolves against the
       deployment's own ``deployment.port_base``.
   * - ``worker_port_base``
     - *(from the port layout)*
     - Host port worker 1 publishes, in host-network mode only. Bridge-mode
       workers publish nothing on the host, and neither do workers on the
       dispatch bus.
   * - ``worker_port_stride``
     - ``1``
     - Host-port spacing between consecutive workers. Widen it to leave room
       for something else of yours between them.
   * - ``transport``
     - ``http``
     - How the dispatcher and its workers reach each other. ``http`` has the
       dispatcher call one worker's own port. ``bus`` has every worker connect
       to the dispatcher instead --- see :ref:`profile-dispatch-bus`.
   * - ``bus_port``
     - *(from the port layout)*
     - Port the dispatcher binds the bus on, read only with ``transport: bus``.
       Spent on the host only in host-network mode; on the compose bridge the
       workers reach it by the dispatcher's service name.
   * - ``timeout_sec``
     - ``300``
     - Wall-clock ceiling on one run, as ``DISPATCH_TIMEOUT_SEC``.
   * - ``inactivity_sec``
     - ``120``
     - How long a run may produce nothing before it is cut off, as
       ``DISPATCH_INACTIVITY_SEC``. Raise it for slow providers; a long tool
       call is not inactivity, but a stalled one is.
   * - ``max_turns``
     - ``25``
     - Agentic turns one dispatched run may take before the SDK stops it, as
       ``DISPATCH_MAX_TURNS``; the budget about the work rather than the clock.
       A trigger may state its own ``max_turns:`` under ``action:``; one that
       names none gets this.
   * - ``channel_strip_prefix``
     - ``""``
     - Leading prefix trimmed off a channel address before the dashboard shows
       it, so a dense trigger list is not mostly the segment every address
       shares. It reaches the trigger sources that carry a channel; a source
       that renders an interval or a bare name has nothing to trim.
   * - ``network``
     - ``bridge``
     - Network attachment for the dispatcher and its workers together --- see
       :ref:`deployment-network-attachment`.
   * - ``env``
     - ``[]``
     - Host environment variable names passed through to both halves, in the
       order you write them. Names only, never values.
   * - ``tier``
     - *(unset)*
     - The tier the dispatch workers run at: a file in ``tiers/``. Unset runs
       the deployment's own render. A tier that lifts a base deny or turns on
       an approval surface is refused, since a dispatched run has no approver,
       so the bundled ``admin`` tier is refused.

.. _profile-dispatch-bus:

Workers on the dispatch bus
---------------------------

With ``transport: bus`` the dispatcher binds one ZeroMQ socket at ``bus_port``
and every worker connects to it. What changes for a deployment:

* **No worker opens a port.** The worker band is not spent even on the host
  network, and ``worker_port_base`` and ``worker_port_stride`` are not used.
* **Every worker takes runs.** Over HTTP the dispatcher sends every run to
  worker 1; on the bus it sends each one to the worker with the fewest runs in
  flight.
* **Start order does not matter.** A trigger that fires before any worker has
  connected waits up to 30 seconds for one. A worker that stops sending
  heartbeats for six seconds is dropped, and a run it had in flight is
  reported lost --- it is never sent to another worker on its own, since an
  agent run may already have acted.
* **Each container has its own key.** ``osprey up`` writes
  ``.env.dispatch-bus.event-dispatcher`` and one
  ``.env.dispatch-bus.dispatch-worker-<n>`` per worker at the repo root (mode
  0600, outside the env chain), and each container reads only its own.
  An existing key is kept on every start; delete a file to rotate that key, and
  the next ``osprey up`` mints a new one and recreates the containers whose key
  files changed.
* **The chat bridges read runs through the dispatcher.** Their ``WORKER_URL``
  becomes the dispatcher's ``/worker`` routes, which answer from the worker that
  owns the run. The dispatcher's ``/health`` lists the workers it hears.

.. _profile-graph-mode:

Graph-mode channel finding
==========================

``channel_finder_mode: graph`` points the channel finder at the deployment's
graph store: the agent searches the facility knowledge graph for channels
instead of reading a channel database. The store *is* the database, so the
profile ships no channel-database inputs. What it does need is a
``services.graphdb`` block, and the paradigm works with either shape that block
comes in.

A deployment that runs its own store already has one.
``osprey init --preset demo`` writes the ``services.graphdb.*``
keys and the ``graphdb`` entry in ``deployed_services`` into the profile's
``config:`` block, and ``osprey up`` starts, bootstraps and seeds it — see
:doc:`/how-to/deploy-project/index`. That profile reads, in outline:

.. code-block:: yaml

   name: control-room
   provider: anthropic
   channel_finder_mode: graph
   config:
     services.graphdb.path: ./services/graphdb
     services.graphdb.image: neo4j:5.26-community
     # ... the JVM and query-bound keys the preset also ships
     deployed_services: [postgresql, qmd, graphdb]

The mode reads the same ``services.graphdb`` block when the store is one the
facility already runs and this deployment only connects to. The keys that
express that are an explicit ``uri``, ``username`` (default ``neo4j``), and a
``deployed_services`` list without ``graphdb`` in it. An edit replaces that list
whole, so write out the services you *do* want rather than the one you are
taking away:

.. code-block:: yaml

   channel_finder_mode: graph
   config:
     services.graphdb.uri: bolt://graph.facility.org:7687
     services.graphdb.username: neo4j
     deployed_services: [postgresql, qmd]

The procedure that goes with those keys — the password to place, what is minted
and seeded on each path, and how to load a corpus into a store OSPREY does not
run — is in
:ref:`Pointing at a store the facility runs <graph-external-store>`. A store
this deployment runs is seeded during ``osprey up``; a store it only connects
to is not.

Removing the store means deleting those keys. A whole-block
``config: services.graphdb: {}`` or a bare ``services.graphdb:`` with no value
is refused by name: an empty block reads as "a store at the defaults" wherever
the block is resolved, and a null one is what every resolver downstream trips
over. Neither removes anything, because nothing injects a store to subtract.

A profile that renders no ``services.graphdb`` block at all is refused at build time, naming
the missing block, rather than rendering a channel finder with nothing to read.
An attached project (``deploy_services: false``) is refused the same way unless
it names an external store, because it renders ``services: {}`` whatever its
own ``config:`` block says. For what the mode changes about the agent's
answers, see :doc:`/how-to/use-channel-finder`; for the corpus behind them,
:doc:`/how-to/facility-knowledge/use-facility-graph`.

The qmd sidecar behind hybrid logbook search is guarded the same way. The
``demo`` preset switches
``ariel.search_modules.hybrid`` on and deploys the ``services.qmd`` sidecar that
answers it, but an attached project renders ``services: {}`` — so on its own it
would keep the mode with nothing behind it, and every logbook query would fail
with *no qmd sidecar is configured*. ``osprey build`` refuses that instead of
rendering it. A deploying profile is held to the same rule from the other side:
a client left switched on for a service the profile no longer deploys — the
bluesky MCP server after the ``bluesky:`` block was removed — is refused naming
the service missing from ``deployed_services``, unless the profile names one
this deployment does not run (an external store's ``uri``, an ARIEL database
DSN).

An attached project rarely has to say anything, because **the build tells it
where the host's services are**. Every client-facing fact — the sidecar's port,
the graph store's bolt port, the Postgres the logbook lives in, the Bluesky
bridge, the EVENTS and BLUESKY tab URLs — is copied
from the hosting deployment's own render into each login built beside
it, so a service moved on the hosting profile moves every render with it, and
the bundled login files pin none of them. A login that spells one
of these keys with a *different* value is refused — the two copies would dial
different places, and the build names both. (A tier inherits the hosting
profile's ``config:`` keys, so a port moved there is spelled in every tier as
the host's own value, and agrees.) The rest of a deployed service's block — its
image, its JVM sizing, the directory its compose fragment lives in — is dropped
from the render, with one exception: a key that names a file in the render's
own ``data/`` tree, such as the graph store's ``ttl_path``, stays, because the
render stages that tree too and its build derives the search index from it.

The same facts are checked again at run time: the ``reach`` category of
``osprey health`` (and of the system-health tab, inside each user's container)
resolves every live client's endpoint the way the client does and knocks on it
(:doc:`/how-to/health-and-monitoring/configure-health-checks`).

.. _profile-virtual-accelerator:

The ``virtual_accelerator`` block
=================================

Declaring ``virtual_accelerator:`` gives the deployment a simulator: a
soft-IOC container that speaks EPICS over a real Channel Access port, brought up
by ``osprey up`` and served from the lattice the build renders (see
:doc:`/how-to/control-systems/use-virtual-accelerator`).

.. code-block:: yaml

   virtual_accelerator:
     port: 5064
     standin: true

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Key
     - Default
     - Meaning
   * - ``port``
     - ``5064``
     - Channel Access port the simulator serves on. The connector block the
       build writes follows this value, so changing it moves both.
   * - ``standin``
     - absent
     - Deploy a **second** copy of the simulator as a third control target of
       its own, ``standin``. ``true`` puts it on the port layout's
       ``va_standin`` slot (``10090`` at the default base — see
       :ref:`reference-ports`); a number pins it somewhere else. Absent means
       one machine. The old name ``live_standin`` is refused;
       ``osprey upgrade`` renames it (:ref:`upgrading-osprey`).
   * - ``pva_port``
     - ``5075``
     - pvAccess port the simulator publishes its model surface on. Like
       ``port`` it is outside the deployment's port block, so a second
       deployment on the same host that runs a simulator sets its own. The
       build writes it to ``services.virtual_accelerator.pva_port`` and refuses
       that key in ``config:``. A value that collides with ``port``,
       ``standin`` or another port the profile spends is refused.

Where the simulator runs
------------------------

This block deploys the simulator's container. Where the deployment's own
connector reaches the simulator is a pair of ``config:`` keys, not keys of this
block (see :ref:`va-two-venues`):

.. list-table::
   :header-rows: 1
   :widths: 40 12 48

   * - Key
     - Default
     - Meaning
   * - ``control_system.connector.virtual_accelerator.serving``
     - ``container``
     - The venue. ``container`` reaches the simulator's container over Channel
       Access and PVAccess;
       ``in_process`` runs the same simulator inside the process that asks,
       with no network and no container. A ``control_system`` section that
       states no ``type`` gets the simulator in process, and this key is not
       read. ``in_process`` is refused on a deployment whose own type is not
       ``virtual_accelerator``. ``served``, the old name of ``container``, is
       refused. The stand-in always runs in its container, and a ``serving``
       key under ``control_system.connector.standin`` is refused.
   * - ``control_system.connector.virtual_accelerator.response_delay_ms``
     - ``10``
     - Milliseconds the simulator in process waits before it answers. Read in
       process only.
   * - ``control_system.connector.virtual_accelerator.evolve``
     - ``false``
     - ``true`` runs the time-driven models of the simulator in process, so a
       request there takes a shot; see
       :ref:`Shots in process <va-in-process-evolve>`. Read in process only.

The stand-in
------------

``standin`` deploys a second simulator container on its own Channel Access
port and gives the deployment a third control target, ``standin``, dialled
through its own ``control_system.connector.standin`` block. Both containers
run one image over the same simulator view, and each holds an active scenario
set of its own (``osprey sim apply --target``). A
write on ``va`` does not show on the stand-in.

The stand-in is a control target of its own, **not** a rewrite of ``live``. The build
never writes a key under ``control_system.connector.epics``, so ``live`` means
the gateways the facility authored on a stand-in deployment exactly as on one
without: a facility already pointed at its own control system can stand a
rehearsal up beside it. What the stand-in rehearses is the procedure, not the
risk — ``control_target_set standin`` moves a session onto it, and
``control_target_set live`` from there walks the real go-live path. See
:doc:`/how-to/control-systems/switch-control-target`.

**One fact, one home.** The key is where the stand-in is described, and the build
derives exactly seven keys from it, all under
``control_system.connector.standin``:

- the six ``gateways.*`` keys — ``address``, ``port`` and ``use_name_server``
  for each of the ``read_only`` and ``write_access`` roles, pointing both lanes
  at loopback on the stand-in's port over the Channel Access name server;
- ``probe_channel``, copied from the simulator's own, stated or derived from the
  facility file (see :ref:`architecture-facility-settings`), since the stand-in
  is the same soft IOC over the same machine model. A deployment whose simulator
  has none gets none here either.

A profile that spells any of the seven in its own ``config:`` block is refused by
name at build time rather than silently having the derived copy win: two homes
for one fact are free to disagree, and an address left in ``config:`` reads as
the endpoint the ``standin`` target dials while every session on it is somewhere
else. The refusal is scoped to those leaves; the rest of the
``control_system.connector.standin`` block is yours to write.

**What the block does not decide.** Write posture, limits checking and the
operator acknowledgment are the profile's, on a stand-in deployment exactly as on
any other: they describe how the *deployment* is run, not where one of its
targets lives. The limits pair is the deployment's, and the stand-in inherits
it:

.. code-block:: yaml

   config:
     control_system.limits_checking.enabled: true
     control_system.limits_checking.mode: optional

The build writes no ``limits_checking`` block under
``control_system.connector.standin``. See :ref:`limits-checking-config`
for the two modes and the per-type block.

``control_system.target_switch.live_gateway_acknowledged`` stays the live
machine's alone — the stand-in's equivalent is the ``standin`` line itself.

**What the build refuses.** Beside the duplicate-key refusal above:

- a stand-in port that collides with ``virtual_accelerator.port``, with another
  port this profile spends, or with a hand-authored virtual-accelerator gateway
  port — the simulator and its stand-in are two endpoints, never one;
- ``control_system.type: standin`` on a profile that sets no
  ``virtual_accelerator.standin`` — a default target the deployment does
  not stand up;
- a ``va_archiver`` block beside a stand-in when the default target is
  ``live``, since the recorder would sample one machine into a
  store the deployment reads as another's.

On a laptop the second container is a real cost — a second simulator runs
beside the first — and deleting the line is the remedy; the how-to above says
when that is worth it.

.. _profile-va-archiver:

The ``va_archiver`` block
=========================

A deployment that serves simulated channels still needs somewhere to keep what
those channels did. Declaring ``va_archiver:`` is what gives it one: the build
adds a MongoDB store and a recorder to the service stack, ``osprey up``
generates history into the store and then records the running simulator into it, and
the ``mongodb_archiver`` connector reads it back.

.. code-block:: yaml

   va_archiver:
     host: localhost
     retention_days: 30
     hot_span_hours: 48
     hot_cadence_sec: 10
     tail_cadence_sec: 60

Every key is optional and the defaults describe a working archive; the block's
presence is the decision, not its contents.

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Key
     - Default
     - Meaning
   * - ``retention_days``
     - ``30``
     - How far back the archive reaches — both what a fresh deployment holds
       and what a running one keeps.
   * - ``hot_span_hours``
     - ``48``
     - How much of the recent end is kept at the dense cadence. May not exceed
       ``retention_days``.
   * - ``hot_cadence_sec``
     - ``10``
     - Seconds between samples inside the hot span.
   * - ``tail_cadence_sec``
     - ``60``
     - Seconds between samples outside it. Must be a whole multiple of
       ``hot_cadence_sec`` — the sparse tier is a subset of the dense grid, so a
       cadence that does not divide would put the two on timestamps that never
       coincide.
   * - ``recorder_cadence_sec``
     - ``10``
     - How often the recorder samples the live machine.
   * - ``recorder_tail_cadence_sec``
     - ``60``
     - How often one of those samples is additionally kept for the full
       retention span, so recorded history survives as the dense copy ages out.
       Same whole-multiple rule.
   * - ``recorder_poll_sec``
     - ``30``
     - How often the recorder re-reads the deployment's config to decide whether
       to record at all. It records only for a ``virtual_accelerator`` control
       system, and this is what lets that flip take effect without a restart.
   * - ``waveform_max_elements``
     - ``500000``
     - The most elements a waveform channel may have to be archived as it is.
       The archive stores a trace as one document, and one document holds
       1,000,000 elements, which is also the largest value this key takes; the
       default is half of that. The build names every channel that exceeds
       the limit.
   * - ``waveform_oversize``
     - ``omit``
     - What happens to a waveform larger than ``waveform_max_elements``. ``omit``
       leaves the channel out of the archive. ``downsample`` stores it as block
       means over its ``shape``, and every read reports the stored shape and the
       reduction (see :ref:`va-archive-waveform-size`).
   * - ``waveform_reduced_elements``
     - ``waveform_max_elements``
     - The most elements the block means of a waveform larger than
       ``waveform_max_elements`` may have, at most that limit. The limit says
       which waveform is reduced, this key to what: a waveform no larger than
       the limit is archived whole (see :ref:`va-archive-waveform-size`).
   * - ``waveform_reduced_cadence_sec``
     - ``tail_cadence_sec``
     - Seconds between the archived traces of a waveform stored as block means.
       A whole multiple of ``tail_cadence_sec``. A waveform archived whole keeps
       one trace every ``tail_cadence_sec``. The generated history and the recorder
       both follow it, every trace is kept for ``retention_days``, and the build
       states what the archived waveforms cost (see
       :ref:`va-archive-waveform-cadence`).
   * - ``waveform_reduce_images``
     - ``false``
     - Whether an image, a waveform whose ``shape`` has two or more axes longer
       than one, is archived by its dimensions and not by its size: as block
       means of at most ``waveform_reduced_elements`` elements (whole where it
       has no more), every ``waveform_reduced_cadence_sec``, whatever
       ``waveform_max_elements`` and ``waveform_oversize`` say. It needs
       ``waveform_reduced_elements``. A waveform of one axis keeps the rule of
       its size (see :ref:`va-archive-waveform-images`).
   * - ``freshness_channel``
     - derived
     - Canary channel for a derived ``archiver_freshness`` health check. The
       build derives it from the facility file: the first readback by address
       the served simulator holds (the probe's channel); none derives no check.
       A stated value is an override checked against the file (see
       :ref:`architecture-facility-settings` and
       :doc:`/how-to/health-and-monitoring/configure-health-checks`).
   * - ``host``
     - ``localhost``
     - Where the store is. **Required** when ``deploy_services`` is false: an
       attached project deploys no store of its own, so it has to name the host
       whose archive it reads.
   * - ``port_host``
     - ``27017``
     - Host port the store publishes on — or, for an attached project, the port
       the other host published.
   * - ``database`` / ``collection``
     - ``osprey_archiver`` / ``pv_history``
     - Where the samples live inside the store.
   * - ``compression``
     - ``zstd``
     - Block compressor for the collection: ``zstd``, ``snappy``, ``zlib`` or
       ``none``.
   * - ``memory``
     - ``2g``
     - Memory limit of the store's container, as compose's ``mem_limit`` takes
       it (``2g``, ``512m`` or a byte count). The store sizes its cache from
       this limit; without one it would grow toward half the host's memory
       while the base history is written.
   * - ``username`` / ``auth_database``
     - ``osprey`` / ``admin``
     - The database user the deployment creates and the agent connects as, and
       the database it authenticates against.
   * - ``password_env``
     - ``MONGO_ROOT_PASSWORD``
     - **Name** of the variable holding that password. The value is minted into
       the deployment's ``.env``; it is never a profile field.
   * - ``timeout_sec``
     - ``5``
     - How long the connector waits to reach the store.

One fact, one home
------------------

The block is where the archive is described, and the build writes the rest from
it. Do **not** also spell these in ``config:`` — a profile that does is refused,
by name, rather than silently having one copy win:

- the connector's eight connection keys —
  ``archiver.mongodb_archiver.host``, ``.port``, ``.name``, ``.collection``,
  ``.auth.source``, ``.auth.username``, ``.auth.password_env``, ``.timeout_s`` —
  all derived from the keys above;
- the shape knobs, written to ``va_archiver.*`` in the rendered ``config.yml``
  for the archive job and the recorder to read;
- ``health.categories.archiver``, from the channel the build derives from the
  facility file or a stated ``freshness_channel``, an override checked against it.

Two homes for one fact are free to disagree, and the disagreement is the
dangerous case: a stale ``collection`` or ``host`` in ``config:`` points the
agent at an archive nothing is writing, which reads as empty rather than as
broken.

What the block does *not* do is select the archiver. Declaring where an archive
lives and choosing it as the deployment's archiver are separate decisions, so
the block never flips ``archiver.type`` out from under you — set
``config: {archiver.type: mongodb_archiver}`` yourself, or the project deploys a
store and then reads something else beside it.

.. warning::

   ``osprey build`` **refuses** a profile that pairs a ``virtual_accelerator``
   control system served from its container with the mock archiver, or with no
   ``archiver.type`` at all (which resolves to the mock): a simulator
   whose history is synthesized at read time reports a past that never
   happened, and nothing can catch it. The error names the fix — declare this
   block and select ``mongodb_archiver``, or point the archiver at a store you
   run yourself. A project meant to keep no history states it,
   ``config: {archiver.type: no_archiver}``: the build then renders no store,
   recorder or archive job, every archive reader answers that there is none, and
   the build refuses this block beside that type. A project may also serve the
   simulator in process
   (``control_system.connector.virtual_accelerator.serving: in_process``), which
   has no recorder and so may keep the mock archiver. See
   :doc:`/how-to/control-systems/use-virtual-accelerator`.


Lifecycle commands
==================

Lifecycle commands run shell commands at three phases of the build:

- **pre_build** — before the project venv exists (cwd: the repository root)
- **post_build** — after the render, on the project venv (cwd: the built project)
- **validate** — advisory checks that warn but don't abort, on the project venv
  (cwd: the built project)

.. code-block:: yaml

   lifecycle:
     pre_build:
       - name: "Check dependencies"
         run: "pip check"
     post_build:
       - name: "Build search index"
         run: "python scripts/build_index.py"
         cwd: "data"
         timeout: 300
         stream: true

Each step requires ``name`` and ``run``. Optional: ``cwd`` (relative to the phase
default), ``timeout`` (seconds, default 120), and ``stream`` (print output live;
also available for all steps via ``--stream``).

``{project_root}`` is replaced with the built project's absolute path.

In ``post_build`` and ``validate`` the project venv's ``bin/`` leads ``PATH``, so
``python`` and ``pytest`` resolve to the project's own Python. ``pre_build`` runs
before that venv exists, and under ``--skip-deps`` no step gets one: those steps
see the shell's ``PATH``.

``post_build`` and ``validate`` steps see the repository's env chain, ``.env``
over ``.env.shared``, secrets in ``.env`` included; so do ``pre_build`` steps.

A step that writes JUnit XML to ``{project_root}/check_results.xml`` has its
tests printed as an **Integration Test Results** table when it finishes: each
test's name, whether it passed, failed or was skipped, and its time. The file is
read from the project root whatever the step's ``cwd``, so name it with
``{project_root}`` rather than relying on the working directory. The table
prints after the step that wrote the file and after no other: a step that writes
no such file, or leaves an earlier step's file as it found it, prints no table.
The file stays in place, so a later step can read it. ``validate`` is the usual
phase for a test run, because its failures warn instead of stopping the build:

.. code-block:: yaml

   lifecycle:
     validate:
       - name: "Integration tests"
         run: "pytest tests/integration --junitxml={project_root}/check_results.xml"
         timeout: 600


Environment variables
=====================

The ``env`` section declares what the deployment needs. ``required`` documents
variables the operator must supply; secrets live in the repository's ``.env``
and never in the profile (see :ref:`profile-secrets`).

.. code-block:: yaml

   env:
     required:
       - API_KEY
       - DB_HOST
     defaults:
       LOG_LEVEL: info

Both lists are rendered into the repository's ``.env.example``, so an operator
opening that file sees them alongside every other variable. Required names must
match ``^[A-Z_][A-Z0-9_]*$``.

``defaults`` values are additionally seeded into the repository's ``.env`` by
``osprey init``, under their own section banner, so a deployment created from
the profile starts with them in force. Seeding is append-only: a value already
in the file — set by the operator, or minted by a deploy — always wins, and
later ``init`` runs never rewrite one. Declare a default only for a value the
profile's author can honestly choose for every deployment; values a *site*
should share across hosts belong in ``.env.shared``, which is committed with
the repository and read by every host (see :ref:`deployment-env-chain`).

A login password is not such a default. A web-terminal login's published
starting password is declared as ``password:`` on its roster entry (see
:doc:`/how-to/web-terminal/multi-user/login`), and ``osprey build`` and
``osprey validate`` refuse a profile that declares an ``OSPREY_AUTH_PW_<USER>``
here.


Dependencies
============

``dependencies`` adds Python package specifiers to the built project. They are
installed into the project venv and recorded in its generated ``pyproject.toml``:

.. code-block:: yaml

   dependencies:
     - numpy>=1.24
     - pandas
     - scipy~=1.11

.. code-block:: bash

   cd my-project
   uv run osprey web     # uses my-project/.venv
   uv sync               # rebuilds it from pyproject.toml

Builds run with ``--skip-deps`` create no environment and no ``pyproject.toml``;
install dependencies yourself in that mode. The generated Dockerfile still
installs every declared requirement.

.. _profile-environment:

The execution environment
-------------------------

``dependencies`` says what *else* to install. The ``environment:`` block says
what the project environment is built *on top of* — which interpreter it starts
from, and, when that interpreter belongs to a virtual environment your facility
already maintains, which of its packages to carry over.

.. code-block:: yaml

   environment:
     python: /opt/facility/analysis-env/bin/python   # base interpreter
     packages:                                       # installed on top
       - lmfit>=1.3
     inherit_exclude:                                # left out of the freeze
       - facility-inhouse-tools

All three keys are optional; the block as a whole can be omitted.

``python``
   The base interpreter, as an absolute path. It may be a plain interpreter
   (``/usr/bin/python3.12``) or the interpreter inside a virtual environment —
   the syntax is the same. The build aborts if the path does not exist or is not
   executable.

``packages``
   Extra requirements installed into the project environment. Resolved in the
   same install as ``dependencies``, so the two cannot disagree; where both name
   the same distribution, a pinned version wins over a bare name, and between two
   pins ``packages`` wins.

``inherit_exclude``
   Distribution names to leave out of the freeze described below. Only meaningful
   with a virtual environment base; declaring it otherwise is rejected at
   validation time rather than silently ignored.

**Carrying a virtual environment's packages over.** Basing a project on a virtual
environment's *interpreter* does not inherit its *packages*. What carries them
over is a **freeze**: when ``environment.python`` names a virtual environment's
interpreter, the build records that environment's installed distributions as
exact ``name==version`` requirements in the project's ``pyproject.toml``. The
project venv — and any container image built from it — installs that same set.

A pin in ``dependencies`` or ``packages`` overrides the version the base
happened to carry.

The freeze runs **only when a base interpreter is declared**. Without
``environment.python`` the base is whatever interpreter OSPREY itself was
installed into — an accident, not a curated environment — and its packages are
deliberately not carried over.

**The build stops if a package cannot be reproduced.** Two cases are refused: a
distribution with no package-index coordinate (installed from a local path, a
VCS checkout, or a bare archive URL), and a version outside OSPREY's own
requirement for that package. Every offending package is named in a single
message, along with the ``inherit_exclude`` block that clears all of them.




.. _profile-bluesky:

bluesky
=======

The ``bluesky:`` section configures the Bluesky stack a deployment brings up —
the bridge, the queue server, the BLUESKY panel and, optionally, the Tiled data
store. It accepts exactly twelve keys; a misspelled or unknown key **fails the
build** and prints the valid set:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - What it does
   * - ``port``
     - The bridge's port. Defaults to its slot in the port layout, ``10080``
       at the default base (:ref:`reference-ports`); the second plan lane takes
       the next slot up.
   * - ``tiled_enabled``
     - Deploy the Tiled data store alongside the stack.
   * - ``tiled_port``
     - Tiled's port. Defaults to the layout's ``10070``.
   * - ``second_lane``
     - Run a second plan lane, so one deployment serves both its live
       machine and its virtual accelerator.
   * - ``plan_dir``
     - A directory of your facility's own plans — see
       :doc:`/how-to/bluesky/write-plans`.
   * - ``excluded_plans``
     - Plans to remove from the catalog entirely, e.g. ``[orm]``.
   * - ``device_page_size``
     - How many devices the bridge lists at once (default 500). A larger set
       is served a page at a time and can be narrowed by an exact name
       prefix. The same number decides when a refusal for an unknown device
       stops listing every device it does know and gives a count instead.
   * - ``settle_timeout_s``
     - How long a plan write waits for the readback to reach its demand
       before the move fails and the plan aborts (default 5.0 seconds). Raise
       it for devices that physically move; it never turns an unsettled move
       into a successful one.
   * - ``settle_tolerance``
     - How close the readback must come to the demand to count as settled, as
       an absolute difference (default ``1e-9``). This is the floor for every
       device on every lane, never a ceiling. A setpoint's own ``tolerance``
       in the facility file applies on every lane whenever it is wider. A
       setpoint without one settles, on a lane that serves the simulator,
       within its readback's motion band, ``|drift.amplitude|`` + 6 × the
       noise sigma (a ``relative`` sigma taken at the start value), and
       on a live or stand-in lane within this floor; the build warns once per
       such lane with the count. The default is a float-noise bound, right for
       a readback that a controller echoes back exactly.
   * - ``live_max_runs``
     - How many runs' live data the bridge keeps in memory, oldest dropped
       first (default 50). This is what decides how long a finished run stays
       readable in the web panel.
   * - ``live_max_bytes_per_run``
     - How many bytes of one run's values the bridge holds in memory (default
       20000000), each number counted at 32 bytes. Rows past the cap are still
       counted, so a long run reports its true length over a truncated buffer.
   * - ``external``
     - An externally-run RE Manager this deployment's bridge fronts, as a
       block of ``zmq_control_addr`` (required, the manager's 0MQ control
       socket as the bridge container dials it), ``zmq_public_key_env`` (the
       ``.env`` variable holding the manager's CURVE public key, treated as a
       secret), ``insecure_plaintext``, ``tiled_uri`` and
       ``tiled_api_key_env`` (the facility's Tiled, read by the bridge), and
       ``parameter_schemas``. No queueserver, Redis or Tiled container is
       rendered for the lane; exclusive with ``second_lane`` and
       ``tiled_enabled``.

Whether a deployment can execute plans at all is not set here: it follows from
the control system the deployment runs. See :doc:`/how-to/bluesky/queue` for
what the stack looks like when it is up.

**The control target a plan lane runs on.** The build writes it as
``services.bluesky.target`` from the lane's wiring: ``va`` beside a deployed
virtual accelerator, ``standin`` on a stand-in deployment. Two shapes are
wired outside the build:

- a lane whose Channel Access address comes from the host
  (``services.bluesky.env`` lists ``EPICS_CA_NAME_SERVERS`` or
  ``EPICS_CA_ADDR_LIST``);
- a lane fronting an external queue server (``external`` above).

There you declare it under ``config:``, as ``live``, ``va`` or ``standin``:

.. code-block:: yaml

   config:
     services.bluesky.target: live

The build refuses either shape without the key, a declaration that
contradicts the wiring it knows, a Channel Access lane with no address at all,
and a host address passed through to a lane the build already addresses.

.. _profile-optimizer:

optimizer
=========

The ``optimizer:`` section deploys the optimizer service, which tunes machine
variables against an objective with Bayesian optimization (Xopt), and the Redis
store that keeps its jobs. The block's presence is the switch. It accepts
exactly two keys; a misspelled or unknown key **fails the build** and prints
the valid set:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - What it does
   * - ``port``
     - The service's port. Defaults to its slot in the port layout, ``10082``
       at the default base (:ref:`reference-ports`).
   * - ``environments_dir``
     - A directory of optimizer environment files (YAML), mounted read-only
       into the service. The service reads it when it starts, so a changed
       file needs a restart of the service. The key is optional: the
       environments an admin makes in the OPTIMIZER panel, and the enabled
       environment plugins, are offered with or without it.

An **environment** names the knobs a run may set and the measurements it reads
(:doc:`/how-to/optimizer/environments`). The service keeps the ones made in the
panel in ``var/state/optimizer/environments/``, in the format of the files, with
a record of every change in ``record.jsonl``. An environment that cannot be
used, such as a file with an empty range or a step larger than the range, or a
name used twice, is listed with the reason, and the others stay available. When
a file or a plugin has the name of one made in the panel, the file or the plugin
is the one served.

A knob's range is never narrowed to the channel limits. A range that goes
beyond them is refused when an environment is saved in the panel, when a run is
drafted and when it starts, and so is a knob whose channel the limits list
without a low or high limit. A draft or a start is also refused when the limits
allow no write to a knob or cannot be read. The limits are those of the run's
control target, and a read-only run is not held to them.

A knob's **largest change per write** (:ref:`optimizer-largest-change`) is the
smaller of its ``max_step`` in the environment and the ``max_step`` of its
channel limits. A draft records it for each knob as ``max_steps``, and the most
writes the run may need as ``writes``. The service sets both and replaces what a
client sends. A draft or a start is refused when the run needs more writes than
one authorization can hold. A plugin environment moves its knobs in one write, so
a range wider than the largest change the plugin states is refused too.

Every write the optimizer makes goes through the control-system connector, so
the deployment's write tier and channel limits, their ``max_step`` included, apply
to it, and its put-log entries name it as ``osprey-optimizer``. The ``max_step``
of an environment is kept by the optimizer alone. A run writes for the login
that started it: ``POST /jobs/{id}/start`` reads that login from the
``X-Osprey-Owner`` header, and the run's writes follow that login's tier (the
staged ``login_tiers`` map). A run started with no owner has every write
refused. The routes that move hardware, and those that create, change, copy or
delete an environment, are guarded by ``OPTIMIZER_LAUNCH_TOKEN``, which
``osprey up`` mints into the project ``.env``; the token says a caller may start
a run, not whose run it is. Drafts are not guarded: creating one (``POST
/optimizations``), editing it (``PUT /jobs/{id}/config``) and selecting it
(``PUT /jobs/current``) need no token. A draft write reads the target's
setpoints and writes nothing to the machine. ``GET /jobs/{id}/config`` returns
the draft's revision in its ``X-Config-Revision`` header, and
``POST /jobs/{id}/start`` must name it (``?config_revision=``): when the draft
changed since it was shown, the start answers ``409`` rather than run. A draft also records the revision of its
environment, and a start answers ``409`` when the environment changed since. It
answers ``412``, with every reason, when the machine does not answer, when the
channel limits refuse a knob, or when a largest change per write or the number of
writes is no longer the one the draft records. The image is built locally on the first
``osprey up``; set ``OSPREY_OPTIMIZER_IMAGE`` to run a published one.

The agent reaches the service through the ``optimizer`` MCP server
(:doc:`/architecture/mcp-servers`), switched on by
``claude_code.servers.optimizer.enabled: true`` under ``config:``.

A run writes only under one **write authorization** (:ref:`how-to-write-from-a-program`),
never under the owner's write switch alone, so the switch can stay off for the whole
run and turning it on does not widen the run:

* **What it asks for.** The setpoint channels the run writes, each with the
  run's resolved window. A run whose window goes beyond the environment's
  range, or with a knob the channel limits refuse, asks for nothing and ends.
  The request also names the most writes the run may need, as steps. A run makes
  one move per evaluation (``n_initial + n_iterations``) and one at completion
  when ``on_complete`` is ``apply_best`` (the default) or ``restore``, none for
  ``hold``. A move is one step when no knob has a largest change per write, and
  in a plugin environment. Otherwise it counts as one step more than the largest
  ``range / (0.99 × largest change)`` among the knobs that have one, rounded up.
  An evaluation whose objective is re-measured only reads it again and spends no
  further step. The request has an eight-hour expiry
  (``OPTIMIZER_AUTHORIZATION_EXPIRES_S``, held just under 24 hours), which more
  writes do not lengthen, and a lease the run renews every 20 seconds.
* **How it gets it.** While the owner's write switch for the target stands at
  *allowed*, the run writes its own. Otherwise it writes a request, its job's
  ``write_authorization.state`` reads ``awaiting``, and the owner approves it
  from the chip or with ``osprey write-authorization approve``. A request that
  waits longer than 15 minutes (``OPTIMIZER_AUTHORIZATION_WAIT_S``) ends the
  run ``authorization_timeout``; a cancel while it waits withdraws it. One
  authorization holds at most 100000 steps, and fewer the more channels the run
  writes and the longer their names are. A run that needs more is refused at the
  draft (``422``) and at the start (``412``), with both numbers.
* **How it ends.** A run whose authorization is spent (``auth_exhausted``),
  stopped (``auth_revoked``), expired, lapsed (``auth_lease_lapsed``) or
  written outside (``auth_range``, ``auth_channel``) ends with that reason in
  its job's error and ``write_authorization.reason``, its results so far
  saved, and writes nothing more. Nothing asks again. A run also ends when a
  knob with a largest change per write is found outside the range it searches by
  more than its readback tolerance, for example because someone else set it. A
  run that stops on the way to a point carries ``interrupted_move`` in its job and
  its results: the cause, and for each knob the last value written and whether a
  later write is in doubt. ``known: false`` there means that the run's process was
  lost and nobody recorded where it left the knobs. A cancelled or failed run
  writes nothing either: restoring its starting setpoints is the operator's
  call. A run that issued its own grant marks it revoked when it is done.
  One a person approved stands until its expiry, but once the run stops
  renewing its lease — it finished, failed or crashed — it no longer blocks
  an approval of another program on its channels, about two minutes later,
  when the approver can see the run's ledger; with none in sight it blocks
  until it expires. A paused run still renews, so it still blocks.

The results restore (``POST /results/{env}/{timestamp}/restore``, after its
preview), ``PUT /environments/{name}/variables`` and ``POST
/environments/{name}/evaluate`` each make one move under an authorization of
their own, for the login their ``X-Osprey-Owner`` header names. When no knob has a
largest change per write, and in a plugin environment, the authorization is for
exactly the values asked for, in one write. A knob that has one gets there in as
many writes as it takes, and the authorization covers the values between the
setpoint found and the value asked for. That also brings back a knob found outside
the environment's range. The service issues that grant itself, makes the move and
revokes it, which the switch allows only while it stands at *allowed*: below it the
call answers ``403`` with the refusal's reason and writes nothing; set the switch
to *allowed* from the chip and repeat the call. There is no request to approve for
a manual write; a run still asks for one.

A move that one authorization cannot cover, because it needs too many writes or
too much time, answers ``403`` and writes nothing: set the knobs to a point on the
way first. The error of a move that stopped on its way carries
``interrupted_move``, as a run does. A move cannot be cancelled, and it goes on
when the client stops waiting for the answer.

A manual write answers ``409`` while a run is under way. The reverse is not
checked: a run, or a second manual write, can start while a manual move is under
way. Wait for the answer of the call before you start either.

The restore writes the starting values to the channels the run itself wrote,
also when its environment was changed or deleted since. It answers ``409`` for a
run that did not record its environment, as older runs did not, and for a value
the channel limits refuse now. It uses the ``max_step`` of the environment as the
run had it and the one of the channel limits as they are now.

What these rules do not cover:

* **Plugin environments are trusted code.** An installed environment plugin
  runs inside the service; one that ignores the run's execution mode, or writes
  through a client of its own instead of the control-system connector, is
  outside the write authorization, the switch and the put-log. Install only
  plugins you would trust with the machine.
* **The owner header is trusted.** ``X-Osprey-Owner`` is taken as given from
  any caller holding the launch token: a token holder can start runs, and
  make manual writes while that login's write switch is at *allowed*, as any login.
  While the switch is at *allowed* a run issues its own write authorization,
  so the person who clicks Start is the only reviewer of its plan. Who is an
  admin is checked by the OPTIMIZER panel's sidecar, not by the service: a token
  holder can also create, change and delete environments under any login.
* **Drafts are open to any caller.** Any caller that can reach the service can
  edit any draft or move the current-job pointer. The revision protects a start
  only if the token-holding panel or relay forwards the revision it displayed.
  For a plugin environment, preparing a draft constructs the plugin with the
  caller's ``environment_config``.
* **The single-job slot needs Redis.** During a Redis outage longer than the
  slot's lease (about a minute) while a worker is writing, the slot can lapse
  and a second job can start.
* **Windows the service cannot close.** A cancel that lands between a run's
  last cancellation checkpoint and its completion write does not stop that
  write; a shutdown that has to kill a worker can stop it in the middle of a
  write or on the way to a point; a paused run keeps its lease renewing, so its
  authorization stays in force while it is paused; and
  ``GET /environments/{name}/pv`` reads any channel the environment's connector
  can reach.

With a writing tier the container binds the deployment's write ledger,
``var/write_ledger``, read-write as ``OSPREY_WRITE_LEDGER_DIR``: the run's
requests, its ledgers and its own grants live there, and every web terminal
reads the requests from it. The service warns at start when it cannot write
there; every write is then refused ``auth_unreadable``.

.. code-block:: yaml

   optimizer:
     environments_dir: optimizer/environments

.. _profile-change-proposals:

change_proposals
================

The ``change_proposals:`` section deploys the ``change-proposals`` service.
On :ref:`the settings page <web-terminal-settings-page>`, people propose
setting changes and send them to the admin; this service is what turns the
changes the admin accepted into one pull request on the deployment's
repository (:ref:`web-terminal-accept-change-request`). The block's presence
is the switch, so an empty block turns it on:

.. code-block:: yaml

   change_proposals: {}

It accepts one key; a misspelled or unknown key **fails the build** and prints
the valid set:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - What it does
   * - ``port``
     - The service's port. Defaults to its slot in the port layout, ``10086``
       at the default base (:ref:`reference-ports`). The port is published on
       the host's loopback address only.

Without the block, people can still propose, send, accept and decline
changes; only previewing and preparing the pull request are refused, with a
sentence saying that pull requests are not set up.

The service runs in a container of its own and is the one place the forge
token for settings changes lives: no web terminal and no agent container is
handed it. Only an admin's terminal can reach it, and it reads the change
requests without writing them. Without a login roster, the single user counts
as the admin only while ``deployment.bind_address`` and the ``host`` under
``web_terminal:`` are both loopback addresses, which is the default.

Name the forge in the deployment's ``.env``. The token is a secret and must
not go into a committed file. These variables reach this service's container
only, with no list to keep in ``profile.yml``. Run ``osprey up`` again after
changing them.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Value
   * - ``CHANGE_PROPOSALS_FORGE``
     - ``gitlab`` or ``github``.
   * - ``CHANGE_PROPOSALS_FORGE_URL``
     - The forge's address. Required for GitLab (``https://gitlab.com`` or your
       own server). For GitHub it defaults to ``https://api.github.com``; set
       it to the API address of a GitHub Enterprise server.
   * - ``CHANGE_PROPOSALS_PROJECT``
     - The deployment's repository: ``group/project`` on GitLab, ``owner/name``
       on GitHub.
   * - ``CHANGE_PROPOSALS_TOKEN``
     - A token that can push a branch and open a request. Give it the least
       the forge allows for that: on GitLab a project access token with the
       ``api`` scope and the Developer role, on GitHub a fine-grained token
       limited to this repository, with read and write access to its contents
       and pull requests. Either token can do more than that on the
       repository; protect the base branch on the forge so the token
       cannot write to it.
   * - ``CHANGE_PROPOSALS_BASE_BRANCH``
     - The branch pull requests are opened against. Default ``main``.
   * - ``CHANGE_PROPOSALS_PROFILE_DIR``
     - The folder in the repository that holds ``profile.yml``. Default ``.``,
       the repository's root.

With the block present and the forge left unset, the service still starts,
and preparing a pull request is refused with the same sentence. Before it opens
a pull request, the service checks each change against the base branch and runs
the build's checks on the files it would write; a refusal opens nothing and
returns the changes to accepted, as does a pull request that fails to open
(the branch it made is deleted). A preparation holding a limits change for
limits kept in a separate machine repository is refused. The image is built
locally on the first ``osprey up``; set ``OSPREY_CHANGE_PROPOSALS_IMAGE`` to
run a published one.

.. _profile-live-switches:

live-switches
=============

The ``live-switches`` service keeps the admin's own-login safety switches: a
check an admin turned off for their own login under :ref:`Settings › Checks
<web-terminal-live-switches>`, with its end time and reason when there are
ones, and the history of every move and every expiry. It holds one directory
per admin login under ``var/live_switches/`` at the repository root, outside
the render, so a rebuild keeps every switch.

No profile key turns it on. ``osprey build`` adds it to a multi-user
deployment whose roster has an access level with the admin flag
(``web.config_panel.enabled``), and never to a single-user deployment. A
single-user terminal keeps its switches in its own process, so a switch-off
there ends when the terminal restarts.

It is the one container that writes the switch store, and only an admin's
terminal can reach it. An admin's terminal
reads only its own login's directory and moves a switch by relaying the move to
the service, which writes only that admin's directory; no other container sees
the store. A move made on the agent's panel credential is refused before it
reaches the service. Every move and every expiry is recorded in :doc:`the agent
record </reference/contracts/audit-trail>` under the service's own name.

Its port is the port layout's ``live_switches`` slot, ``10087`` at the default
base (:ref:`reference-ports`), published on the host's loopback address only.
The build writes it to ``services.live_switches.port`` in the rendered
``config.yml``. The image is built locally on the first ``osprey up``; set
``services.live_switches.image``, or ``OSPREY_LIVE_SWITCHES_IMAGE`` for one
shell, to run a published one.

Two things the service does not cover: the admin's terminal holds the
per-login secret it relays moves with, as it does for ``change-proposals``,
so whatever can act as that terminal process can move that admin's switches;
and under ``auth.method: none`` a move rests on open mode's egress gate
(:ref:`open mode <multi-user-open-mode>`).
