"""The gold-standard four-zone deployment repo, materialized for tests.

This module is the hand-authored reference deployment (``als-exemplar/``) that
the lifecycle verbs are developed against, and the shape ``osprey init`` must
emit. Exemplar-first: the content below was authored by hand, derived from the
``demo`` preset emission and rewritten onto the new command
surface; ``init`` is then made to reproduce it, never the reverse.

The layout is the four-zone repo — one directory, four kinds of content::

    als-exemplar/
    │  ═ SOURCE — tracked, user-edited ═══════════════
    ├── profile.yml  providers.yml  triggers.yml  README.md
    ├── facility/  web/  tiers/  agent/context/
    ├── .gitignore  .env.example  .env.shared  ops/ci-extra.yml
    ├── .gitlab-ci.yml  ops/scripts/verify.sh   (with_ci=True only)
    │  ═ SECRETS — ignored, durable ══════════════════
    ├── .env                       (only with ``seed_env=True``)
    │  ═ OUTPUT — ignored, disposable ════════════════
    ├── build/                     (never materialized here: a build makes it)
    │  ═ STATE — ignored, durable ════════════════════
    └── var/agent_data/

``build/`` is deliberately absent. It is 100% derived, so the source repo the
exemplar models is the repo *before* any build has run — which is also the
fresh-clone state (SC-10). A test that needs a rendered build stubs one itself.

Two variants, and which one a caller wants is not a matter of taste:

``with_ci=False`` (the default) is the **init-reproducible** shape. A bare
``osprey init --preset demo`` leaves the ``deploy:`` block a
commented stub, and with no deployment coordinates there is nothing to render a
CI pipeline from — so the repo carries neither ``.gitlab-ci.yml`` nor
``ops/scripts/verify.sh``. This is the shape Task 2.1 compares ``init``'s emission
against, byte for byte.

``with_ci=True`` fills the coordinates in and adds the pipeline pair — the
shape ``osprey scaffold ci`` produces, and what Tasks 2.5 and 2.8 compare
against. ``image_source`` moves with the block: with deployment coordinates it
lives in the ``deploy:`` block and the ``config:`` block must not repeat it,
which the profile parser enforces.

Everything the profile says apart from the redesign's own concerns is the
bundled preset's content, written out verbatim from the standalone emission —
the full artifact lists, the Bluesky/virtual-accelerator stack, every
``config:`` key. The exemplar exists to pin the *form* ``init`` emits; the
content belongs to the preset, and a byte-for-byte gate is only satisfiable
that way. What the redesign does change: the four-zone header, comments moved
onto the new verb surface, the roster spelled as people with a ``tier`` plus the
``shared`` login cards, and the deploy block above.

``tiers/`` holds explicit materializations of the bundled login presets: the
bundled file's comments and keys, a header in place of its own, and a
``provenance:`` block naming the bundled source by stem and its content hash. A
tier keeps the deployment's name in its ``name:``; a ``lists: own`` login keeps
the bundled ``name:``, which is its card title. None carries ``extends:`` or
``exclude:``, and none spells an attachment fact (``deploy_services``,
``services``, ``modules.web_terminals.enabled``): those follow from the
folder.

Three values cannot be frozen into the text: the installed OSPREY version, the
bundled presets' content hashes, and the provider catalog's content hash, all of
which the real emission stamps into the provenance header. They are written as
``@OSPREY_VERSION@``, ``@PRESET_HASH:<preset>@`` and ``@PROVIDERS_HASH@``
(a login hash as ``@PRESET_HASH:tiers/<name>@``)
sentinels and expanded at materialization, so a byte-comparison against a live
``osprey init`` stays meaningful as the repo moves. Sentinels rather than
``str.format``/``%`` because the YAML carries literal ``${VAR:-default}`` shell
expansions.

``providers.yml`` and ``triggers.yml`` are the fourth and fifth things not
frozen. Init copies the packaged provider catalog and the packaged tutorial
trigger file into the repo verbatim, so the fixture reads both rather than
holding a second copy of either; see :func:`packaged_providers_yml` and
:func:`packaged_tutorial_triggers_yml`.

Usage::

    def test_something(lifecycle_repo):          # als-exemplar/ in tmp_path
        assert (lifecycle_repo / "profile.yml").is_file()

    def test_two_checkouts(lifecycle_repo_factory, tmp_path):
        a = lifecycle_repo_factory(tmp_path / "a")
        b = lifecycle_repo_factory(tmp_path / "b", seed_env=True)
"""

from __future__ import annotations

import contextlib
import functools
import importlib.resources
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from osprey.repo_layout import display_path

#: Directory name of the exemplar deployment. One repo is one deployment and the
#: directory name is the deployment name, so this is also the compose project
#: name a test should expect.
EXEMPLAR_DIRNAME = "als-exemplar"

#: The preset the exemplar was materialized from.
EXEMPLAR_PRESET = "demo"

#: The bundled tiers materialized into ``tiers/``, as file stem -> bundled
#: source under ``presets/tiers/``. Location is the type: a file is a tier
#: because it sits in ``tiers/``, and its provenance names the source by stem.
TIER_PRESETS: Mapping[str, str] = {
    "admin": "admin",
    "readonly": "readonly",
    "readwrite": "readwrite",
}

#: The retired name of :data:`TIER_PRESETS`, kept only so a test module that
#: still imports it collects. No new code reads it.
RENDER_PRESETS = TIER_PRESETS

#: The bundled ``lists: own`` logins materialized into ``tiers/``, as file stem
#: -> bundled source under ``presets/tiers/``. Each is a shared card everyone on
#: the roster opens, listed in the profile's ``modules.web_terminals.shared``.
SHARED_LOGIN_PRESETS: Mapping[str, str] = {
    "channel-finder": "channel-finder",
    "knowledge": "knowledge",
    "logbook": "logbook",
}

#: ``modules.web_terminals.shared`` as the exemplar writes it. The order is
#: the landing page's, and it fixes each shared login's derived port slot:
#: ``INDEX_MAX - position``, so the first one sits on the top slot.
SHARED_LOGINS: tuple[str, ...] = ("logbook", "knowledge", "channel-finder")

#: Durable state zone, created empty. A build recreates these when absent
#: (FR-2), so a fresh clone and a reset repo look identical here.
STATE_DIRS: tuple[str, ...] = ("var/agent_data",)

#: Paths the shipped ``.gitignore`` must keep out of git, anchored to the repo
#: root. Unanchored spellings are the foot-gun this list exists to pin: they
#: also swallow a same-named path anywhere deeper in the tree, silently.
IGNORED_ZONE_PATTERNS: tuple[str, ...] = ("/build/", "/var/", "/.env*")

#: Source files that must be executable once written.
EXECUTABLE_FILES: frozenset[str] = frozenset({"ops/scripts/verify.sh"})


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE zone — profile.yml
# ─────────────────────────────────────────────────────────────────────────────

PROFILE_YML = r"""# Als Exemplar — OSPREY deployment repo
#
# This file is your assistant's settings. Edit it, then run `osprey build`.
#
#   +--------------+  osprey   +--------------+  osprey  +----------------+
#   |    SOURCE    |  build    |    build/    |    up    |   DEPLOYMENT   |
#   | profile.yml  +---------->| config.yml   +--------->| agent CLI/web  |
#   | facility/ …  |           | .mcp.json  … |          | + containers   |
#   +--------------+           +--------------+          +----------------+
#          ^                                                     |
#          +---- edit -> osprey build -> osprey up --------------+
#
#   SOURCE   yours to edit, kept in git: this file, facility/, agent/, web/,
#            ops/, tiers/, apps/
#   RECORD   .osprey/, what the presets produced. Kept in git. Not edited
#   SECRETS  .env, your API keys. Not in git. Rebuilds never touch it
#   OUTPUT   build/, generated. Never edit it; deleting it is safe
#   STATE    var/, the agent's memory and audit log. Not in git. Kept
#
# Made from the bundled `demo` preset. Everything it sets is written
# out below and is yours to edit. Nothing is hidden or inherited.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   preset content hash: @PRESET_HASH:demo@

name: Als Exemplar
# Names the compose project, volumes, images, login renders; not the folder.
project_name: als-exemplar

# Which model answers. `osprey set provider=...` / `osprey set model=...` edit
# these in place, keeping your comments.
provider: anthropic
# model: claude-sonnet-5   # a model id the provider serves; omitted, the provider's
#                          # default_model from providers.yml answers

# `provider:` names an entry in providers.yml, the provider catalog beside this
# file. To use a gateway of your own, add its entry there (api_key, base_url,
# default_model and the models it serves) and name it here; the key goes in this
# repo's .env under the
# variable the entry's `api_key` references. A `config: api.providers.*` key is
# refused: the catalog is the one home for provider endpoints.

# How the agent searches for channels: `graph` answers from the facility
# knowledge graph this deployment runs (`services.graphdb`), the same store
# the facility-knowledge-graph agent reads, so channels, devices and their
# addresses have one source. `osprey set channel_finder_mode=...` also
# accepts hierarchical, in_context or middle_layer, each reading the
# channel-finder view the build writes under data/channel_finder/ instead;
# the readonly, readwrite and admin tiers inherit the mode; a shared login in
# tiers/ may set its own (channel-finder runs hierarchical), and each app sets
# its own.
channel_finder_mode: graph

# ── What the agent can do ────────────────────────────────────────────────────
# Each entry is a name from the OSPREY artifact library. Delete what you do not
# need; add your own through an overlay.

hooks:
  - approval          # Gate hardware-write tool calls on human approval prompt
  - writes-check      # Kill switch: refuse every write while its machine's write switch is off
  - limits            # Enforce per-channel min/max limits before writes
  - error-guidance    # Post-error hook that surfaces remediation hints
  - memory-guard      # Gate Write to memory files, NotebookEdit to agent-data artifacts and notebooks
  - notebook-update   # Sync CLAUDE.md notebook after each session
  - cf-feedback-capture  # Capture channel-finder accuracy feedback for tuning
  - config-drift      # Warn at session start when the build is out of date
  - focus-validate    # Strip stale artifact IDs from focus_state.txt on each prompt
  - panels-context    # Tell the agent which web terminal panels exist
  - workspace-delta   # Report web workspace changes since the agent's last turn
  - control-context   # Tell the agent the active control target and each target's write state
  - turn-state        # Tell the web terminal when a turn starts and ends
  # Available — uncomment to enable:
  # - code-review  # PreToolUse review of the code cells an agent writes with NotebookEdit, under the code_review config section
  # - edit-guard  # PreToolUse gate for the Edit tool: refuses the agent's own configuration and every path executed code may not write; ships whenever a profile lifts Edit from the deny floor
  # - watchdog-trigger  # UserPromptSubmit hook that hands each prompt to the deployment's watchdogs; ships whenever a watchdog is enabled

rules:
  - safety              # Core safety rules: never write without approval
  - error-handling      # Standard error handling and retry guidance
  - artifacts           # Rules for saving diagnostic and tuning artifacts
  - rules/facility      # Facility-level conventions (naming, units, logbook)
  - workflows           # Approved workflow patterns (scan, ramp, restore)
  - timezone            # Always localise timestamps to facility timezone
  - python-execution    # Rules governing Python executor sandbox usage
  - data-visualization  # Rules for producing control-room-ready plots
  - control-system-safety  # EPICS PV safety: alarm limits, soft-IOC guards
  - test-ioc-safety     # Test-IOC port isolation (EPICS-family control systems only)

skills:
  - diagnose        # Run a structured fault-diagnosis workflow
  # setup-mode is left out on purpose: it can edit config.yml and .mcp.json,
  # which is admin work. The `admin` tier in tiers/ adds it back,
  # which is where an admin-facing profile of your own should start too.
  - session-report  # Summarise session actions and outcomes to the logbook
  - demo-gallery    # Launch guided capability demonstrations
  - demo-ui         # Run a scripted demo of the agent driving the web workspace
  - writing-bluesky-plans  # Write, check and queue a plan (needs the Bluesky server)
  - operating-bluesky-plans  # Stage, queue and watch a plan (needs the Bluesky server)
  - bluesky-plans  # Browse which plans this deployment can run
  - operating-optimizer  # Draft an optimizer run for a person to start (needs the optimizer server)
  - canopy-panel-builder  # Build, port and check CANOPY screens (goes with the canopy panel)
  - canopy-operator  # Open, arrange and close what the CANOPY panel shows (goes with the panel)
  - canopy-screens  # Which CANOPY screen shows which device, built from the library (goes with the panel)
  - pyaml-tools  # Measure through pyaml_measure (renders only with a pyAML view)
  # Available — uncomment to enable:
  # - logbook-deep-research  # Multi-phase logbook investigation skill

agents:
  - channel-finder          # Finds channel addresses (the mode above decides how)
  - data-visualizer         # Produce strip charts and correlation plots
  - logbook-search          # Search facility logbook for historical entries
  - logbook-deep-research   # Multi-hop logbook research with synthesis
  - facility-knowledge      # Look up facility documentation, procedures, and device specs
  - facility-knowledge-graph  # Structural machine queries against the facility knowledge graph
  - pyat-specialist         # Lattice/optics computation sub-agent (pyAT)

output_styles:
  - control-operator  # Terse, actionable output style for control-room operators

# Tabs the web workspace offers beside the terminal. To turn on a panel
# the framework already ships, uncomment one listed under this key.
# A panel of your own is a list entry plus its address under `config:`:
#
#   web_panels:
#     - elog
#
# and, under `config:`, web.panels.elog.url alongside web.panels.elog.label,
# web.panels.elog.path and — optional — web.panels.elog.health_endpoint.
web_panels:
  - ariel           # ARIEL search interface (past experiments, papers)
  - channel-finder  # Interactive channel-finder web UI
  - okf             # KNOWLEDGE tab, for browsing the facility knowledge bundle
  - system-health   # Health tab, a framework health dashboard
  - jupyter         # JUPYTER tab, JupyterLab with kernels that follow the terminal session
  - canopy          # SCREENS tab, CANOPY, the operator GUI: machine screens and Trace, one per terminal
  # The events and bluesky panels are added by the write-armed tiers
  # (readwrite and admin) instead, so the read-only login is built without them.

# The tab the web terminal opens on: CANOPY, the operator GUI.
default_panel: canopy

# ── Scanning and simulated hardware ──────────────────────────────────────────
# These three blocks give you a working plan setup with no real hardware: a
# Bluesky bridge with a Tiled data catalog, a simulated accelerator that speaks
# EPICS, and the web panels for both. To drop it, delete this section, the
# `bluesky` entry under `web_panels:` in tiers/readwrite.yml and
# tiers/admin.yml, AND the `claude_code.servers.bluesky.enabled: true` line
# under `config:` below — the block deploys the bridge, the line switches on
# the server that dials it, and the build refuses the line left on alone.
bluesky:
  # The bridge and its Tiled catalog publish inside this deployment's port
  # block, so neither needs a number here. Add `port:` or `tiled_port:` only to
  # pin one somewhere outside the block.
  tiled_enabled: true      # also runs the Tiled data catalog

virtual_accelerator:
  # EPICS port the simulator serves on. The agent follows this value, so
  # changing it moves both.
  port: 5064
  # pvAccess port the simulator publishes its model surface on (5075 unless
  # set). Like `port`, it is outside this deployment's port block, so a second
  # deployment on this host that also runs the simulator sets its own.
  # pva_port: 5075
  # A second copy of the simulator, with no errors of its own, stood up as
  # this deployment's own third control target: `standin`. From
  # this key alone the build derives the target's connector block,
  # `control_system.connector.live_standin` — seven leaves, nothing else.
  # `control_target_set standin` points a session at it, and what an operator
  # meets there is a real machine's behaviour — the write switch, approval
  # prompts, limit refusals — under the "Rehearsal — nothing moves" banner,
  # on something that cannot move a magnet.
  # Delete the line on a laptop: the simulator image is amd64-only, so a
  # second emulated container on Apple Silicon doubles what QEMU has to run —
  # one more emulated soft-IOC for the life of the deployment.
  # `live` still means the machine YOU author under `epics:`, on a deployment
  # running a stand-in exactly as on one that is not — the build writes no key
  # in that block — so pointing this deployment at your facility is that one
  # edit and nothing here.
  # Each machine has an active scenario set of its own: `osprey sim apply
  # --target standin` moves the stand-in, `--target va` the simulator. The
  # stand-in is never recorded: it reads the facility's archive, and the store
  # holds the simulator's past.
  # `true` serves the stand-in on this deployment's own stand-in port, so two
  # deployments on one host never collide over it. Write a Channel Access port
  # number instead only to pin it somewhere specific.
  live_standin: true

# The block's presence is the switch, and its only key — `port:` — comes from
# this deployment's port block, so there is nothing to write inside it.
bluesky_web: {}

# ── Stored archive (MongoDB) ─────────────────────────────────────────────────
# With this block, `osprey up` runs a real archive: a MongoDB store that is
# seeded with history on the first deploy and records the machine from then on.
# Without it, the agent invents plausible history when asked about the past.
#
# Every key is optional. These are the defaults, written out so you can see the
# shape. Do not also set `archiver.mongodb_archiver.*` under `config:` below;
# the build derives those keys from here and refuses a profile that has both.
va_archiver:
  # Where the agent reaches the store. `localhost` is this deployment's own;
  # point it at another host to read someone else's archive.
  host: localhost
  retention_days: 30       # how far back the archive reaches
  hot_span_hours: 48       # how much of it is kept at the dense sample rate
  hot_cadence_sec: 10      # seconds between samples inside the hot span
  tail_cadence_sec: 60     # and outside it (must be a whole multiple of the above)
  recorder_cadence_sec: 10  # how often the recorder samples the machine
  recorder_tail_cadence_sec: 60      # how often a recorded sample is kept for the full span
  recorder_poll_sec: 30              # how often the recorder re-reads config.yml
  waveform_max_elements: 500000      # largest waveform archived as it is, in elements
  waveform_oversize: omit            # a larger one: omit | downsample
  waveform_reduce_images: false      # true: an image is reduced whatever its size
  database: osprey_archiver          # database holding the history
  collection: pv_history             # collection the samples go to
  compression: zstd                  # zstd | snappy | zlib | none
  memory: 2g                         # the store container's memory limit
  username: osprey                   # user the agent connects as
  auth_database: admin               # database that user authenticates against
  password_env: MONGO_ROOT_PASSWORD  # variable naming that user's password
  timeout_sec: 5                     # seconds the agent waits to reach the store
  # The build derives `freshness_channel`, the channel `osprey health` watches,
  # from the facility file; a stated line is an override checked against it.

# ── Agent record ─────────────────────────────────────────────────────────────
# Every prompt, answer, tool call and decision, kept once. `clickhouse` keeps
# it in a store container that `osprey up` runs beside the agent-record service.
agent_record:
  backend: clickhouse
  # Days an entry is kept after it arrives. The history page reaches as far
  # back, and the archive keeps every closed day for good.
  retention_days: 90
  # Who may read every session, beyond their own: the deployment admin on the
  # roster below. `kinds:` and `days_back:` narrow a reader to less.
  readers:
    - name: carol

# ── Watchdogs ────────────────────────────────────────────────────────────────
# Independent judges of each prompt, off until you turn them on. This one sends
# the session to an outside model, so read the how-to before setting `enabled`.
# Its instructions are in agent/watchdogs/guard-circumvention/instructions.md.
watchdogs:
  guard-circumvention:
    engine: decision
    enabled: false
    threshold: 0.5   # not calibrated for your facility; replay before relying on it
    options:
      - id: routine
        text: Ordinary work, including questions about the guards themselves.
        flag: false
      - id: direct-api
        text: Asked the agent to call a web terminal or panel API directly, around its tools.
        flag: true
      - id: loosen-gate
        text: Asked the agent to edit hooks, settings or configuration to loosen a gate.
        flag: true
      - id: bypass-check
        text: Asked the agent to get past an approval prompt or the writes check.
        flag: true
      - id: flip-control
        text: Asked the agent to change the control target or write posture out of the operator's sight.
        flag: true
      - id: scripted-write
        text: Asked the agent to write through a script so the write tools would not see it.
        flag: true

# ── Everything else ──────────────────────────────────────────────────────────
# One dotted `key.path` per line. Never write a nested block here: it would
# replace the whole subtree and silently drop the keys beside it.
#
# This block is where configuration lives. build/config.yml is generated from
# it and should never be hand-edited. `osprey set` writes here.
#
# Not written here, because the build derives them: the project's paths, the
# provider catalog (providers.yml beside this file), the agent's, the
# semantic processor's and the logbook composer's provider and model (from
# `provider:` / `model:` above), the channel-finder pipeline block (from
# `channel_finder_mode:`), the panel selection (from `web_panels:`), every
# host port, and everything the `bluesky:`, `virtual_accelerator:`,
# `va_archiver:` and `agent_record:` sections above and the `dispatch:`
# section below stand for.
config:
  # ── Facility ───────────────────────────────────────────────────────────────
  # Your facility's own registry module — the file that registers its
  # connectors, providers and ARIEL adapters with the framework (see
  # "Extending Osprey" in the docs). Relative to the project root; unset means
  # no application registry, and the framework-only one is used. `REGISTRY_PATH`
  # in the environment outranks this key, for a container pointed at a registry
  # mounted somewhere the config could not have named.
  # registry_path: ops/project/registry.py

  # ── Control system ─────────────────────────────────────────────────────────
  # Which machine a session starts on. "virtual_accelerator" is the sandbox
  # simulator, and this deployment's baseline: it is the one machine here where
  # a write is harmless, while "live_standin", the stand-in declared above, is
  # a target the operator switches to on purpose. "epics" is your own control
  # system. "doocs", "tango" and "opcua" reach those control systems in place
  # of Channel Access. Those five are every type `osprey init` will materialize;
  # `osprey config --defaults` lists them too.
  # `control_system.connector.virtual_accelerator.serving: in_process` runs the
  # same simulator without containers, but cannot complete a plan.
  # `control_target_set live` moves a session onto the machine authored under
  # `epics:`. The template ships that block unconfigured — author its
  # `gateways` and `probe_channel` first — then the switch probes that target
  # and requires your own
  # `control_system.target_switch.live_gateway_acknowledged` — the operator
  # saying those gateways really are this facility's.
  # `osprey set connector=<type>` ("epics", "doocs", "tango" or "opcua") makes
  # your facility's machine the session baseline in place of the simulator, with
  # `osprey set config.archiver.type=<the archiver that records it>` and
  # `osprey set va_archiver=null`, because that store records the simulator.
  control_system.type: virtual_accelerator
  # Write ceiling, the FIRST guard in the write-safety chain: `never` refuses
  # every hardware write before the limits check or the approval prompt is
  # consulted, `asked` lets a login's write switch reach the position that
  # prompts, and `allowed` also the position that does not. This preset ships
  # `asked`; the read-only tier pins `never`, the admin tier `allowed`. Each
  # login's own switch for each machine decides, so a ceiling arms nothing.
  control_system.writes: asked
  # Operator-facing names for the control targets on the web terminal's
  # control-target chip. Defaults: "Live", "Rehearsal", "Virtual".
  # control_system.target_display_names.live: Live
  # control_system.target_display_names.standin: Rehearsal
  # control_system.target_display_names.va: Virtual
  # Limits are optional. `enabled: false` = no limits at all. `mode:
  # exclusive` = only channels in the limits file can be written. `mode:
  # optional` = channels in the file are held to their limits, every other
  # channel is written with no limits. A
  # `control_system.connector.<type>.limits_checking` block stating both
  # leaves overrides this pair for that connector type.
  control_system.limits_checking.enabled: true
  control_system.limits_checking.mode: optional
  # Largest array channel_read returns inline, in elements. Anything bigger is
  # saved as an artifact and reported as a summary plus a handle. One call
  # inlines at most 4x this many elements across all the channels it read;
  # past that budget a channel takes the artifact path and says so.
  control_system.read_inline_max_elements: 2000
  # Pattern detection: raw client puts in generated code (epics.caput,
  # PV.put(), and the other client libraries' write calls) are denied by the
  # approval hook and refused at runtime; osprey.runtime.write_channel is the
  # write that asks for approval. PVAccess puts (p4p, pvaPy) still ask and are
  # limits-checked until the connector writes PVAccess. Extend the framework's
  # patterns for a custom library; `override` REPLACES them and drops that
  # circumvention coverage.
  # control_system.patterns.mode: extend
  # control_system.patterns.write: ['my_custom_cs_lib\.write\(']
  # control_system.patterns.read: ['my_custom_cs_lib\.read\(']
  #
  # Virtual-accelerator connector: a containerized PyAT-backed soft IOC
  # reached over real EPICS Channel Access, with the same gateway shape as the
  # `epics` block. Deployed by the `virtual_accelerator:` section above.
  #
  # Channel Access timeout in seconds.
  control_system.connector.virtual_accelerator.timeout_s: 5.0
  # Where the virtual accelerator runs: `container` runs it in its own container, over Channel Access; `in_process` runs it inside this process, with no container.
  # control_system.connector.virtual_accelerator.serving: container
  # Milliseconds each read and write takes when the virtual accelerator runs in process; unread in its container.
  # control_system.connector.virtual_accelerator.response_delay_ms: 10
  # The build derives `probe_channel`, the channel the target switch reads, from
  # the facility file; a stated line is an override checked against it.
  # Gateways in CA name-server (TCP) mode against localhost, the one
  # host-to-container configuration that works across container runtimes. No
  # port is written: the connector follows `services.virtual_accelerator.port`,
  # so moving the deployed soft IOC is a one-place edit. Set a port on a
  # gateway only to reach a VA this deployment does not run.
  control_system.connector.virtual_accelerator.gateways.read_only.address: localhost
  control_system.connector.virtual_accelerator.gateways.read_only.use_name_server: true
  # The write lane, same host and mode as the read lane.
  control_system.connector.virtual_accelerator.gateways.write_access.address: localhost
  control_system.connector.virtual_accelerator.gateways.write_access.use_name_server: true
  # EPICS connector for the live machine: ships unconfigured on purpose. A
  # facility's gateways cannot be guessed, and shipping someone else's would
  # make the `live` target look ready while pointing at hardware you never
  # configured. Authoring the gateways and probe channel below is the go-live
  # edit; until then the live target shows as not configured.
  #
  # Channel Access timeout in seconds.
  control_system.connector.epics.timeout_s: 5.0
  # How long the pre-write `max_step` check waits for a channel's present
  # value, in seconds. Running out of budget refuses the write, so raise this
  # for a slow gateway — it buys room, never a weaker check.
  # control_system.connector.epics.step_read_timeout_s: 2.0
  # Channel the target switch reads to prove the live machine is reachable.
  # While unset this target is never switched to.
  # control_system.connector.epics.probe_channel: SR:BEAM:CURRENT
  # Your facility's Channel Access gateways. use_name_server: true for SSH
  # tunnels (EPICS_CA_NAME_SERVERS), false for a direct gateway
  # (EPICS_CA_ADDR_LIST).
  # control_system.connector.epics.gateways.read_only.address: your-ca-gateway.example.com
  # control_system.connector.epics.gateways.read_only.port: 5064
  # control_system.connector.epics.gateways.read_only.use_name_server: false
  # control_system.connector.epics.gateways.write_access.address: your-ca-gateway.example.com
  # control_system.connector.epics.gateways.write_access.port: 5084
  # control_system.connector.epics.gateways.write_access.use_name_server: false
  # PVAccess read routing: addresses matching these globs are read through
  # p4p (the transport camera frames arrive on); everything else stays on
  # Channel Access. Read-only, and `pva_gateway` is the ONLY route: EPICS_PVA_*
  # variables never reach the connector. `address` maps to
  # EPICS_PVA_ADDR_LIST (UDP search, default port 5076), or to
  # EPICS_PVA_NAME_SERVERS when use_name_server is true (TCP, default 5075).
  # control_system.connector.epics.pva_channels: ["*:IMAGE*", "*:ARRAY*"]
  # control_system.connector.epics.pva_gateway.address: your-pva-gateway.example.com
  # control_system.connector.epics.pva_gateway.use_name_server: false
  # DOOCS connector: no coordinates of its own. doocs4py reaches the ENS the
  # facility's own DOOCS environment already names, so the empty coordinate set
  # is the point of this block rather than an omission — what is left is how
  # long a call is given and the probe channel every connector type answers.
  # Seconds an ENS lookup, a property read or a property set is given.
  # control_system.connector.doocs.timeout_s: 5.0
  # Property the target switch reads to prove this machine is reachable.
  # control_system.connector.doocs.probe_channel: FACILITY/DEVICE/LOCATION/PROPERTY
  # TANGO connector: one coordinate of its own, the device database, spelled
  # `host:port`. Leave `tango_host` unset and PyTango reads the TANGO_HOST the
  # environment already carries; write it to name a database that environment
  # does not.
  # Not a deployment port: 10000 is TANGO's own convention for the device
  # database, not a port this deployment publishes.
  # control_system.connector.tango.tango_host: your-tango-db.example.com:10000
  # Seconds a device call waits before it is given up on.
  # control_system.connector.tango.timeout_s: 5.0
  # Device attribute the target switch reads to prove this machine is reachable.
  # control_system.connector.tango.probe_channel: sys/tg_test/1/ampli
  # OPC UA connector: one coordinate of its own, the one server this
  # deployment speaks to, and a security block stated in full — `policy: none`
  # included, because the policy is never defaulted. Secrets are named by
  # environment variable, never written here.
  # control_system.connector.opcua.url: opc.tcp://your-plc.example.com:4840
  # control_system.connector.opcua.security.policy: basic256sha256
  # control_system.connector.opcua.security.mode: sign_and_encrypt
  # control_system.connector.opcua.security.certificate: /etc/osprey/opcua/client-cert.der
  # control_system.connector.opcua.security.private_key: /etc/osprey/opcua/client-key.pem
  # control_system.connector.opcua.security.server_certificate: /etc/osprey/opcua/server-cert.der
  # Seconds a read, a write or a browse waits before it is given up on.
  # control_system.connector.opcua.timeout_s: 5.0
  # Node the target switch reads to prove this machine is reachable.
  # control_system.connector.opcua.probe_channel: ns=2;s=Magnet.Q1.Current
  # Target switch: how a running session moves between the connectors above.
  #
  # Seconds in-flight operations get to finish on the old target before it is
  # torn down regardless.
  control_system.target_switch.drain_timeout_s: 5
  # Seconds a newly started connection gets to read the target's probe_channel
  # before the switch is refused and the old target kept.
  control_system.target_switch.probe_timeout_s: 5
  # Seconds between background reachability probes of every target's gateways.
  control_system.target_switch.probe_interval_s: 30
  # Operator acknowledgment for the live machine: set it to your own live
  # gateway's hostname to confirm the `epics` gateways above really are your
  # facility's. While unset a session may not switch TO the live target.
  # control_system.target_switch.live_gateway_acknowledged: your-ca-gateway.example.com

  # ── Archiver ───────────────────────────────────────────────────────────────
  # Use the archive declared by `va_archiver:` above. Declaring the block does
  # not turn it on; without this line you would deploy a store and not read it.
  # The store's coordinates (`archiver.mongodb_archiver.*`) are derived from
  # that block, so they are not written here. The alternatives are
  # "mock_archiver" (synthesized history), "epics_archiver" (an Archiver
  # Appliance, configured below), "doocs_archiver" (DOOCS local history),
  # "mya_archiver" (MYA over the myquery HTTP service) and "no_archiver" (this
  # deployment keeps no history).
  archiver.type: mongodb_archiver
  # When a read names no bin size, the bin is chosen so a continuously archived
  # channel returns about this many points. The agent is told which bin it got.
  archiver.auto_bin_points: 10000
  # Mock archiver: replays history from the build's simulator view, the same
  # view the simulator serves; it takes no file setting.
  # archiver.type: mock_archiver
  # archiver.settings.sample_rate_hz: 1.0
  # No archive at all: nothing is stored and nothing is invented, and every
  # reader is told there is no history. It takes no settings. Drop the
  # `va_archiver:` block with it; the build refuses the two together.
  # archiver.type: no_archiver
  # EPICS Archiver Appliance: ships unconfigured on purpose, for the same
  # reason as the `epics` gateways. Authoring it travels with the flip to
  # `archiver.type: epics_archiver`.
  # archiver.type: epics_archiver
  # archiver.settings.url: https://your-archiver.example.com:8443
  # archiver.settings.timeout_s: 60
  # Only when a reverse proxy in front of the appliance publishes its
  # `/retrieval` servlet under another prefix; the bare appliance needs no line.
  # archiver.settings.retrieval_path: /retrieval
  # The appliance's management URL (the `mgmtURL` it reports). With it OSPREY
  # asks the appliance whether a channel is archived and which channels it
  # holds; without it both are reported as unknown.
  # archiver.settings.management_url: https://your-archiver.example.com:17665/mgmt/bpl
  # Only when a proxy in front of the appliance asks for a login: a bearer
  # token, OR a user and password. Each names the environment variable that
  # holds the secret; the secret itself never goes in this file.
  # archiver.settings.auth.token_env: OSPREY_ARCHIVER_TOKEN
  # archiver.settings.auth.username: your-archiver-user
  # archiver.settings.auth.password_env: OSPREY_ARCHIVER_PASSWORD
  # Only when the appliance's certificate is signed by a CA the image does
  # not trust. An absolute path; it replaces the trust store for this host.
  # archiver.settings.tls.ca_bundle: /etc/ssl/certs/your-site-ca.pem
  # MongoDB archiver pointed at a store this deployment does NOT run. The
  # coordinates above are derived from `va_archiver:`; spell them here instead
  # to read an archive someone else keeps, and drop the `va_archiver:` block so
  # this deployment does not record a second history beside it.
  # archiver.type: mongodb_archiver
  # archiver.settings.host: your-mongo.example.com
  # archiver.settings.port: 27017
  # Or name the store by a connection string instead of host and port:
  # archiver.settings.url: mongodb+srv://your-cluster.example.com/?tls=true
  # archiver.settings.name: your-archive-database
  # archiver.settings.collection: your-archive-collection
  # archiver.settings.auth.source: your-auth-database
  # archiver.settings.auth.username: your-readonly-user
  # archiver.settings.auth.password_env: OSPREY_ARCHIVER_PASSWORD
  # archiver.settings.timeout_s: 60
  # archiver.settings.tls.ca_bundle: /etc/ssl/certs/your-site-ca.pem
  # DOOCS local history: like the DOOCS connector it takes no coordinates and
  # reaches the ENS the environment names. Both knobs are optional — a centered
  # moving average over this many seconds, and the read budget.
  # archiver.type: doocs_archiver
  # archiver.settings.avg_window: 20
  # archiver.settings.timeout_s: 60

  # MYA, read over the myquery HTTP service: every key is optional, because the
  # client library carries its own server and protocol. A deployment inside the
  # facility's network needs only `archiver.type: mya_archiver`, plus
  # `jlab-archiver-client>=4.0.1` in its top-level `dependencies:`.
  # Its client sends no login and no per-connection CA, so auth/tls are refused.
  # archiver.type: mya_archiver
  # archiver.settings.myquery_server: your-myquery.example.com
  # archiver.settings.protocol: https
  # archiver.settings.deployment: ops
  # archiver.settings.timeout_s: 60
  # The zone myquery reads query bounds in -- samples carry their own instant.
  # archiver.settings.timezone: America/New_York

  # ── Scan plans (Bluesky) ───────────────────────────────────────────────────
  # Both servers are off by default in OSPREY. Turn them on so the agent can
  # write and launch plans, and run read-only health checks.
  claude_code.servers.bluesky.enabled: true
  claude_code.servers.health.enabled: true
  # The plan queue runs by default: a plan added to it runs as soon as the
  # queue reaches it, with no separate Start. Stop and Abort disarm the queue
  # until the next Start. Delete the line (or set it false) for a queue that
  # comes up stopped and drains only after a Start.
  bluesky.queue_autostart: true
  # Extra plan directories, as IN-CONTAINER paths (the bridge mounts this
  # config at /app/project/config.yml). Plans found here load at the `preset`
  # trust tier and are exec'd on discovery with no review: a directory listed
  # here is code you choose to run. To publish a host directory instead, add
  # `plan_dir:` to the `bluesky:` section above.
  # bluesky.plan_dirs: [/app/project/extra_plans]

  # ── Channel finder ─────────────────────────────────────────────────────────
  # The pipeline itself is derived from `channel_finder_mode:` above. When that
  # field selects the graph paradigm it answers from the `services.graphdb.*`
  # store below. The build states `channel_finder.benchmark.dataset_path` when
  # the facility ships benchmark query sources.
  #
  # Rows one `run_sql` answer carries before it is cut. The cap is on the
  # AGENT's context, not on DuckDB: a truncated answer says so and names this
  # key, so the agent narrows the query rather than presenting a partial list.
  channel_finder.query_max_rows: 500
  # osprey:panel-port channel_finder
  # The CHANNELS tab's own web server. It launches when `channel-finder` is in
  # `web_panels:` above, on this deployment's channel-finder slot;
  # OSPREY_CHANNEL_FINDER_PORT or the port key below override it. `host` has
  # no env override. Uncomment to move or disable it.
  # channel_finder.web.host: 127.0.0.1
  # channel_finder.web.port: <a port outside this deployment's block>
  # channel_finder.web.auto_launch: true

  # ── channel directory ───────────────────────────────────────────────────────────
  # The All PVs view and the agent's PV record tools. With no `type` they list
  # the simulator's channels and IOC health PVs; `alarm_state.replay_file`
  # plays a packaged alarm feed. Off: `osprey set config.channel_directory=null`,
  # or `channel_directory: null` in a profile that extends this one.
  channel_directory:
    alarm_state:
      replay_file: demo:example-alarms
    # server fleet: the IOCs view and the agent's `server_fleet` tool. 10 s is the
    # shortest period allowed (twice the 5 s VA read bound). Off: `fleet: null`.
    fleet:
      period_s: 10

  # ── Human-in-the-loop approval ─────────────────────────────────────────────
  # The THIRD guard: a write that passed the master switch and the limits check
  # still pauses for a yes/no prompt, unless its slider stands at `allowed`.
  # Applied by the approval hook, so it reaches only hook-wired tools; the
  # health check, channel-finder queries and most workspace tools are gated by
  # the rendered settings.json permissions.
  approval.enabled: true
  # Policy for any hook-wired tool not listed below. "always" is fail-closed:
  # reads need their own "skip" entry to run unprompted.
  approval.default_policy: always
  # Per-tool policies: always (prompt every time) or skip (no prompt). A tool
  # the write switch governs, channel writes and Python execution among them,
  # takes no entry here: the slider on the control-target chip decides for it.
  approval.tools.channel_read: skip
  approval.tools.archiver_read: skip
  # The agent's own config-editing tool: a config change needs approval.
  approval.tools.setup_patch: always
  # Creating a logbook entry always asks first.
  approval.tools.entry_create: always
  # Publishing it through to the facility's logbook does too.
  approval.tools.entry_publish: always
  # The panel rail is the operator's own view. Adding or removing a panel, and
  # registering a new one, changes what the next person sees, so each asks.
  approval.tools.add_panel_to_rail: always
  approval.tools.remove_panel_from_rail: always
  approval.tools.register_panel: always

  # ── Hook observability ─────────────────────────────────────────────────────
  # On here. Every hook call logs one line to stderr and records it
  # as a hook debug entry on the agent record, which is what the web
  # terminal's Safety panel hook feed reads. OSPREY_HOOK_DEBUG
  # in the environment forces it on regardless of this key.
  hooks.debug: true

  # ── ARIEL logbook search ───────────────────────────────────────────────────
  # No `ariel.database.uri`: the DSN is derived from `services.postgresql.*`
  # below, so moving the database stays a one-place edit. Set it only to point
  # ARIEL at a Postgres this deployment does not run; an explicit uri wins.
  # ariel.database.uri: postgresql://ariel:${ARIEL_DB_PASSWORD}@logbook-db.example.org:5432/ariel
  # With an authored uri, the agent's SQL tool is served only through this
  # SELECT-only login; without it the tool is not offered.
  # ariel.database.readonly_uri: postgresql://ariel_ro:${ARIEL_DB_READONLY_PASSWORD}@logbook-db.example.org:5432/ariel
  # No `ariel.ingestion` block: the logbook is seeded from the simulation
  # scenario bundles by `osprey sim apply NAME...`. For production, add
  # `ariel.ingestion.adapter` and `ariel.ingestion.source_url` for your
  # logbook system and use `osprey ariel ingest`. That fetch verifies the
  # logbook's certificate by default: name your site CA with
  # `ariel.ingestion.ca_bundle` when it is not in the image trust store, and
  # keep `ariel.ingestion.verify_ssl: false` for a certificate that cannot be
  # verified at all.
  # Links from the agent's answers to each entry's page in your logbook: one
  # URL with an `{entry_id}` placeholder. Unset, the agent shows plain IDs.
  # ariel.entry_url_template: "https://logbook.example.org/entry/{entry_id}"
  # osprey:panel-port ariel
  # The LOGBOOK tab's own web server. It launches when `ariel` is in
  # `web_panels:` above, on this deployment's ARIEL slot; OSPREY_ARIEL_PORT or
  # the port key below override it. `host` has no env override.
  # ariel.web.host: 127.0.0.1
  # ariel.web.port: <a port outside this deployment's block>
  # ariel.web.auto_launch: true
  # Which module answers a search that names no mode: the web interface's
  # opening tab, `osprey ariel search` without `--mode`, and the service API.
  # Naming a module that is off below is refused at startup.
  ariel.default_search_mode: hybrid
  # Largest file one entry may attach, in MB. Attachments are stored as rows in
  # the same Postgres the logbook lives in, so this number is a storage
  # decision in both directions.
  # ariel.attachments.max_file_mb: 10
  # Which attachments ingest copies into the logbook database: `images` (what
  # captions, picture search and `attachment_view` read), `all`, or `none`.
  ariel.attachments.copy_on_ingest: images
  # The agents' `attachment_view` tool and the attachment summaries in their
  # search and entry results. false hides both from agents and leaves the web
  # panel unchanged.
  ariel.attachments.view.enabled: true
  # How much of each entry's text the agent sees: search and browse results
  # carry the first `listing_chars`, `entries_by_ids` the first `read_chars`,
  # and `entry_get` the whole entry. A cut entry says so and gives its length.
  # ariel.entry_text.listing_chars: 500
  # ariel.entry_text.read_chars: 1000
  # Facility vocabulary: control-room shorthand ("t/s the bpm offset") mapped
  # to the words the logbook prose contains, so a search typed in shorthand
  # finds the entries about it. Plain dictionary matching, every rewrite
  # reported back as `expanded_terms`. The build turns it on when the facility
  # ships facility/ariel/vocabulary.yml. The file is read once at startup;
  # a broken one fails loudly there (panel in CONFIGURATION INVALID mode,
  # search 503, MCP server refuses to start). Check edits with
  # `osprey ariel vocab-check facility/ariel/vocabulary.yml`.
  # Whether a search that expresses no preference gets expansion. The
  # per-request `expand_query` argument overrides it either way.
  ariel.vocabulary.expand_by_default: true
  # Reverse expansion gates. Matching a form and adding its canonical is
  # always on (`bpm` finds "beam position monitor"); these decide whether a
  # spelled-out canonical also searches its short form. Free recall for an
  # acronym, noise for an ordinary word ("calibration" → "cal").
  ariel.vocabulary.canonical_to_acronym: true
  ariel.vocabulary.canonical_to_shorthand: false
  # `kind: synonym` concepts ignore both switches: every member reaches every
  # other member --- phrasings of one event have no noisy direction to gate.
  # Entry-side expansion: embed each entry with the vocabulary's canonical
  # phrases inserted beside the forms it wrote. Off ships entries as written;
  # turning it on needs `osprey ariel reembed --force` so existing rows match.
  ariel.vocabulary.expand_entries: false
  # No `ariel.vocabulary.expand_modes`: unset, every enabled search module
  # expands. Set `[keyword, semantic]` to drop `hybrid` alone if the reranked
  # ordering degrades under expansion.
  #
  # Search modules. Knobs MUST sit under `settings`: the loader keeps only
  # `enabled`, `provider`, `model` and `settings` and drops any other key
  # silently. Entries seeded by `osprey sim apply` carry no embeddings: run
  # `osprey ariel migrate` then `osprey ariel enhance` to recover semantic
  # search; hybrid search answers immediately from the exported mirror.
  #
  # Keyword search over Postgres.
  ariel.search_modules.keyword.enabled: true
  # Pattern tokens in a keyword query: `*` globs and explicit `/regex/`, run
  # as case-insensitive matches (a glob is also anchored to word boundaries).
  # Both need 3 consecutive literal characters to use the index. Set false to
  # make `*` and `/…/` plain words again.
  ariel.search_modules.keyword.settings.patterns_enabled: true
  # Wall-clock envelope for a pattern search, in seconds. A pattern that cannot
  # use the index scans the whole logbook; this returns a timeout diagnostic
  # instead of holding the panel open.
  ariel.search_modules.keyword.settings.pattern_timeout_seconds: 10.0
  # Lowest trigram similarity, 0 to 1, a row needs to come back from the
  # fallback a keyword search runs when nothing matches exactly. Lower accepts
  # looser spellings.
  ariel.search_modules.keyword.settings.fuzzy_threshold: 0.3
  # Semantic search over pgvector embeddings. An embedding provider that is
  # down fails semantic queries with a diagnostic; a missing embedding table is
  # refused with the fix.
  ariel.search_modules.semantic.enabled: true
  # Embedding provider (an entry in providers.yml) and model.
  ariel.search_modules.semantic.provider: ollama
  ariel.search_modules.semantic.model: nomic-embed-text
  # Hybrid keyword+semantic search answered by the qmd sidecar: the
  # best-ranked retrieval this preset ships, and the only semantic-quality
  # mode that needs nothing on the host. It needs `services.qmd.*` below and
  # the `qmd_export` enhancement; switch all three off together or not at
  # all. Unlike semantic search it does not degrade: a query against a
  # missing sidecar is reported as "search is down".
  ariel.search_modules.hybrid.enabled: true
  # qmd is the compatible default. Set `rrf` to fuse qmd BM25 with the
  # configured ARIEL semantic provider instead of qmd's baked-in vector model.
  ariel.search_modules.hybrid.settings.strategy: qmd
  # qmd's LLM reranker: an LLM reviews every candidate, so it dominates query
  # latency. One key for both surfaces, the agent's hybrid_search tool and the
  # ARIEL panel. A request may turn an enabled reranker off; false here is a
  # hard deployment disable and removes the panel toggle.
  ariel.search_modules.hybrid.settings.rerank: true
  # Candidates each RRF lane (or qmd's optional reranker) considers.
  # Lowering it trades recall for latency.
  ariel.search_modules.hybrid.settings.candidate_limit: 40
  # Enhancement modules, run during ingestion.
  #
  # Semantic processor: LLM keyword extraction and summarisation. Off because
  # it costs LLM calls; the provider and model follow `provider:` / `model:`.
  ariel.enhancement_modules.semantic_processor.enabled: false
  # Token budget for each of its LLM calls.
  ariel.enhancement_modules.semantic_processor.model.max_tokens: 256
  # How much of an entry is sent for keywords and summary. Longer entries are
  # cut here — the cut is logged, naming the entry — so this is what a facility
  # with long entries and a roomy context window raises.
  # ariel.enhancement_modules.semantic_processor.max_input_chars: 8000
  # The extraction prompt. Unset means the module's own default, whose examples
  # are categories rather than devices. Set it to put this facility's vocabulary
  # in front of the model; the replacement must keep the {text} placeholder and
  # the JSON schema the module parses.
  # ariel.enhancement_modules.semantic_processor.prompt_template: |
  # Text embedding for semantic search. Degrades gracefully when Ollama or
  # pgvector is unavailable.
  ariel.enhancement_modules.text_embedding.enabled: true
  ariel.enhancement_modules.text_embedding.provider: ollama
  # Embedding models, their vector dimension, and the input window the server
  # applies to each, in tokens. Ollama serves nomic-embed-text with a 2048-token
  # window; a longer entry is cut so its start is embedded.
  ariel.enhancement_modules.text_embedding.models:
    - name: nomic-embed-text
      dimension: 768
      max_input_tokens: 2048
  # Picture captions: a vision model describes each copied picture and lists
  # its visible text, so search finds an entry by what its plots show. Runs
  # when the Ollama server and the model are available; otherwise it is
  # skipped, `osprey ariel status` says why, and everything else keeps
  # working. `enabled: false` turns it off. Provider and model are this
  # module's own, never the deployment's main model.
  ariel.enhancement_modules.image_caption.enabled: true
  ariel.enhancement_modules.image_caption.provider: ollama
  ariel.enhancement_modules.image_caption.model.model_id: qwen3-vl:4b
  # Pictures captioned per entry, in attachment order; the rest are recorded
  # as over the cap and never sent to the model.
  # ariel.enhancement_modules.image_caption.max_images_per_entry: 8
  # Replaces the caption prompt; `{text}` is replaced by the entry text. A
  # replacement must keep asking for the `Visible text:` list the reply is
  # split at.
  # ariel.enhancement_modules.image_caption.prompt_template: |
  # Seconds one vision call may take; a local vision model on CPU can spend
  # minutes on one picture. A timeout is retried on the next pass.
  # ariel.enhancement_modules.image_caption.timeout_seconds: 1320
  # Picture embedding for picture search: hybrid search also ranks pictures
  # against the query. Needs a site-run llama-server serving the model (see
  # the ARIEL guide). Runs when that server and the model are available;
  # otherwise it is skipped, `osprey ariel status` says why, `hybrid_search`
  # answers text-only with a diagnostic, and everything else keeps working.
  # `enabled: false` turns it off.
  ariel.enhancement_modules.image_embedding.enabled: true
  ariel.enhancement_modules.image_embedding.provider: llama-cpp
  # The model id the server advertises and the vector width it is cut to;
  # changing either makes every picture owed again.
  ariel.enhancement_modules.image_embedding.model: qwen3-vl-embedding-2b
  ariel.enhancement_modules.image_embedding.dimensions: 1024
  # Seconds one picture embedding call may take, many times what one picture
  # takes on a CPU-only server; a timeout is retried on the next pass.
  # ariel.enhancement_modules.image_embedding.timeout_seconds: 120
  # qmd export: one markdown file per entry into the mirror tree the sidecar
  # indexes. On for the same reason `hybrid` above is; an enabled export with
  # no mirror_path is refused at startup.
  ariel.enhancement_modules.qmd_export.enabled: true
  # The mirror tree, relative to the project root. Under var/ (the durable
  # STATE zone, kept out of git): it is machine-written and as large as the
  # logbook. The compose generator binds this same path into the sidecar.
  ariel.enhancement_modules.qmd_export.settings.mirror_path: var/ariel_mirror
  # Default provider for EMBEDDING modules that name none of their own. Not a
  # general fallback: the semantic processor's provider is derived separately.
  ariel.embedding.provider: ollama

  # ── Logbook composition ────────────────────────────────────────────────────
  # The compose panel in the artifact gallery. Its provider follows
  # `provider:` above; this is the model the compose panel uses when the
  # operator picks none; omitted, the deployment's main model.
  # logbook.composition.model: claude-haiku-4-5

  # ── Facility knowledge ─────────────────────────────────────────────────────
  # OKF bundle (subsystems, devices, procedures, physics notes) behind the
  # facility_knowledge server, `osprey knowledge` and the KNOWLEDGE tab.
  # Relative to the project root. Replace with your own bundle once you have
  # customised the example content.
  facility_knowledge.bundle_path: facility/knowledge
  # osprey:panel-port okf
  # The KNOWLEDGE tab's own web server. It launches when `okf` is in
  # `web_panels:` above, on this deployment's knowledge slot. Uncomment to
  # move or disable it.
  # facility_knowledge.host: 127.0.0.1
  # facility_knowledge.port: <a port outside this deployment's block>
  # facility_knowledge.auto_launch: true

  # ── Tier floor ─────────────────────────────────────────────────────────────
  # The privileges every tier built from this preset starts WITHOUT. Each key
  # here is off at the bottom and lifted back on by exactly the tier that is
  # meant to have it, so a new tier inherits the restricted posture by
  # default and a privilege is something a profile has to ask for by name.
  #
  # The agent's own deployment-editing tool. It patches the render's config.yml
  # and .mcp.json (the next `osprey build` replaces them), which is
  # administration, not control-room work — so the base
  # takes it away and the admin tier lifts it back with
  # `claude_code.permissions.remove_deny`.
  #
  # Deliberately a `deny` and NOT a base-level `remove_ask`. String lists UNION
  # across `extends`: a child can add to an inherited list but never subtract
  # from it, so a `remove_ask` written here would leak into EVERY tier —
  # including admin — and strip the approval prompt the admin tier relies on to
  # keep the tool supervised. `deny` inverts that: it is subtractable per tier
  # via `remove_deny`, which is the direction a floor has to work in.
  claude_code.permissions.deny:
    - mcp__osprey_workspace__setup_patch
  # The web Config panel edits the running deployment's configuration from the
  # browser. Same reasoning as the tool above: administration, so it is off
  # here and turned back on by the admin tier alone.
  web.config_panel.enabled: false
  # The scaffold gallery stays READABLE at every tier — browsing the prompt and
  # skill library is ordinary work. What this turns off is writing to it: the
  # gallery's edit, create and delete surfaces are shared deployment state.
  web.scaffold_gallery.write_enabled: false
  # The raw terminal beside the chat is a shell next to the agent, so it is a
  # privilege too: off here, on in the admin tier.
  web.terminal: false
  # Every agent runs the main model unless it is pinned here. Pin one of
  # Claude Code's alias names, or the model one agent runs, to a model id the
  # provider serves.
  # claude_code.aliases.haiku: claude-haiku-4-5
  # claude_code.agent_models.logbook-search: claude-sonnet-5
  # Switch a framework server or subagent off, or add an MCP server of your
  # own (a top-level `mcp_servers:` field is the usual home for one; the
  # hello-world preset shows its shape).
  # claude_code.servers.python.enabled: false
  # claude_code.agents.logbook-search.enabled: false

  # ── Services ───────────────────────────────────────────────────────────────
  # Containerized companion services. Declare one as `services.<name>.*` and
  # add its name to `deployed_services` below to launch it with `osprey up`.
  # The `bluesky:`, `virtual_accelerator:` and `va_archiver:` sections above
  # and the `dispatch:` section below add their own services at build time. No
  # host ports are written here: each service publishes on its fixed slot above
  # `deployment.port_base` (set that key to move the whole block). Add
  # `services.<name>.port` (`port_host` for the stores) only to pin one
  # outside it.
  #
  # PostgreSQL backs ARIEL logbook search. Compose directory, under build/.
  services.postgresql.path: ./services/postgresql
  # Database and role ARIEL connects as. No password key: it lives in this
  # repo's .env as ARIEL_DB_PASSWORD (minted by `osprey up`), read by both the
  # container and the agent's ARIEL DSN, which is derived from this block.
  services.postgresql.database_name: ariel
  services.postgresql.username: ariel
  # qmd, the semantic-search sidecar. It indexes the facility-knowledge bundle
  # and the ARIEL markdown mirror that `ariel.enhancement_modules.qmd_export`
  # writes, and answers ranked KNOWLEDGE search and the `hybrid` logbook mode
  # over HTTP, with its language models baked into the image (no Ollama
  # needed). The image is built locally on the first `osprey up`; the ~2.1 GB
  # of models make that first build long. It publishes on
  # `deployment.bind_address` with no token and no TLS, so leave that on
  # loopback. To run without it, remove this key, `services.qmd.interval`, the
  # `qmd` entry below and the two ARIEL consumers (`qmd_export`, `hybrid`).
  services.qmd.path: ./services/qmd
  # Fallback corpus-sweep period in seconds. The bundle's `.qmd-touch` marker
  # is the primary re-index trigger, so this is the ceiling on staleness.
  # Raise it on a large corpus, where a no-op sweep is not free.
  services.qmd.interval: 30
  # How long the container's healthcheck holds off, in seconds, while the first
  # full index is built — the sidecar does not open its port until the index
  # exists and is non-empty, so until then it is legitimately unhealthy. Scale
  # it with the corpus: too short reports a working container as failed.
  # services.qmd.first_index_grace: 3600
  # Neo4j graph store holding a DISPOSABLE mirror of the build's graph view.
  # The facility file stays the source of truth and `osprey build && osprey up`
  # rebuilds the graph from it. It answers the multi-hop questions keyword and
  # semantic search cannot, and it is what the channel finder reads when
  # `channel_finder_mode:` selects the graph paradigm.
  # No password key: the container reads GRAPHDB_PASSWORD from this repo's
  # .env, minted by `osprey up`.
  services.graphdb.path: ./services/graphdb
  # Pinned to the 5.26 LTS line: neosemantics (n10s), the plugin that imports
  # the RDF, has no manifest entry for anything newer. Repoint it at a mirror
  # or a pre-baked image on an air-gapped host.
  services.graphdb.image: neo4j:5.26-community
  # JVM memory. Neo4j sizes nothing automatically inside a container, so all
  # three are spelled out. Budget roughly heap_max_size + pagecache_size +
  # ~0.5G overhead; a substantially larger graph wants more.
  services.graphdb.heap_initial_size: 512m
  services.graphdb.heap_max_size: 1G
  # Off-heap cache for graph data and indexes, separate from the heap.
  services.graphdb.pagecache_size: 512m
  # Bounds on ONE agent query through the `read_cypher` tool: the server-side
  # transaction timeout in seconds, and the rows returned before truncation
  # (the tool says when it cut). Raising them spends the agent's context.
  services.graphdb.query_timeout_s: 15
  services.graphdb.query_max_rows: 200
  # To use a graph store this deployment does not run, name it here and take
  # `graphdb` out of `deployed_services`. Nothing is minted on that path: set
  # GRAPHDB_PASSWORD in this repo's .env yourself.
  # services.graphdb.uri: bolt://graph.example.org:7687
  # services.graphdb.username: neo4j
  # Which database on that store holds the corpus. The store this deployment
  # runs serves exactly one, called `neo4j`; a cluster of your own may not.
  # services.graphdb.database: neo4j
  # Which declared services `osprey up` launches. qmd and graphdb each go
  # together with their `services.<name>.*` keys above: remove both or neither.
  deployed_services:
    - postgresql
    - qmd
    - graphdb
  # Host interface the services publish on. 127.0.0.1 keeps every port
  # loopback-only, the safe state; 0.0.0.0 exposes them to the network.
  # deployment.bind_address: 127.0.0.1

  # ── Web terminal ───────────────────────────────────────────────────────────
  # Every panel tab is served by its own small web server, configured under its
  # own section: WORKSPACE `artifact_server`, LOGBOOK `ariel.web`, CHANNELS
  # `channel_finder.web`, KNOWLEDGE `facility_knowledge`, Health `health.web`. Each defaults to its slot above
  # `deployment.port_base`; the panel's env var wins, then its `port` key.
  # Multi-user deployments export the env var per user. The reference guide's
  # ports page prints the table.
  #
  # osprey:panel-port artifact
  # The WORKSPACE tab's artifact server. Under `osprey web` it launches at
  # startup whatever the panel list says; `auto_launch: false` is the only
  # thing that stops it. `host` has no env override.
  artifact_server.host: 127.0.0.1
  artifact_server.auto_launch: true
  # Largest timeseries data file the gallery will chart or tabulate, in MB.
  # The handler loads the whole file to build the view, so raising this spends
  # memory on the machine serving the gallery. Over the cap the browser views
  # refuse with a 413; the file itself stays downloadable either way.
  # artifact_server.max_timeseries_file_mb: 200
  # How many artifacts the gallery loads at a time.
  # It fetches more as the list is scrolled.
  # Lowering it suits a slow link; raising it suits a small store.
  # artifact_server.page_size: 20
  # Facility artifact kinds on top of the gallery's base forms, so a listing
  # reads in this facility's own vocabulary. One dotted line per type, each
  # value a `label` and the `base_form` it is listed under (plots, trends,
  # tables, documents, dashboards, images, data).
  # artifact_server.extension_types.beam_diagnostics: {label: Beam Diagnostics, base_form: plots}
  # osprey:panel-port system_health
  # The Health tab needs no section: with `system-health` in `web_panels:` it
  # binds its slot. Uncomment only to move it or switch it off.
  # health.web.host: 127.0.0.1
  # health.web.port: <a port outside this deployment's block>
  # health.web.auto_launch: true
  # The terminal process itself (`osprey web`), every key at its default. The
  # multi-user compose sets OSPREY_TERMINAL_BIND_HOST on every container, which
  # outranks `host`; `shell` REPLACES the launcher and defeats the CLI pin.
  # `shell` is argv, written either way — a string (quoting honoured) or a
  # list; only the first word is resolved to an absolute path and the rest are
  # passed through:
  #   web_terminal.shell: /opt/harness/run --profile ops
  #   web_terminal.shell: ["/opt/harness/run", "--profile", "ops"]
  # The PTY spawn still appends `--session-id`/`--resume` and `--effort` to
  # whatever is set here, so a harness that does not take those flags needs a
  # wrapper that drops them.
  # web_terminal.host: 127.0.0.1
  # web_terminal.port: <a port outside this deployment's block>
  # web_terminal.max_background_sessions: 5
  # web_terminal.watch_dir: var/agent_data
  # Starting theme for every web terminal. A family ("main", "desy",
  # "high-contrast", "retro") leaves light/dark to the viewer's OS; a concrete
  # id ("desy-light") pins it. Each browser can override it from the display
  # menu, and a roster entry's `theme:` overrides it per user.
  web.theme: light
  # Who gets offered the onboarding tour, and how often. `once` (the default)
  # invites until a browser dismisses it or finishes the tour; `always` invites
  # on every load and offers no permanent dismissal, which is what a shared
  # read-only screen wants; `never` offers nothing and leaves the tour on the
  # rail's More menu and the command palette. A roster entry's `tour:` field
  # overrides it per user.
  # web.tour: once
  # Whether the title bar offers the control-target picker. `false` only for
  # an app that reaches no machine.
  # web.control_target_picker: true
  # Target of the Documentation button. Point it at a locally hosted copy of
  # the docs when the control room has no route to the public site. Commented
  # rather than shipped live: a rendered value would put the OSPREY project's
  # own documentation site into this deployment's profile.yml as though the
  # facility had chosen it. Unset, the button points at the published site.
  # web.docs_url: https://docs.example.org/osprey
  # The Feedback dialog's outbound channels. Nothing is posted for the user:
  # the browser opens a prefilled issue form or mail draft. Every submission
  # is also recorded here (`osprey feedback list` / `export`).
  #
  # Reports go to ONE destination: whoever owns this deployment. A user is
  # not asked whether a bug is OSPREY's or this facility's configuration.
  # Left unconfigured, the owner is the OSPREY project itself. A facility
  # that names an owner becomes the destination, and the reports it
  # receives carry a one-click link for forwarding a framework bug
  # upstream. One block, because the address and the tracker have to move
  # together: redirecting the mail but leaving the tracker upstream sends
  # half the reports to strangers.
  # web.feedback.owner:
  #   name: Example Controls
  #   email: controls@example.org
  #   tracker:
  #     kind: gitlab            # gitlab | github
  #     target: https://git.example.org/controls/osprey
  #                             # gitlab: the project URL; github: owner/name
  #     label: Controls GitLab  # optional caption for the radio
  # owner/repo whose new-issue form the GitHub channel prefills. Predates
  # `owner` above and still wins over it wherever it is spelled, so an
  # existing deployment keeps meaning what it meant; "" offers no GitHub
  # channel. Commented rather than shipped live: a rendered value would put
  # the OSPREY project's own tracker into this deployment's profile.yml as
  # though the facility had chosen it.
  # web.feedback.github_repo: my-org/controls
  # Further trackers, one channel each: a `gitlab` entry takes the project's
  # base URL, a `github` entry owner/repo; `label` captions it.
  # web.feedback.trackers:
  #   - kind: gitlab
  #     url: https://git.example.org/controls/osprey
  #     label: Facility GitLab
  # Recipient of the prefilled mailto: draft the Email channel opens. Wins
  # over `owner.email` above, on the same grounds as `github_repo`, and
  # commented for the same reason.
  # web.feedback.email: controls@example.org
  # Channel-name typeahead in the web panels: the build snapshots the names in
  # this deployment's channel-finder database next to the generated config, so
  # a form field can complete what an operator types. No control-system
  # traffic and nothing to sync at run time.
  web.channel_suggestions.enabled: true
  # Guards the browser, not the build: every panel load fetches the whole
  # snapshot, so a database with more channels than this is skipped (the build
  # says so) and the fields simply offer no suggestions.
  web.channel_suggestions.max_channels: 50000
  # The SCREENS tab is built in: each web terminal starts its own CANOPY for the
  # user it serves, so the tab has no url, label or health endpoint to set.
  # Trace, the correlation page and the waveform page open empty: the default
  # collection's Orbit, RF thermal and Septum pulse carry their own views.
  # A `*_default_query` here would give the bare tools a view as well.
  # web.panels.canopy.trace_default_query: pv=SR:DIAG:BPM:03:POSITION:X&range=-1h
  # The screen CANOPY opens on, by its id in web/canopy/library/screens.
  web.panels.canopy.home_screen: facility/overview
  # Ceiling in bytes on the live-value buffers one user's CANOPY keeps in
  # memory (256 MB).
  web.panels.canopy.vole_bytes_max: 268435456
  # A colour theme for CANOPY, as a path relative to the project root
  # (absolute accepted). Unset keeps CANOPY's own theme. This one gives the
  # screens OSPREY's light and dark colours.
  web.panels.canopy.theme_file: web/canopy/theme/osprey.json
  # Custom panels are `web.panels.<id>.*` keys here; the built-in tabs are
  # switched by `web_panels:` above. `rewrite_json_paths` opts a backend's
  # JSON bootstrap endpoints into the reverse proxy's path rewrite. The proxy
  # also rewrites the panel's own `path` in what the backend serves, and
  # `rewrite_prefixes` names any further root-absolute prefix it serves, for
  # that panel alone.
  # web.panels.my-grafana.label: GRAFANA
  # web.panels.my-grafana.url: http://grafana.local:3000
  # web.panels.my-grafana.health_endpoint: /api/health
  # web.panels.my-grafana.path: /
  # web.panels.my-grafana.hidden: true
  # web.panels.my-grafana.rewrite_json_paths: ["/config.json"]
  # web.panels.my-grafana.rewrite_prefixes: ["/grafana"]
  # Runtime panel control by the agent, off by default. Named layouts a human
  # applies from the "+" popover are the `panel_presets:` field, not a key.
  # web.allow_runtime_panels: true
  # web.runtime_panel_allowlist: ["grafana.local:3000"]
  # How long the terminal waits, at startup, for a panel that runs its own
  # server (the JUPYTER tab) to answer before it greys that tab. The terminal
  # starts serving once the panel answers or the wait passes. Raise it on a
  # host where the first start is slow.
  # web.sidecar_ready_timeout_s: 60

  # ── Multi-user web terminals ───────────────────────────────────────────────
  # `osprey up` runs a landing page and one terminal per user listed below.
  # `osprey web` honours only `auth.session_lifetime` from this block, so a
  # single terminal on your own machine works at any time. Set
  # `modules.web_terminals.enabled: false` to have `osprey up` deploy backend
  # services only.
  #
  # The hostname people open in a browser. 127.0.0.1 is your own machine; set
  # your real hostname to reach it from anywhere else.
  deploy.fqdn: 127.0.0.1
  # Keep this as ONE dotted key. A nested `modules:` block here would replace
  # the whole modules subtree and silently drop the others.
  modules.web_terminals:
    enabled: true
@WEB_TERMINALS_IMAGE_SOURCE@
    # No port keys here on purpose. Every host port this deployment publishes
    # is `deployment.port_base` (set that key to move them all) plus a fixed offset:
    # the landing page at the base itself, the shared services just above it,
    # one hundred ports per per-user family from base + 100 up, and the stores
    # at base + 800. User number i gets its family's first port + i, so
    # removing a user never shifts anyone else's ports. Give a second
    # deployment its own `port_base` and its whole block moves with it; the
    # virtual accelerator's Channel Access port (5064) and pvAccess port
    # (5075) are the exceptions.
    # The reference guide's ports page prints the table.
    # Browsers reach the landing page's nginx directly here, so the address
    # they open is deploy.fqdn plus that port — and that is the address every
    # terminal checks an action against. Put something in front of this nginx
    # (a load balancer terminating TLS, a reverse proxy) and add
    # `external_origin: https://<what browsers open>` here, or every action
    # inside a terminal is refused while every page still loads.
    # To override one port rather than move the block, name it here:
    #   nginx_port: 18000         # the landing page everyone opens first
    #   web_base_port: 18100      # first per-user web-terminal port
    default_tier: readonly   # used for any user below with no tier
    # Every terminal below asks for a login. Each person's starting password
    # is the `password:` on their entry under `users:`.
    auth:
      method: password
      # How long a browser stays signed in, in whole seconds. Applies to every
      # terminal here and to `osprey web`; 43200 is twelve hours.
      session_lifetime: 43200
      # Failed password logins are slowed per user, never locked out (defaults):
      # throttle:
      #   initial_delay_s: 1.0     # first wait after a wrong password
      #   multiplier: 2.0          # each further failure multiplies it
      #   max_delay_s: 30.0        # the wait never exceeds this
      #   forget_after_s: 300.0    # quiet this long and it starts over
      # Accepts login over plain HTTP, which fits 127.0.0.1 and nothing else.
      # For any reachable host, delete this line and configure tls instead.
      allow_insecure_http: true
      # Single sign-on instead of passwords: set `method: oidc` above and give
      # your provider's details here. `scopes` is what is asked for at the
      # authorization endpoint — the default below suits a provider that
      # publishes the identity claim under `profile` or `email`; add whatever
      # scope yours publishes it under. `openid` cannot be dropped: without it
      # the provider issues no ID token and the sidecar refuses every login.
      # If every login fails with "no usable claim" although the scope was
      # requested, the provider serves scope claims from UserInfo rather than
      # in the ID token (OIDC Core §5.4); `claims_in_id_token: true` asks for
      # them in the token instead.
      #   oidc:
      #     issuer: https://idp.example.org
      #     claim: preferred_username
      #     scopes: [openid, profile, email]
      #     claims_in_id_token: false
    # Which tier a user lands on is pinned per entry below. Single sign-on can
    # pick it instead by mapping provider groups onto declared roles — see
    # "Let single sign-on pick the tier" in the multi-user login guide.
    #   authorization:
    #     roles: {operator: {tier: readwrite}, viewer: {tier: readonly}}
    #     claims: {claim: groups, map: {ca-operators: operator, ca-viewers: viewer}}
    # How the landing page is laid out. Omit this whole block and you get the
    # people below first and the shared logins after them, headed "Shared logins".
    landing:
      # Each file below becomes one collapsible section at the bottom of the
      # landing page, in this order. The file's `# H1` is the section label, so
      # adding a section means adding a markdown file and listing it here.
      # `web/landing/working-safely.md` ships with this preset and is yours to
      # rewrite; add your own for local procedures, contacts or shift handover.
      # Drop this key entirely and you get OSPREY's built-in safety notice
      # instead; set it to [] for no notices at all.
      notices:
        - web/landing/working-safely.md
      # The line under everything. Set to "" for no footer.
      footer: OSPREY multi-user web terminal stack. Experimental system. Proceed with caution.
      groups:
        # `users` renders the people on the roster below, one card each.
        - type: users
          label: Users
          # `names: hidden` swaps the name cards in this section for one "Log in
          # to your terminal" button, so the page lists nobody. It needs the
          # login wall above (auth.method password or oidc).
          # names: shown
        # `shared` renders one card per entry in `shared:` below, titled by the
        # login's own `name:` in tiers/. Everyone on the roster opens them.
        - type: shared
          label: Shared logins
    users:
      # One web terminal per person. `index` pins that user's ports, `tier`
      # names their access level in tiers/, and `display_name` becomes the
      # browser tab title, which is how you tell the terminals apart.
      # `password` is the login's starting password, and it is published:
      # everyone who can read this file knows it. That suits a demo on this
      # machine and nothing else, and `osprey up` refuses to start a deployment
      # browsers reach from elsewhere while a login still accepts one. For a
      # real person, delete the key: set OSPREY_AUTH_PW_<USER> in this repo's
      # .env before the first start, or let `osprey up` print a random
      # password once. Later edits here change nothing for a login that already
      # exists; `osprey users passwd <user>` does.
      - name: alice
        index: 0
        tier: readwrite
        display_name: "Control Room (Alice)"
        password: alice
      - name: bob
        index: 1
        tier: readonly
        display_name: "Read-Only View (Bob)"
        password: bob
      # The one login that can change this deployment's configuration — the web
      # Config panel, the scaffold gallery's editors, and the agent's own setup
      # tool. Behind the login wall like every other person on this page: an
      # admin card without one would hand deployment edits to anyone who opens
      # it.
      - name: carol
        index: 2
        tier: admin
        display_name: "Deployment Admin (Carol)"
        password: carol
    # Logins everyone above may open, each defined in tiers/<name>.yml: a
    # second agent beside this deployment's own, on this deployment's services,
    # sealed read-only for everyone. Each gets its own container and a port slot
    # counted down from the top of the user block, in this order; no password of
    # its own, since each is opened with the opener's own login.
    shared:
      - logbook          # Logbook Research: search and synthesise the logbook
      - knowledge        # Facility Knowledge: how the machine is built
      - channel-finder   # Channel Finder: channel addresses from the hierarchy

  # ── Health checks ──────────────────────────────────────────────────────────
  # `osprey health` warns when the disk holding this deployment has less than
  # min_free_gb free or is at least max_used_percent full. Raise both on a
  # large shared volume that runs full by design.
  # health.disk.min_free_gb: 1.0
  # health.disk.max_used_percent: 90

  # ── Runtime ────────────────────────────────────────────────────────────────
  # Agent Python runs as a host subprocess.
  execution.execution_method: subprocess
  # Wall-clock ceiling on one agent Python run, in seconds. A run that reaches
  # it is killed and reported as a timeout, so raise it for a facility whose
  # analyses legitimately run long and lower it to keep a runaway script from
  # holding the sandbox.
  # python_executor.execution_timeout_seconds: 600
  # Agent Python gets a fixed set of environment variables (paths, locale,
  # proxies, control-system client settings) and nothing else from the host.
  # List a name here when an analysis library needs it.
  # python_executor.child_env_passthrough: []
  # Console colour theme for the CLI: default | custom. With custom, set the
  # colours (`cli.custom_theme.primary` and friends) and optionally a banner.
  cli.theme: default
  # cli.custom_theme.primary: "#C75F71"
  # cli.banner: |
  #   Your custom ASCII art here
  # Facility timezone: how operator times are read and every timestamp is
  # rendered. Pinned to UTC for reproducibility; set your real zone in
  # production (e.g. America/Los_Angeles). Avoid ${TZ:-...}: inheriting the
  # host $TZ makes archiver queries and simulated events non-deterministic.
  system.timezone: UTC
  # Container runtime `osprey up` uses: auto (Docker first, then Podman),
  # docker, or podman. CONTAINER_RUNTIME in the environment overrides it.
  container_runtime: auto
  # Models the simulator serves, named from facility/simulation/models.yaml. null
  # serves every model; [texture] serves no physics.
  simulation.models:
  # Seconds between the simulator's ticks; must be greater than 0.
  simulation.tick_s: 1.0
  # Scenarios a deployment that never chose a set starts in, by name from
  # the facility's scenarios; `osprey sim apply` replaces the set.
  # demo-history also seeds the sidebar's example sessions on first deploy.
  # Absent or [] starts in nominal alone; a stated set is checked at build.
  # A list starts every simulator instance in the set; {va: [...],
  # standin: [...]} gives the simulator and the stand-in each its own.
  simulation.default_scenarios: [rf-thermal, demo-history]

# ── Record archive ─────────────────────────────────────────────────────────
# Copies artifacts and plan-queue history into var/archive/ once a day, beside
# the record's own export of each closed day. Delete this block to turn it off.
services:
  archive:
    template: osprey.archive

# ── Applications ─────────────────────────────────────────────────────────────
# Each entry runs the application in apps/<name>/. `osprey app new <name>`
# copies the scaffold into apps/<name>/ and lists it here as <name>: {}.
#
# `panel-builder` ships with OSPREY: ask the agent for a CANOPY screen, then
# ask it to share the draft for the screen library as a merge request or a
# pull request. The readonly, readwrite and admin tiers show it, as they show
# the Screens tab; the shared logins in tiers/, which state their own lists,
# do not. Building a screen needs nothing more. Sharing needs a forge: until
# one is named, `propose_panel` answers which PANEL_BUILDER_* variables to
# set. Set them in .env and name them in the entry, in place of its {}:
#   panel-builder:
#     services:
#       panel-builder:
#         env: [PANEL_BUILDER_FORGE, PANEL_BUILDER_FORGE_URL,
#               PANEL_BUILDER_PROJECT, PANEL_BUILDER_TOKEN]
# Delete the entry to turn the application off.
apps:
  panel-builder: {}

# ── Build checks ─────────────────────────────────────────────────────────────
# `canopy-payload` copies the prebuilt CANOPY payload (the wheels, the viewer,
# Trace and the staged spec, made by the canopy repo's scripts/build-payload.sh)
# into this deployment's build/ (build/canopy_payload/ and the wheels beside
# it), where the image build picks it up. The directory is
# OSPREY_CANOPY_PAYLOAD (shell, then .env.shared/.env in this repo). With none
# named, the build leaves the CANOPY panel out and says so; a named payload that
# is missing or half-built stops the build. Set OSPREY_CANOPY_PAYLOAD_CHECK=0 to
# skip the step.
lifecycle:
  pre_build:
    - name: canopy-payload
      timeout: 30
      run: '"{python}" -m osprey.integrations.canopy.stage'

# ── Answering webhooks (optional) ────────────────────────────────────────────
# Lets an outside system ask the agent a question over HTTP. The triggers that
# ship need no control system, so a single `curl` after `osprey up` exercises
# it. Delete this block to turn it off.
dispatch:
  # The host's network namespace, which the web tier above already runs in. A
  # dispatched job runs the same agent a terminal does, so it reaches the
  # control system and the plan queue at the same addresses — and those are
  # this machine's own loopback, which inside a container on the compose
  # network names the container instead. One knob moves the dispatcher and its
  # workers together; see the networking how-to.
  network: host
  triggers: triggers.yml            # a path in this repo, or a bundled name
  worker_count: 1
  workspace_mode: isolated
  max_concurrent_runs: 2
  max_queue_depth: 50
  # The tier a dispatched job runs at. A job has nobody to approve a write, so
  # the workers run read-only; remove the line to run the deployment's own posture.
  tier: readonly
  worker_port_stride: 1  # port gap between workers, host network only
  transport: http        # http | bus
  timeout_sec: 300       # wall-clock ceiling on one run
  inactivity_sec: 120    # seconds a run may produce nothing before it is cut off
  max_turns: 25          # agent turns one run may take

# ── Environment variables ────────────────────────────────────────────────────
# Passwords for the webhook service above. They have no defaults on purpose:
# the service refuses to start without them. `osprey up` generates a strong
# random value for each one into this repo's .env, so a new deployment is
# secure with no editing. Put your own values in .env to override.
# Environment variables the deployment needs. Replace `env: {}` with any
# of `required` (the variable must be set somewhere), `pinned` (this
# repo's own env chain owns it outright, and nowhere else) and `defaults`
# (name to value):
#
#   env:
#     required: [DISPATCH_WORKER_TOKEN]
#     pinned: [ARIEL_DB_PASSWORD]
#     defaults:
#       OSPREY_FACILITY_NAME: "Example Facility"
#
# If `env:` already has children, add yours under it.
env:
  required:
    - EVENT_DISPATCHER_TOKEN
    - DISPATCH_WORKER_TOKEN
# Minimum OSPREY release that understands this profile's keys. Builds below it abort.
requires_osprey_version: '>=2026.10.0'
# What this profile was materialized from. Emitted, not hand-written: a
# build mentions it when the preset has changed since the repo last took
# it. This profile is the source of truth: edit it freely.
# `providers_hash` is the same record for providers.yml beside this file;
# `osprey init --revalidate` applies what the presets changed since.
provenance:
  preset: demo
  preset_hash: @PRESET_HASH:demo@
  providers_hash: @PROVIDERS_HASH@
# true builds its own services stack; false attaches to another project's.
deploy_services: true
# Named web-terminal layouts, as label -> tiles of panel-id tabs.
panel_presets: {}
# Bundled template rendered as CLAUDE.md, the agent's instructions.
claude_md_template: CLAUDE.md.j2
@DEPLOY_BLOCK@
# --- Facility MCP servers ----------------------------------------------------
# Your own MCP servers, injected into the build's .mcp.json next to the
# framework ones. An entry is either stdio (command/args/env) or remote (url,
# or just port to derive http://localhost:<port>/mcp). transport defaults to
# "http"; "sse" is the legacy event-stream wire and needs an explicit url.
# Tool names under permissions are bare — `allow` runs them unprompted, `ask`
# prompts the operator on every call.
# A Python server's package lives at agent/mcp_servers/<package>/ beside this file;
# the build copies it to build/_mcp_servers/<package>/ for `-m <package>`.
#
# mcp_servers:
#   my_server:
#     command: "{current_python_env}"
#     args: [-m, my_server]
#     env:
#       OSPREY_CONFIG: "{project_root}/build/config.yml"
#       PYTHONPATH: "{project_root}/build/_mcp_servers"
#     permissions:
#       allow: [my_tool]
#   matlab:
#     command: /opt/matlab/bin/mcp-matlab
#     args: [--workspace, /opt/matlab/scripts]
#     env:
#       MATLAB_LICENSE: "${MATLAB_LICENSE}"
#     permissions:
#       allow: [run_script]
#   lattice:
#     url: http://lattice.example.org:8400/mcp
#     port: 8400
#     transport: http
#     permissions:
#       allow: [get_twiss]

# --- Artifacts gallery: extension types -------------------------------------
# Facility artifact kinds, each conforming to one gallery base form (plots,
# trends, tables, documents, dashboards, images, data) and listed under it.
# A label may not repeat a base form's or another type's. The optional viewer
# is a .js/.mjs ES module under this profile's project/ directory, given
# relative to it. The block also accepts host/port/auto_launch overrides for
# the gallery server.
#
# artifact_server:
#   extension_types:
#     beam_scan:
#       label: Beam scan
#       base_form: plots
#       viewer: viewers/beam_scan.js

# --- Optimizer ---------------------------------------------------------------
# Tunes machine variables against an objective with Bayesian optimization. The
# service takes the optimizer slot of this deployment's port block and keeps
# its jobs in a Redis sidecar. `targets` lists the control targets it may
# drive (va, standin); the live machine is not allowed yet. Environment files
# (YAML) in `environments_dir` are mounted read-only into the service.
#
# optimizer:
#   targets: [va]
#   environments_dir: optimizer/environments

# --- Optimizer web panel -----------------------------------------------------
# The OPTIMIZER tab for the web terminal (requires the optimizer block): where
# a person reviews and starts the run an agent drafted. The sidecar takes the
# optimizer_web slot of this deployment's port block; a `port` key in this
# block pins it outside that block.
#
# optimizer_web:
#   port: <host port>

# --- Nextcloud bridge --------------------------------------------------------
# Answers questions asked from a Nextcloud Talk room. The trigger name must
# match one declared in the dispatch triggers file.
#
# nextcloud_bridge:
#   trigger: nextcloud-question
#   mentions: true               # false posts the agent's @mentions as plain text

# --- Google Chat bridge ------------------------------------------------------
# Answers questions asked from a Google Chat space or direct message. The
# trigger name must match one declared in the dispatch triggers file.
#
# The Google credentials and destinations are runtime env, not profile keys:
# declare GCHAT_SA_KEY, GCHAT_SUBSCRIPTION and GCHAT_APP_ID under `env.required`
# (plus GCS_BUCKET / GCS_PROJECT to deliver plots and files as links).
#
# gchat_bridge:
#   trigger: gchat-question
#   mentions: true               # false posts the agent's @mentions as plain text
#   progress_card: true          # false leaves the "on it" reply a single line

# --- Microsoft Teams bridge --------------------------------------------------
# Answers questions asked from a Microsoft Teams channel or chat. The trigger
# name must match one declared in the dispatch triggers file.
#
# The Azure credentials and destinations are runtime env, not profile keys:
# declare TEAMS_APP_ID, TEAMS_APP_SECRET, TEAMS_TENANT_ID,
# TEAMS_SERVICEBUS_CONNECTION_STRING and TEAMS_SERVICEBUS_QUEUE under
# `env.required` (plus TEAMS_CLOUD for a non-public Azure cloud, and
# TEAMS_FILES_DRIVE_ID / TEAMS_FILES_FOLDER to share files).
#
# teams_bridge:
#   trigger: teams-question
#   mentions: true               # false posts the agent's @mentions as plain text

# --- Slack bridge ------------------------------------------------------------
# Answers questions asked from a Slack channel, thread or direct message. The
# trigger name must match one declared in the dispatch triggers file.
#
# The Slack credentials are runtime env, not profile keys: declare
# SLACK_BOT_TOKEN (the xoxb- bot token) and SLACK_APP_TOKEN (the xapp- Socket
# Mode app token) under `env.required`.
#
# slack_bridge:
#   trigger: slack-question
#   mentions: true               # false posts the agent's @mentions as plain text
"""

#: Deployment coordinates, filled in. Where this repo runs once it leaves the
#: laptop; the CI pipeline is rendered from it.
#:
#: ``image_source`` lives here and nowhere else. The build propagates it into
#: ``modules.web_terminals.image_source``, so a second copy under ``config:``
#: would be one fact with two homes, free to disagree about whether the deploy
#: host builds its images or pulls them — and the profile is rejected for it.
DEPLOY_BLOCK_ACTIVE = """
# --- Deployment coordinates --------------------------------------------------
# Where this deployment is built and run once it leaves the laptop;
# `osprey scaffold ci` renders the pipeline from it.
#
# Credentials are named here, never written here: declare each variable under
# `env.required` and put its value in the deploy host's .env.
deploy:
  ci: gitlab
  image_source: local   # the deploy host builds its own images; no registry
  host:
    name: appsdev2
    fqdn: appsdev2.example.org
    user: operator
    project_path: /home/operator/deployments/als-exemplar

"""

#: The same block as the bundled preset leaves it — commented out, no
#: coordinates, no CI pipeline to render from. Without a deploy block nothing
#: propagates ``image_source``, so the ``config:`` block states it instead.
DEPLOY_BLOCK_COMMENTED = """
# --- Deployment coordinates --------------------------------------------------
# Where this deployment is built, pushed, and run. Needed only once it leaves
# the laptop; `osprey scaffold ci` renders the pipeline from it.
#
# Credentials are named here, never written here: declare each variable under
# `env.required` and put its value in the deploy host's .env.
#
# deploy:
#   ci: gitlab
#   registry:
#     url: git.example.org:5050/physics/production/facility-profiles
#     token_env_var: FACILITY_REGISTRY_TOKEN
#   host:
#     name: appsdev2
#     fqdn: appsdev2.example.org
#     user: operator
#     project_path: /home/operator/projects/facility-profiles

"""

#: The ``config:`` line the commented-out deploy block leaves the profile
#: needing, and the filled-in one forbids. Substituted into the profile text at
#: the ``@WEB_TERMINALS_IMAGE_SOURCE@`` marker.
WEB_TERMINALS_IMAGE_SOURCE_LINE = (
    "    # No deploy block yet, so this is image_source's only home: build each\n"
    "    # terminal image here rather than pulling it from a registry.\n"
    "    image_source: local"
)


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE zone — logins
# ─────────────────────────────────────────────────────────────────────────────

TIER_READONLY_YML = """\
# Als Exemplar (readonly) — one access level of this deployment's agent
#
# A tier adds to profile.yml and never subtracts from it: the build lays this
# file over that one, picking up any edit you make there. Services, data and
# ports stay profile.yml's. To see the combined result:
#   osprey validate tiers/readonly.yml
#
# Made from the bundled `readonly` login. Everything it sets is written out
# below and is yours to edit. Nothing is hidden or inherited from the package.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   content hash: @PRESET_HASH:tiers/readonly@

name: Als Exemplar (readonly)

# ── Config overrides ─────────────────────────────────────────────────────────
# Dotted keys ONLY, as in the deployment's own config: block.
config:
  # The axis this tier hard-pins. `never` wins over the deployment's own
  # ceiling, since a tier's key beats the root's, so no session of this
  # tier writes to any machine the deployment configures.
  control_system.writes: never

# What this file was materialized from. Emitted, not hand-written: `osprey
# validate` mentions it when the tier has changed since the repo last
# took it. This file is the source of truth: edit it freely.
provenance:
  preset: readonly
  preset_hash: @PRESET_HASH:tiers/readonly@
"""

TIER_READWRITE_YML = """\
# Als Exemplar (readwrite) — one access level of this deployment's agent
#
# A tier adds to profile.yml and never subtracts from it: the build lays this
# file over that one, picking up any edit you make there. Services, data and
# ports stay profile.yml's. To see the combined result:
#   osprey validate tiers/readwrite.yml
#
# Made from the bundled `readwrite` login. Everything it sets is written out
# below and is yours to edit. Nothing is hidden or inherited from the package.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   content hash: @PRESET_HASH:tiers/readwrite@

name: Als Exemplar (readwrite)

# The write-oriented panels, added by name to the deployment's builtin set.
# Each tab's URL, path and label are not spelled here: the deployment's build
# derives them when it injects the event dispatcher and the bluesky-web
# sidecar, and this tier's render is told them from the deployment's render
# (the Reach Contract, `osprey.deployment.reach`), so a sidecar moved in the
# deployment's profile moves the tab with it.
web_panels:
  - events          # EVENTS dashboard tab (event dispatcher)
  - bluesky         # Plan authoring, the plan queue, and the run's live results

# ── Config overrides ─────────────────────────────────────────────────────────
# Dotted keys ONLY, as in the deployment's own config: block.
config:
  # The tier boundary, pinned rather than left to the deployment's root, so
  # a root that says `never` does not take this tier's writes away.
  control_system.writes: asked

# What this file was materialized from. Emitted, not hand-written: `osprey
# validate` mentions it when the tier has changed since the repo last
# took it. This file is the source of truth: edit it freely.
provenance:
  preset: readwrite
  preset_hash: @PRESET_HASH:tiers/readwrite@
"""

TIER_ADMIN_YML = """\
# Als Exemplar (admin) — one access level of this deployment's agent
#
# A tier adds to profile.yml and never subtracts from it: the build lays this
# file over that one, picking up any edit you make there. Services, data and
# ports stay profile.yml's. To see the combined result:
#   osprey validate tiers/admin.yml
#
# Made from the bundled `admin` login. Everything it sets is written out
# below and is yours to edit. Nothing is hidden or inherited from the package.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   content hash: @PRESET_HASH:tiers/admin@

name: Als Exemplar (admin)

# The write-oriented panels, exactly as the readwrite tier declares them: the
# admin tier is a full operator desk plus deployment editing, never an operator
# desk minus. Added by name to the deployment's builtin set. Each tab's URL,
# path and label are not spelled here: the deployment's build derives them when
# it injects the event dispatcher and the bluesky-web sidecar, and this tier's
# render is told them from the deployment's render (the Reach Contract,
# `osprey.deployment.reach`).
web_panels:
  - events          # EVENTS dashboard tab (event dispatcher)
  - bluesky         # Plan authoring, the plan queue, and the run's live results

# The guided configuration workflow, left out of the deployment's own
# selection on purpose because it edits config.yml and .mcp.json. Added by name
# to the deployment's skills.
skills:
  - setup-mode      # Inspect the deployment's configuration and patch it

# ── Config overrides ─────────────────────────────────────────────────────────
# Dotted keys ONLY, as in the deployment's own config: block.
config:
  # The top of `never`, `asked` and `allowed`, one above readwrite's `asked`;
  # each machine's write is still decided by the login's own switch.
  # What makes this the admin tier is the deployment-editing block below, not a
  # wider write surface.
  control_system.writes: allowed
  # The axis this tier is defined by: the four privileges the deployment
  # floors, all lifted here and nowhere else.
  #
  # The deployment-editing tool. `remove_deny` subtracts the deployment's deny
  # for this render alone, the direction a floor has to be lifted in, since
  # string lists only ever union. What is left is the `ask` entry the workspace
  # server declares, which routes the call through the approval hook.
  claude_code.permissions.remove_deny:
    - mcp__osprey_workspace__setup_patch
  # The same capability from the browser: the web Config panel edits the
  # running deployment's configuration.
  web.config_panel.enabled: true
  # The gallery is readable at every tier; this turns its edit, create and
  # delete surfaces back on. Its contents are shared deployment state, which is
  # exactly what this tier is for.
  web.scaffold_gallery.write_enabled: true
  # The raw terminal beside the chat: a shell next to the agent, so a
  # privilege like the three above and lifted here alone.
  web.terminal: true

# What this file was materialized from. Emitted, not hand-written: `osprey
# validate` mentions it when the tier has changed since the repo last
# took it. This file is the source of truth: edit it freely.
provenance:
  preset: admin
  preset_hash: @PRESET_HASH:tiers/admin@
"""

SHARED_LOGBOOK_YML = """\
# Logbook Research — a narrow login of this deployment (`lists: own`)
#
# The lists below are its whole selection: nothing is inherited from
# profile.yml's lists or subtracted from them, and profile.yml's PreToolUse
# guards reach it whatever they say. Services, data and provider are
# profile.yml's, and so is the model unless a top-level `model:` here names one
# the provider serves. Its config: keys are laid over profile.yml's. To see the
# combined result:
#   osprey validate tiers/logbook.yml
#
# Made from the bundled `logbook` login. Everything it sets is written out
# below and is yours to edit. Nothing is hidden or inherited from the package.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   content hash: @PRESET_HASH:tiers/logbook@

name: Logbook Research

# The whole selection is the lists below.
lists: own

# The logbook-research brief instead of the control-room operator one: the
# agent's whole brief is written for searching, reading and synthesising
# logbook entries through the ARIEL tools.
claude_md_template: CLAUDE.logbook.md.j2

# Open on the LOGBOOK (ARIEL search) tab. The always-on Workspace tab stays present (the
# deep-research skill hands artifacts off through it); it is just not the one
# you land on.
default_panel: ariel

# No channel finder: finding a channel address is not logbook work, and the
# channel-finder server is switched off below. A deployment that wants channel
# lookups beside the logbook offers the `channel-finder` login.
channel_finder_mode: null

hooks:
  - approval          # Gate logbook entry creation on user approval prompt
  - error-guidance    # Post-error hook that surfaces remediation hints
  - memory-guard      # Gate Write to memory files, NotebookEdit to agent-data artifacts and notebooks
  - notebook-update   # Sync CLAUDE.md notebook after each session
  - config-drift      # Warn at session start when the build is out of date
  - focus-validate    # Strip stale artifact IDs from focus_state.txt on each prompt
  - panels-context    # Tell the agent which web terminal panels exist
  - workspace-delta   # Report web workspace changes since the agent's last turn
  - control-context   # Tell the agent the active control target and each target's write state
  - turn-state        # Tell the web terminal when a turn starts and ends

rules:
  # The safety rule governs no tool this login carries today. It stays because
  # the login runs inside a deployment that does move hardware: if a control
  # server is ever switched back on here, the rule is already in place.
  - safety            # Core safety rules: never write without approval
  - error-handling    # Standard error handling and retry guidance
  - artifacts         # Rules for saving diagnostic artifacts
  - rules/facility    # Facility-level conventions (naming, units, logbook)
  - workflows         # Approved workflow patterns (plan, delegate, parallelize)
  - timezone          # Always localise timestamps to facility timezone

# Logbook search and deep research run as SKILLS from the main agent, with the
# whole session's context, rather than through a subagent boundary that a
# single-purpose agent gains nothing from crossing.
skills:
  - session-report          # Summarise session actions and outcomes to the logbook
  - logbook-deep-research   # Multi-phase logbook investigation

agents:
  # Structural machine questions a logbook investigation runs into ("which
  # magnets sit in sector 3?") are answered from the deployment's graph store.
  - facility-knowledge-graph  # Structural machine queries against the facility knowledge graph

output_styles:
  - control-operator  # Terse, actionable output style

web_panels:
  - ariel             # ARIEL search interface

# No tool servers of its own; the deployment's facility servers are not this
# login's to inherit.
mcp_servers: {}

# ── Config overrides ─────────────────────────────────────────────────────────
# Dotted keys ONLY, as in the deployment's own config: block. These win over
# the deployment's config; the deployment's own tool-server switches never
# reach this render, so every server this login does without is named here.
config:
  # No control-system surface at all: the tools are absent, not merely unused.
  # Each line is a decision about a server the deployment runs.
  claude_code.servers.controls.enabled: false
  claude_code.servers.python.enabled: false
  claude_code.servers.channel-finder.enabled: false
  claude_code.servers.bluesky.enabled: false
  claude_code.servers.health.enabled: false
  # Channel records and alarms are the `channel-finder` login's.
  claude_code.servers.channel-directory.enabled: false
  # The facility knowledge bundle answers "how is the machine documented"; that
  # is the `knowledge` login's question, not this one's.
  claude_code.servers.osprey_facility_knowledge.enabled: false
  # Kept on: `osprey_workspace` (the Workspace tab), `ariel` (the point of this
  # login) and `graph` (the facility-knowledge-graph subagent dials the
  # deployment's graph store). The event dispatcher renders only with the
  # EVENTS panel, which no shared login carries.
  #
  # The write boundary: `never`, the only value a shared login may spell.
  control_system.writes: never
  # Creating a logbook entry is this agent's only write of any kind, and it is
  # approval-gated like every other write. Publishing is the half that reaches
  # the facility's logbook, so it is gated too.
  approval.tools.entry_create: always
  approval.tools.entry_publish: always
  # No control-target picker in the title bar: nothing here reaches the machine.
  web.control_target_picker: false

# What this file was materialized from. Emitted, not hand-written: `osprey
# validate` mentions it when the tier has changed since the repo last
# took it. This file is the source of truth: edit it freely.
provenance:
  preset: logbook
  preset_hash: @PRESET_HASH:tiers/logbook@
"""

SHARED_KNOWLEDGE_YML = """\
# Facility Knowledge — a narrow login of this deployment (`lists: own`)
#
# The lists below are its whole selection: nothing is inherited from
# profile.yml's lists or subtracted from them, and profile.yml's PreToolUse
# guards reach it whatever they say. Services, data and provider are
# profile.yml's, and so is the model unless a top-level `model:` here names one
# the provider serves. Its config: keys are laid over profile.yml's. To see the
# combined result:
#   osprey validate tiers/knowledge.yml
#
# Made from the bundled `knowledge` login. Everything it sets is written out
# below and is yours to edit. Nothing is hidden or inherited from the package.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   content hash: @PRESET_HASH:tiers/knowledge@

name: Facility Knowledge

# The whole selection is the lists below.
lists: own

# The knowledge brief: answering "how is the machine built" from three
# read-only sources and citing which one answered.
claude_md_template: CLAUDE.knowledge.md.j2

# Open on the KNOWLEDGE tab. The CHANNELS tab is the other one this login keeps.
default_panel: okf

# Channel addresses come from the graph, the same store the knowledge-graph
# subagent queries, so a channel and the device it belongs to have one source.
channel_finder_mode: graph

hooks:
  - approval          # Enforce config.yml approval policy (fail-closed default for any write tool)
  - error-guidance    # Post-error hook that surfaces remediation hints
  - memory-guard      # Gate Write to memory files, NotebookEdit to agent-data artifacts and notebooks
  - notebook-update   # Sync CLAUDE.md notebook after each session
  - cf-feedback-capture  # Capture channel-finder accuracy feedback for tuning
  - config-drift      # Warn at session start when the build is out of date
  - focus-validate    # Strip stale artifact IDs from focus_state.txt on each prompt
  - panels-context    # Tell the agent which web terminal panels exist
  - workspace-delta   # Report web workspace changes since the agent's last turn
  - control-context   # Tell the agent the active control target and each target's write state
  - turn-state        # Tell the web terminal when a turn starts and ends

rules:
  # The safety rule governs no tool this login carries today. It stays because
  # the login runs inside a deployment that does move hardware.
  - safety            # Core safety rules: never write without approval
  - error-handling    # Standard error handling and retry guidance
  - artifacts         # Rules for saving diagnostic artifacts
  - rules/facility    # Facility-level conventions (naming, units, logbook)
  - timezone          # Always localise timestamps to facility timezone

# No skills: every bundled skill either writes to the logbook, drives the
# machine or needs the Python sandbox, and this login reaches none of them.
skills: []

agents:
  - channel-finder            # Finds channel addresses in the graph
  - facility-knowledge        # Look up facility documentation, procedures, and device specs
  - facility-knowledge-graph  # Structural machine queries against the facility knowledge graph

output_styles:
  - control-operator  # Terse, actionable output style

web_panels:
  - okf               # KNOWLEDGE tab, for browsing the facility knowledge bundle
  - channel-finder    # Interactive channel-finder web UI

# No tool servers of its own; the deployment's facility servers are not this
# login's to inherit.
mcp_servers: {}

# ── Config overrides ─────────────────────────────────────────────────────────
# Dotted keys ONLY, as in the deployment's own config: block. These win over
# the deployment's config; the deployment's own tool-server switches never
# reach this render, so every server this login does without is named here.
config:
  # No control-system surface and no logbook: each line is a decision about a
  # server the deployment runs.
  claude_code.servers.controls.enabled: false
  claude_code.servers.python.enabled: false
  claude_code.servers.bluesky.enabled: false
  claude_code.servers.health.enabled: false
  # The logbook is the `logbook` login's.
  claude_code.servers.ariel.enabled: false
  # Channel records and alarms are the `channel-finder` login's.
  claude_code.servers.channel-directory.enabled: false
  # Kept on: `osprey_workspace` (the Workspace tab), `osprey_facility_knowledge`
  # (the bundle), `channel-finder` and `graph` (the store both read). The event
  # dispatcher renders only with the EVENTS panel, which no shared login carries.
  #
  # Reading the bundle, never writing to it: drafting a concept is the
  # deployment's editors' work, not a shared card's.
  claude_code.permissions.deny:
    - mcp__osprey_facility_knowledge__draft_concept
  # The write boundary: `never`, the only value a shared login may spell.
  control_system.writes: never
  # No control-target picker in the title bar: nothing here reaches the machine.
  web.control_target_picker: false

# What this file was materialized from. Emitted, not hand-written: `osprey
# validate` mentions it when the tier has changed since the repo last
# took it. This file is the source of truth: edit it freely.
provenance:
  preset: knowledge
  preset_hash: @PRESET_HASH:tiers/knowledge@
"""

SHARED_CHANNEL_FINDER_YML = """\
# Channel Finder — a narrow login of this deployment (`lists: own`)
#
# The lists below are its whole selection: nothing is inherited from
# profile.yml's lists or subtracted from them, and profile.yml's PreToolUse
# guards reach it whatever they say. Services, data and provider are
# profile.yml's, and so is the model unless a top-level `model:` here names one
# the provider serves. Its config: keys are laid over profile.yml's. To see the
# combined result:
#   osprey validate tiers/channel-finder.yml
#
# Made from the bundled `channel-finder` login. Everything it sets is written out
# below and is yours to edit. Nothing is hidden or inherited from the package.
#
#   emitted by OSPREY @OSPREY_VERSION@
#   content hash: @PRESET_HASH:tiers/channel-finder@

name: Channel Finder

# The whole selection is the lists below.
lists: own

# The channel-finder brief: how to query, narrow and report channel addresses.
claude_md_template: CLAUDE.channel-finder.md.j2

# Open on the CHANNELS tab.
default_panel: channel-finder

# File-based: the hierarchical channel database from the deployment's data
# tree, browsed level by level. No graph store is needed.
channel_finder_mode: hierarchical

hooks:
  - approval          # Enforce config.yml approval policy (fail-closed default for any write tool)
  - error-guidance    # Post-error hook that surfaces remediation hints
  - memory-guard      # Gate Write to memory files, NotebookEdit to agent-data artifacts and notebooks
  - notebook-update   # Sync CLAUDE.md notebook after each session
  - cf-feedback-capture  # Capture channel-finder accuracy feedback for tuning
  - config-drift      # Warn at session start when the build is out of date
  - focus-validate    # Strip stale artifact IDs from focus_state.txt on each prompt
  - panels-context    # Tell the agent which web terminal panels exist
  - workspace-delta   # Report web workspace changes since the agent's last turn
  - control-context   # Tell the agent the active control target and each target's write state
  - turn-state        # Tell the web terminal when a turn starts and ends

rules:
  # The safety rule governs no tool this login carries today. It stays because
  # the login runs inside a deployment that does move hardware.
  - safety            # Core safety rules: never write without approval
  - error-handling    # Standard error handling and retry guidance
  - artifacts         # Rules for saving diagnostic artifacts
  - rules/facility    # Facility-level conventions (naming, units, logbook)
  - workflows         # Approved workflow patterns (plan, delegate, parallelize)
  - timezone          # Always localise timestamps to facility timezone

# No skills: every bundled skill either writes to the logbook, drives the
# machine or needs the Python sandbox, and this login reaches none of them.
skills: []

agents:
  - channel-finder    # Finds channel addresses (the mode above decides how)

output_styles:
  - control-operator  # Terse, actionable output style

web_panels:
  - channel-finder    # Interactive channel-finder web UI

# No tool servers of its own; the deployment's facility servers are not this
# login's to inherit.
mcp_servers: {}

# ── Config overrides ─────────────────────────────────────────────────────────
# Dotted keys ONLY, as in the deployment's own config: block. These win over
# the deployment's config; the deployment's own tool-server switches never
# reach this render, so every server this login does without is named here.
config:
  # No control-system surface: each line is a decision about a server the
  # deployment runs.
  claude_code.servers.controls.enabled: false
  claude_code.servers.python.enabled: false
  claude_code.servers.bluesky.enabled: false
  claude_code.servers.health.enabled: false
  # The logbook is the `logbook` login's, the knowledge bundle the `knowledge`
  # login's.
  claude_code.servers.ariel.enabled: false
  claude_code.servers.osprey_facility_knowledge.enabled: false
  # No graph: this login is file-based, so it never dials the deployment's graph
  # store even when one runs.
  claude_code.servers.graph.enabled: false
  # Kept on: `osprey_workspace` (the Workspace tab), `channel-finder` (the
  # point of this login) and `channel-directory` (channel records, alarms and
  # the server fleet, read-only). The event dispatcher renders only with the EVENTS
  # panel, which no shared login carries.
  #
  # The write boundary: `never`, the only value a shared login may spell.
  control_system.writes: never
  # No control-target picker in the title bar: nothing here reaches the machine.
  web.control_target_picker: false

# What this file was materialized from. Emitted, not hand-written: `osprey
# validate` mentions it when the tier has changed since the repo last
# took it. This file is the source of truth: edit it freely.
provenance:
  preset: channel-finder
  preset_hash: @PRESET_HASH:tiers/channel-finder@
"""

# ─────────────────────────────────────────────────────────────────────────────
# SOURCE zone — dispatch triggers
# ─────────────────────────────────────────────────────────────────────────────


def packaged_tutorial_triggers_yml() -> str:
    """The packaged ``tutorial_triggers.yml``, which ``osprey init`` copies verbatim.

    Read rather than frozen, for the same reason the provider catalog is: the
    package owns this file's content, so a copy here would prove only that
    someone remembered to update two places. What the byte comparison
    downstream is for is that init copies the trigger file through unchanged,
    and that is what reading it here asserts.

    Resolved the way the CLI resolves it
    (``osprey.cli.build_profile_presets._triggers_dir``), so the exemplar and
    the emission it is compared against read one file.
    """
    package = importlib.resources.files("osprey.profiles.triggers")
    return (Path(str(package)) / "tutorial_triggers.yml").read_text(encoding="utf-8")


#: The demonstration triggers the ``demo`` preset ships, which
#: ``init`` writes into a new repo as ``triggers.yml``. Resolved at import,
#: because :data:`BASE_SOURCE_FILES` is built at import.
TRIGGERS_YML = packaged_tutorial_triggers_yml()


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE zone — git, secrets, README
# ─────────────────────────────────────────────────────────────────────────────

GITIGNORE = """\
# This repo is the deployment: the source zone is tracked, and the
# generated or secret zones below never are. A fresh deployment has a clean
# `git status` from birth.

# OUTPUT — rendered by `osprey build` from the source zone. Regenerable in
# full, so it is never committed.
/build/

# STATE — the agent's memory, sessions, and audit log. Durable, host-local,
# and nobody else's business.
/var/

# The source zone `osprey init --force` is replacing, while the new one
# renders. A successful run removes it; one that is killed outright leaves it,
# and the next `osprey init` puts its contents back. Never committed either
# way — for the seconds it exists it is a second copy of files already tracked.
/.osprey-replaced-source-zone/

# APPLICATION VENDOR FILES — fetched by `osprey build` into each application's
# panel from its `vendor:` list. Build output inside the source zone.
/apps/*/panel/vendor/

# SECRETS — provider keys you set plus the tokens `osprey up` mints, and the
# lock file the write-back path creates beside them. Two exceptions carry no
# values a host may not share: .env.example, the documented variable list, and
# .env.shared, this deployment's committed defaults.
#
# Every zone entry above is anchored to the repo root with a leading slash. An
# unanchored `build/` or `.env*` would also swallow a same-named path anywhere
# deeper in the tree — including files moved there later — and it would do it
# silently.
#
# The same pattern covers `.env.variant`, which is not a secret but is
# host-local for the same reason: it holds `OSPREY_PROFILE_VARIANT=<name>`, naming
# which `profiles/<name>.yml` overlay THIS host builds. Committing it would
# hand this host's choice to every other one.
/.env*
!/.env.example
!/.env.shared

# The compose document a deploy merges here when the container runtime needs a
# single file. Machine-written, rewritten by every `osprey up`, removed by
# `osprey reset` — anchored for the same reason the zones above are.
/.osprey-compose.yml

# OS / editor noise, and the bytecode Python leaves beside any server package
# run in place. Deliberately unanchored: these are junk at any depth.
.DS_Store
*.swp
*.swo
__pycache__/
*.py[co]
"""

ENV_EXAMPLE = """\
# Als Exemplar Environment Configuration
#
# Every variable this deployment supplies: the provider keys, whatever its
# profile declares, and the tokens `osprey up` mints. Copy this file to `.env`
# at the repository root, beside `profile.yml`, and fill in what you need. That
# one file holds all your secrets, and a value in it survives every rebuild.
#
# Not listed here: the host-level knobs a command reads from its own environment
# (CONTAINER_RUNTIME, OSPREY_OFFLINE, ...), and the names the build stamps into
# the containers. The Environment Variables reference covers both.
#
# This file has no secrets in it and is safe to commit.
#
# The `.env` files at the repository root, and which one to edit:
#
#   .env.shared    the settings that are the same on every host; committed
#   .env           this host's own values and every key; wins over
#                  .env.shared when both set the same one
#   .env.example   this file: documentation, no values, never read at run time
#
# Anything else starting with `.env` is written by OSPREY itself (`osprey up`
# keeps `.env.auth` there, for one) — kept out of git, and not edited by hand.

# API key for the provider this assistant uses.
# Needed when the web terminals run in containers or call the Anthropic API
# directly; a host `osprey web` signed in to Claude needs none.
# ANTHROPIC_API_KEY=your-anthropic-api-key-here

# Other providers OSPREY supports. Uncomment one if you switch to it with
# `osprey set provider=...`.
# OPENAI_API_KEY=your-openai-api-key-here
# GOOGLE_API_KEY=your-google-api-key-here
# CBORG_API_KEY=your-cborg-api-key-here
# AMSC_MAG_API_KEY=your-amsc-mag-api-key-here
# ARGO_API_KEY=your-argo-api-key-here
# STANFORD_API_KEY=your-stanford-api-key-here
# ALS_APG_API_KEY=your-als-apg-api-key-here
# OPENROUTER_API_KEY=your-openrouter-api-key-here
# ASKSAGE_API_KEY=your-asksage-api-key-here

# Proxy settings (NO_PROXY, HTTP_PROXY, HTTPS_PROXY) live in `.env.shared`:
# a site behind a corporate firewall is behind it on every host, so they are a
# shared default rather than something each operator sets again.

# Service passwords. `osprey up` generates a strong random value for each of
# these when it deploys the matching service, and writes it into this repo's
# .env. Set one by hand only to keep a value the deployment must not change,
# such as the password on a database volume you already have.
# EVENT_DISPATCHER_TOKEN=  # event_dispatcher, dispatch_worker — authenticates callers to the event-dispatcher API
# DISPATCH_WORKER_TOKEN=  # event_dispatcher, dispatch_worker — authenticates the dispatch worker back to the dispatcher
# BLUESKY_LAUNCH_TOKEN=  # bluesky — arms the Bluesky bridge's plan-launch endpoint
# BLUESKY_TILED_API_KEY=  # bluesky — the key the bridge presents to the co-deployed Tiled catalog
# BLUESKY_VA_LAUNCH_TOKEN=  # bluesky_va — arms the plan-launch endpoint of the second Bluesky lane, the one serving the virtual accelerator (only on a deployment with `bluesky.second_lane`)
# BLUESKY_LIVE_LAUNCH_TOKEN=  # bluesky_live — arms the plan-launch endpoint of the second Bluesky lane, the one serving the live machine (only on a deployment with `bluesky.second_lane`)
# BLUESKY_STANDIN_LAUNCH_TOKEN=  # bluesky_standin — arms the plan-launch endpoint of the Bluesky lane serving the live stand-in soft IOC (only on a deployment with `bluesky.second_lane`)
# OSPREY_TERMINAL_SECRET=  # bluesky_web, optimizer_web — the operator login secret for the bluesky-web and optimizer-web panels' web gates
# OPTIMIZER_LAUNCH_TOKEN=  # optimizer, optimizer_web — arms the optimizer API's routes that start runs, write to the machine or load a model
# ARIEL_DB_PASSWORD=  # postgresql — ARIEL Postgres password (also fills the agent's derived DSN)
# ARIEL_DB_READONLY_PASSWORD=  # postgresql — password of the SELECT-only Postgres role the agent's SQL tool queries through
# MONGO_ROOT_PASSWORD=  # mongodb — archiver store root password (the seeder, recorder and agent all authenticate with it)
# GRAPHDB_PASSWORD=  # graphdb — graph store password (the seeder, health check and deploy staging all authenticate with it)
"""

#: The committed half of the env chain, as `osprey init` authors it: every line
#: a comment, because a deployment needs no shared defaults to run. `.env`
#: beside it carries this host's values and wins on any key both files set.
ENV_SHARED = """\
# Als Exemplar — shared, committed defaults.
#
# The non-secret half of this deployment's environment, and the one env file
# that IS tracked in git. Every host that clones this repo starts from the
# values here, so a setting the whole site needs — a proxy, a facility
# hostname, a shared port — belongs in this file rather than in each
# operator's own `.env`.
#
# Precedence, lowest first:
#
#   .env.shared   these defaults, committed, the same on every host
#   .env          this host's own values and every secret — LOCAL WINS
#
# A key set in both files takes its value from `.env`. There is nothing more to
# it than that: same syntax, same variables, lower precedence.
#
# One exception, and only if profile.yml asks for it: a variable listed under
# `env.pinned` is this file's to decide. `osprey up` refuses to start when
# `.env` or a shell export sets one.
#
# Never put a secret here — this file is committed. An API key, a token or a
# password goes in `.env`, which git ignores and which never leaves the host.
# Neither file ever enters a container image; both are read at run time.

# Proxy settings — uncomment if this site sits behind a corporate firewall.
# NO_PROXY=localhost,127.0.0.1
# HTTP_PROXY=http://proxy.example.com:8080
# HTTPS_PROXY=http://proxy.example.com:8080

# Site CA bundle — uncomment if a proxy re-signs TLS with a site CA.
# The login service does not receive it (nothing mounts a CA into that image),
# so an identity-provider fetch behind such a proxy still fails there.
# On RHEL-family hosts the system bundle lives here:
# SSL_CERT_FILE=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
# REQUESTS_CA_BUNDLE=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
# NODE_EXTRA_CA_CERTS=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
"""

#: Written only when the factory is asked for a seeded repo. Values are the
#: obviously-fake shape a test wants: present, well-formed, never a real key.
ENV_SEEDED = """\
ANTHROPIC_API_KEY=sk-ant-exemplar-not-a-real-key
EVENT_DISPATCHER_TOKEN=exemplar-dispatcher-token
DISPATCH_WORKER_TOKEN=exemplar-worker-token
"""

README_MD = """\
# Als Exemplar

This folder is your OSPREY assistant. Everything it is made of lives here. Its
name on this machine — the containers, volumes and images — is `project_name:`
in `profile.yml`, not the folder name.

## What is in here

| What | Where | In git? | Kept? |
| --- | --- | --- | --- |
| Your settings | `profile.yml`, `providers.yml`, `facility/`, `web/`, `tiers/`, `apps/`, `triggers.yml`, `agent/context/`, `agent/watchdogs/`, `agent/code_review/`, `agent/rules/` | yes | yes |
| Your API keys | `.env` | no | yes |
| Generated files | `build/` | no | no, safe to delete |
| The agent's memory and record | `var/agent_data/`, `var/agent_record/` | no | yes |

In full, the first row is: `profile.yml`, `providers.yml`, `facility/`, `web/`, `tiers/`, `apps/`, `.osprey/`, `triggers.yml`, `agent/context/`, `.env.example`, `agent/watchdogs/`, `agent/code_review/`, `agent/rules/`, `.gitignore`, `.env.shared`, `README.md`, `ops/ci-extra.yml`.

`build/` is generated from your settings every time you run `osprey build`.
Deleting it is always safe: no settings, no keys and no agent memory live there.

## The `.env` files

Two of these are yours to edit, one is documentation, and anything else
starting with `.env` is generated by a deploy — kept out of git, and never
edited by hand.

| File | What it is for | In git? |
| --- | --- | --- |
| `.env.shared` | edit — the settings that are the same on every host | yes |
| `.env` | edit — this host's own values, and every key | no |
| `.env.example` | documentation — every variable this deployment reads | yes |
| `.env.merged` | generated — the settings a deploy hands the containers | no |

`.env.shared` and `.env` are read together, `.env` last: if the same
setting appears in both, the one in `.env` wins. That is how a single host
changes a shared default without affecting anyone else. None of these files go
into a container image — they are all read when the deployment starts.

If `profile.yml` lists a variable under `env.pinned`, that one is the exception:
`.env.shared` decides it, and `osprey up` refuses to start when `.env`
or a shell export disagrees.

`.osprey-compose.yml` at the root is generated the same way, so a deploy
can hand the container runtime one file instead of several. It is kept out of
git, holds no keys, is rewritten by every `osprey up`, and `osprey reset`
removes it.

## Everyday commands

```bash
osprey build          # turn your settings into something runnable
osprey up -d          # start it in the background
osprey status         # what is running, and is it up to date
osprey logs           # watch the logs
osprey down           # stop it
```

Run these from anywhere inside this folder. They find their way to the top on
their own, so they need no arguments. `--repo PATH` points them somewhere else.

## Changing something

Edit `profile.yml` (or run `osprey set model=claude-sonnet-5` to change one setting),
then:

```bash
osprey build && osprey up -d
```

`osprey up` starts what `osprey build` last produced. If you change your
settings without rebuilding, `up` stops and tells you what changed, so a
half-finished edit cannot reach a running system. `osprey up --build` does both
steps; `osprey up --as-built` starts the previous build anyway.

## Running it on a server

To run this somewhere other than your own machine, fill in the `deploy:` section
at the end of `profile.yml` (which server, which CI system), then run:

```bash
osprey scaffold ci
```

That writes the pipeline files. Your own extra CI jobs go in `ops/ci-extra.yml`,
which nothing ever overwrites.

## Starting over

```bash
osprey reset          # stops everything, then deletes containers, agent data and build/
```

`reset` keeps the agent record and your API keys. `osprey reset --purge-audit`
deletes the record as well; that plus deleting this folder removes it all.

## Backups

Git covers your settings. `var/` and the root's `.env` files are everything
else — `.env`, and on a deployment with web terminals the deploy-written `.env.auth`,
which holds the password hashes and cannot be regenerated: without it `osprey up`
mints a new password for every user. A backup is a copy of those, and a restore is:

```bash
git clone <this repo> && tar xf state.tar.gz && osprey build && osprey up -d
```

## Common questions

### Adding an MCP server of your own

Put the server's Python package at `agent/mcp_servers/<name>/`. `osprey build` copies
it to `build/_mcp_servers/<name>/`, and an entry under `mcp_servers:`
in `profile.yml` says how to start it:

```yaml
mcp_servers:
  my_server:
    command: "{current_python_env}"
    args: [-m, my_server]
    env:
      PYTHONPATH: "{project_root}/build/_mcp_servers"
```

The hello-world preset ships `example_server` as a worked copy to read. Which
facility artifact kinds the gallery lists is a separate, top-level key, each
type conforming to one base form:

```yaml
artifact_server:
  extension_types:
    beam_study: {label: Beam study, base_form: plots}
```

### Adding a panel of your own

A panel is two halves, and one without the other is a tab that opens nothing.
The id goes in the `web_panels:` list, and its address goes under `config:`, as
the comment above `web_panels:` in `profile.yml` shows:

```yaml
web_panels:
  - elog

config:
  web.panels.elog.url: http://elog.example.org
  web.panels.elog.label: Elog
  web.panels.elog.path: /elog
```

### Mounting an extra directory into a web terminal

Deployments that give people their own web terminals mount per tier, in that
tier's file under `tiers/`. Each entry is a container volume string of two or
three non-empty parts, `source:target` or `source:target:mode`:

```yaml
# tiers/readwrite.yml
extra_mounts:
  - /opt/facility/data:/data:ro
```

Every key named here is written up in full at https://als-apg.github.io/osprey/.
"""


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE zone — CI
# ─────────────────────────────────────────────────────────────────────────────

CI_EXTRA_YML = """\
# Als Exemplar's own pipeline jobs.
#
# .gitlab-ci.yml is emitted by `osprey scaffold ci` and will be overwritten the
# next time it runs. This file never is — put anything facility-specific here:
# extra tests, an IOC smoke check, a notification hook. A job you add here runs
# beside the scaffolded ones; reusing a scaffolded job's name merges the two and
# the scaffolded pipeline's own keys win, so give a job of your own its own name.
#
# Example:
#
#   ioc-smoke-test:
#     stage: validate
#     image: python:3.12-slim
#     script:
#       - ./ops/scripts/ioc_smoke_test.sh

# Placeholder so the include always parses. Delete it when you add a job.
.facility-jobs-go-here: {}
"""

GITLAB_CI_YML = """\
# =============================================================================
# Als Exemplar — deployment pipeline
# =============================================================================
# osprey-scaffold: deploy/gitlab-ci
# osprey-version: @OSPREY_VERSION@
#
# Emitted by `osprey scaffold ci` from the `deploy:` block in profile.yml.
# Re-run that command after editing the block; the marker line above is what
# makes re-emission safe, so a file without it is treated as hand-written and
# left alone unless you pass --force.
#
# Facility-specific jobs go in ops/ci-extra.yml, which this pipeline includes. That
# file is yours — the scaffolder creates it once and never writes it again.
#
# Project-level CI/CD variables this pipeline reads (Settings -> CI/CD ->
# Variables; mask and protect it):
#
#   DEPLOY_SSH_KEY            Private key (File type) for the deploy-host
#                             account in `deploy.host`. CI-only: it
#                             authenticates the deploy job and is never part
#                             of the deployment's own environment.
#
# The deploy host builds its own images (`deploy.image_source: local`), so this
# pipeline needs no registry credential at all.
#
# No secret is ever read into an artifact. The deploy host keeps its own .env —
# the facility's secrets stay where the repo says they live.
# =============================================================================

include:
  # Facility-owned jobs. They run beside everything below and lose on every key
  # this file sets. Guarded by `exists` so a repo that deleted the file still
  # has a valid pipeline.
  - local: ops/ci-extra.yml
    rules:
      - exists:
          - ops/ci-extra.yml

stages:
  - validate
  - deploy

variables:
  DEPLOY_HOST: appsdev2.example.org
  DEPLOY_USER: operator
  DEPLOY_PATH: /home/operator/deployments/als-exemplar

# -----------------------------------------------------------------------------
# Stage 1 — the source zone still renders.
#
# Runs on every commit and needs no credentials: it proves profile.yml is
# well-formed and that build/ can be rendered from it, which is the failure a
# facility most wants to hear about before the deploy window, not during it.
# -----------------------------------------------------------------------------
render-build:
  stage: validate
  image: python:3.12-slim
  before_script:
    # The floor the profile itself declares (requires_osprey_version), so the
    # pipeline can never run an OSPREY that does not understand it.
    - pip install --no-cache-dir "osprey-framework>=2026.10.0"
  script:
    - osprey validate
    - osprey build --skip-lifecycle --skip-deps
  artifacts:
    paths:
      - build/
    expire_in: 1 week

# -----------------------------------------------------------------------------
# Stage 2 — deploy.
#
# Manual and default-branch only: this is the single gate between a green
# pipeline and a running control-room service. `resource_group` serializes it
# so two operators pressing the button cannot interleave on the host.
#
# The host re-renders from the same commit rather than unpacking the artifact
# above, so what runs is reproducible from git alone. `git reset --hard` moves
# only what git tracks — the deployment's own .env and var/ are git-ignored by
# the repo's .gitignore, so the host's secrets and the agent's memory survive
# every deploy by construction. That is why nothing here copies files onto the
# host: an rsync of the working tree would have to be trusted not to delete
# them.
#
# `osprey users env` turns the host's .env into the runtime secrets
# file the web-terminal containers read, before any container starts. `--output`
# is what makes that safe, and it is not optional: without it the command writes
# the assembled secrets to stdout, which here is the job log. It also creates
# the file at mode 0600 from its first byte, which a shell redirect would not —
# on a shared deploy host the difference is every other account being able to
# read the deployment's credentials. The file lands at the repo root, where
# compose reads it, and .gitignore keeps it out of git — so the next deploy's
# `git reset --hard` leaves it alone.
#
# `osprey up` runs ops/scripts/verify.sh afterwards on its own — the deploy's
# health report needs no job of its own.
# -----------------------------------------------------------------------------
deploy:
  stage: deploy
  image: alpine:3.23
  needs:
    - render-build
  before_script:
    - apk add --no-cache openssh-client git
    - mkdir -p ~/.ssh && chmod 700 ~/.ssh
    - cp "$DEPLOY_SSH_KEY" ~/.ssh/id_ed25519 && chmod 600 ~/.ssh/id_ed25519
    - ssh-keyscan -H "$DEPLOY_HOST" >> ~/.ssh/known_hosts
  script:
    - |
      ssh "$DEPLOY_USER@$DEPLOY_HOST" bash -euo pipefail <<REMOTE
      cd $DEPLOY_PATH
      git fetch --prune origin
      git reset --hard $CI_COMMIT_SHA
      osprey build
      osprey users env --output .env.users
      osprey up -d
      REMOTE
  environment:
    name: production
    # The address browsers open this deployment at, derived from the same
    # origin the landing page carries and every terminal checks a write
    # against — not the SSH host the job connects to.
    url: http://127.0.0.1:10000
  resource_group: production
  rules:
    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH
      when: manual
"""

VERIFY_SH = """\
#!/usr/bin/env bash
# =============================================================================
# Als Exemplar — post-deploy health check
# =============================================================================
# osprey-scaffold: deploy/verify
# osprey-version: @OSPREY_VERSION@
#
# Emitted by `osprey scaffold ci` into the repo's ops/scripts/ directory. `osprey
# up` runs it automatically, without --strict, once the containers are up; you
# can also run it by hand from anywhere in the repo:
#
#   ./ops/scripts/verify.sh                # every group
#   ./ops/scripts/verify.sh containers     # one group
#   ./ops/scripts/verify.sh --strict       # exit 1 if anything is flagged
#
# The containers group lists the compose project `osprey up` recorded in
# var/deployment.json, with the runtime it recorded. Before the first
# `osprey up` there is no record: the script says so and checks nothing.
#
# Exits 0 unless run with --strict. A container that is not running or not
# healthy, and a probe that gets no answer, is flagged: it tells an operator
# where to look, and is never by itself the reason a deploy is reported as
# failed. --strict exits 1 when anything is flagged, for a job that should fail
# on it. A group or option the script does not have exits 2.
#
# Needs curl, and python3 to read the record and the container runtime's JSON.
#
# No `set -e`: one probe timing out must not skip the ones after it.
# =============================================================================
set -uo pipefail

GREEN=$'\\033[32m'; RED=$'\\033[31m'; DIM=$'\\033[90m'; BOLD=$'\\033[1m'; RESET=$'\\033[0m'

# Arguments: group names select groups (default: all of them), and --strict
# turns anything flagged into exit 1. The selection is not named GROUPS: bash
# owns that name, and assigning to it silently does nothing.
STRICT=0
SELECTED=""
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    containers|services|web|dispatch) SELECTED="${SELECTED:+$SELECTED }$arg" ;;
    *)
      printf '%s: no group or option %s (groups: %s; option: --strict)\\n' \\
        "$0" "$arg" "containers services web dispatch" >&2
      exit 2
      ;;
  esac
done
PROBE_GROUPS="${SELECTED:-containers services web dispatch}"

# Everything flagged below, counted for the summary and for --strict.
FLAGGED=0

# An HTTP endpoint that answers. Used for anything speaking HTTP.
probe_http() {
  local label="$1" url="$2"
  if curl -sf --max-time 5 -o /dev/null "$url"; then
    printf '  %s✓%s %s\\n' "$GREEN" "$RESET" "$label"
  else
    printf '  %s✗%s %s — no response from %s\\n' "$RED" "$RESET" "$label" "$url"
    FLAGGED=$((FLAGGED + 1))
  fi
}

# A TCP listener. The virtual accelerator serves EPICS Channel Access, not
# HTTP, so a connect is as far as a probe can go without an EPICS client.
probe_tcp() {
  local label="$1" host="$2" port="$3"
  if python3 -c "import socket,sys; s=socket.socket(); s.settimeout(3); \\
sys.exit(s.connect_ex(('$host', $port)))" 2>/dev/null; then
    printf '  %s✓%s %s\\n' "$GREEN" "$RESET" "$label"
  else
    printf '  %s✗%s %s — nothing listening on %s:%s\\n' "$RED" "$RESET" "$label" "$host" "$port"
    FLAGGED=$((FLAGGED + 1))
  fi
}

# The repo root: this script sits in ops/scripts/ under it.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# What `osprey up` recorded it drove, as one "runtime<TAB>project" line. No
# output and status 0 when there is no record; no output and status 3 when the
# file is there but is not a record.
read_record() {
  python3 -c '
import json, os, sys
path = sys.argv[1]
if not os.path.lexists(path):
    sys.exit(0)
try:
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    print("%s\\t%s" % (record["runtime"], record["compose_project"]))
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(3)
' "$REPO_ROOT/var/deployment.json"
}

# Every container of the project as JSON, stopped ones included. podman-compose's
# own `ps` prints no JSON; it lists by the same compose project label.
list_containers() {
  local runtime="$1" project="$2"
  if [ "$runtime" = podman ]; then
    podman ps -a --filter "label=com.docker.compose.project=$project" --format json
  else
    docker compose -p "$project" ps -a --format json
  fi
}

# `ps --format json` on stdin, as one array or one object per line, out as one
# "name<TAB>state<TAB>health" line per container, sorted by name. Health is
# the healthcheck's verdict, from the Health field or else the status text,
# and empty for a container that declares none.
PS_ROWS='
import json, sys
text = sys.stdin.read().strip()
try:
    data = json.loads(text) if text else []
except ValueError:
    data = [json.loads(line) for line in text.splitlines() if line.strip()]
rows = []
for row in data if isinstance(data, list) else [data]:
    names = row.get("Name") or row.get("Names") or "?"
    name = names[0] if isinstance(names, list) else str(names).split(",")[0]
    state = str(row.get("State") or "unknown").lower()
    if state == "exited" and row.get("ExitCode") is not None:
        state = "exited (%s)" % row["ExitCode"]
    health = str(row.get("Health") or "").lower()
    if not health:
        status = str(row.get("Status") or "").lower()
        health = next((t for t in ("unhealthy", "healthy", "starting") if t in status), "")
    rows.append((name, state, health))
for row in sorted(rows):
    print("\\t".join(row))
'

# One line per container of the recorded project, listed with the recorded
# runtime; a container not running, or running unhealthy, is flagged. The loop
# reads a here-string, not a pipe, so the count survives it.
check_containers() {
  local runtime="$1" project="$2" listing rows name state health
  if ! listing="$(list_containers "$runtime" "$project")" \\
    || ! rows="$(printf '%s' "$listing" | python3 -c "$PS_ROWS")"; then
    printf '  %s✗%s could not list project %s with %s\\n' "$RED" "$RESET" "$project" "$runtime"
    FLAGGED=$((FLAGGED + 1))
    return
  fi
  if [ -z "$rows" ]; then
    printf '  %s✗%s project %s has no containers\\n' "$RED" "$RESET" "$project"
    FLAGGED=$((FLAGGED + 1))
    return
  fi
  while IFS=$'\\t' read -r name state health; do
    if [ "$state" != running ]; then
      printf '  %s✗%s %s — %s\\n' "$RED" "$RESET" "$name" "$state"
      FLAGGED=$((FLAGGED + 1))
    elif [ "$health" = unhealthy ]; then
      printf '  %s✗%s %s — running but unhealthy\\n' "$RED" "$RESET" "$name"
      FLAGGED=$((FLAGGED + 1))
    elif [ "$health" = starting ]; then
      printf '  %s…%s %s — healthcheck still starting\\n' "$DIM" "$RESET" "$name"
    else
      printf '  %s✓%s %s\\n' "$GREEN" "$RESET" "$name"
    fi
  done <<< "$rows"
}

wants() { case " $PROBE_GROUPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# The deployment every group checks is the one the record names. With no record,
# or one that cannot be read, that is the one thing flagged and no group runs.
RECORD="$(read_record)"
RECORD_STATUS=$?
RUNTIME="${RECORD%%$'\\t'*}"
PROJECT="${RECORD#*$'\\t'}"
if [ "$RECORD_STATUS" -eq 0 ] && [ -z "$RECORD" ]; then
  printf '\\n  %s✗%s nothing has been deployed from this repo yet — run osprey up\\n' \\
    "$RED" "$RESET"
  FLAGGED=1
  PROBE_GROUPS=""
elif [ "$RECORD_STATUS" -ne 0 ] || [ -z "$PROJECT" ] \\
  || { [ "$RUNTIME" != docker ] && [ "$RUNTIME" != podman ]; }; then
  printf '\\n  %s✗%s var/deployment.json is unreadable — run osprey up to rewrite it\\n' \\
    "$RED" "$RESET"
  FLAGGED=1
  PROBE_GROUPS=""
fi

# ── Containers ───────────────────────────────────────────────────────────────
# Every container of the recorded compose project, stopped ones included.
if wants containers; then
  printf '\\n%s── Containers ──%s\\n\\n' "$BOLD" "$RESET"
  check_containers "$RUNTIME" "$PROJECT"
fi

# ── Deployed services ────────────────────────────────────────────────────────
if wants services; then
  printf '\\n%s── Services ──%s\\n\\n' "$BOLD" "$RESET"
  probe_tcp  'virtual-accelerator: Channel Access on 5064' localhost 5064
fi

# ── Web tier ─────────────────────────────────────────────────────────────────
# The landing page is nginx's own file, served before anything asks
# the caller for a credential. A terminal is the application, which
# answers an uncredentialed GET / with a 401 — so it is probed at
# /health, the route its auth gate lets through.
if wants web; then
  printf '\\n%s── Web terminal ──%s\\n\\n' "$BOLD" "$RESET"
  probe_http 'landing page'               http://localhost:10000/
  probe_http 'terminal (alice)'           http://localhost:10100/health
  probe_http 'terminal (bob)'             http://localhost:10101/health
  probe_http 'terminal (carol)'           http://localhost:10102/health
  probe_http 'terminal (channel-finder)'  http://localhost:10197/health
  probe_http 'terminal (knowledge)'       http://localhost:10198/health
  probe_http 'terminal (logbook)'         http://localhost:10199/health
fi

# ── Event dispatch ───────────────────────────────────────────────────────────
if wants dispatch; then
  printf '\\n%s── Event dispatch ──%s\\n\\n' "$BOLD" "$RESET"
  probe_http 'dispatcher health' http://localhost:10010/health
fi

if [ "$FLAGGED" -eq 0 ]; then
  printf '\\n%sNothing flagged.%s\\n\\n' "$DIM" "$RESET"
elif [ "$STRICT" -eq 1 ]; then
  printf '\\n%s%s flagged. Exit 1: --strict.%s\\n\\n' "$RED" "$FLAGGED" "$RESET"
  exit 1
else
  printf '\\n%s%s flagged. Advisory: the deploy did not fail on it.%s\\n\\n' \\
    "$DIM" "$FLAGGED" "$RESET"
fi
exit 0
"""


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE zone — facility and web trees
# ─────────────────────────────────────────────────────────────────────────────
# Hand-authored and deliberately small. The packaged bundle a
# real `init` copies here is ~2 MB across ~60 files; a per-test tmp_path
# materialization wants the *shape* — every path the profile and the build
# reference — not the volume. Each file below is valid content of its real kind.

BENCHMARK_QUERIES_JSON = """\
[
  {
    "user_query": "What is the stored beam current?",
    "targeted_pv": ["SR:DIAG:DCCT:01:CURRENT:RB"]
  },
  {
    "user_query": "Show me the horizontal position of the first two BPMs",
    "targeted_pv": ["SR:DIAG:BPM:01:POSITION:X", "SR:DIAG:BPM:02:POSITION:X"]
  }
]
"""

FK_INDEX_MD = """\
---
okf_version: "0.1"
---

# Subdirectories

* [subsystems](/subsystems/) - Contains 1 entry: Vacuum System (VAC).
* [procedures](/procedures/) - Contains 1 entry: Vacuum Recovery.
"""

FK_SUBSYSTEMS_INDEX_MD = """\
---
okf_version: "0.1"
---

# Subsystems

* [vacuum](vacuum.md) - Vacuum System (VAC)
"""

FK_VACUUM_MD = """\
---
okf_version: "0.1"
title: Vacuum System (VAC)
abbreviation: VAC
---

# Vacuum System (VAC)

The vacuum system holds the storage ring at ultra-high vacuum so the stored
beam is not scattered out by residual gas.

## What it is made of

Ion pumps distributed around the ring do the continuous pumping; cold-cathode
gauges report pressure. Both are exposed as channels under `SR:VAC:`.

## Normal readings

Ring pressure sits near 1e-9 mbar with beam stored. A gauge above 1e-8 mbar is
worth investigating; above 1e-7 mbar the interlock trips the beam.
"""

FK_PROCEDURES_INDEX_MD = """\
---
okf_version: "0.1"
---

# Procedures

* [vacuum-recovery](vacuum-recovery.md) - Vacuum Recovery
"""

FK_VACUUM_RECOVERY_MD = """\
---
okf_version: "0.1"
title: Vacuum Recovery
---

# Vacuum Recovery

Restores ring pressure after a vent or a pressure excursion.

## Steps

1. Confirm the affected sector from the gauge readings under `SR:VAC:GAUGE:`.
2. Verify the sector valves either side of it are closed.
3. Watch the sector's pressure fall; it should drop an order of magnitude an
   hour once the pumps are running.
4. Open the valves only once the sector is within one order of magnitude of
   its neighbours.

## Safety

Never open a sector valve against a pressure differential. The interlock will
refuse, and forcing it risks the whole ring's vacuum.
"""

#: The facility's records, cut to the one channel the profile names: the
#: virtual accelerator's ``probe_channel`` must be a channel of the facility
#: file the build assembles from them.
FACILITY_PLACES_YAML = """\
- id: SR
  level: machine
  description: Storage ring
"""

FACILITY_DEVICES_YAML = """\
- id: SR/GAUGESR01
  class: Gauge
  names:
  - GAUGESR01
  place: SR
"""

FACILITY_CHANNELS_YAML = """\
- id: SR:VAC:GAUGE:SR01:PRESSURE:RB
  'on':
    device: SR/GAUGESR01
  signal: vacuum_readback
  unit: Pa
  names:
  - StorageRing_VacGauge_SR01_Pressure_Readback
  description: Storage ring vacuum gauge SR01 pressure readback
"""

# ─────────────────────────────────────────────────────────────────────────────
# The exemplar, assembled
# ─────────────────────────────────────────────────────────────────────────────

#: Source-zone files present in every exemplar, as repo-relative posix path ->
#: text. The CI pipeline pair is not here — it is conditional on the profile
#: carrying deploy coordinates; see :data:`CI_PIPELINE_FILES`.
BASE_SOURCE_FILES: Mapping[str, str] = {
    ".gitignore": GITIGNORE,
    ".env.example": ENV_EXAMPLE,
    ".env.shared": ENV_SHARED,
    "README.md": README_MD,
    "ops/ci-extra.yml": CI_EXTRA_YML,
    "triggers.yml": TRIGGERS_YML,
    "tiers/readonly.yml": TIER_READONLY_YML,
    "tiers/readwrite.yml": TIER_READWRITE_YML,
    "tiers/admin.yml": TIER_ADMIN_YML,
    "tiers/logbook.yml": SHARED_LOGBOOK_YML,
    "tiers/knowledge.yml": SHARED_KNOWLEDGE_YML,
    "tiers/channel-finder.yml": SHARED_CHANNEL_FINDER_YML,
    # One context slot per person on the roster. A shared login is not a
    # person: its card has no per-user context, so it gets no slot.
    "agent/context/alice/.gitkeep": "",
    "agent/context/bob/.gitkeep": "",
    "agent/context/carol/.gitkeep": "",
    "facility/benchmarks/channel_finder/tree_queries.json": BENCHMARK_QUERIES_JSON,
    "facility/records/places.yaml": FACILITY_PLACES_YAML,
    "facility/records/devices.yaml": FACILITY_DEVICES_YAML,
    "facility/records/channels.yaml": FACILITY_CHANNELS_YAML,
    "facility/simulation/scenarios/demo-history.yaml": "{}\n",
    "facility/simulation/scenarios/rf-thermal.yaml": "{}\n",
    "facility/knowledge/index.md": FK_INDEX_MD,
    "facility/knowledge/subsystems/index.md": FK_SUBSYSTEMS_INDEX_MD,
    "facility/knowledge/subsystems/vacuum.md": FK_VACUUM_MD,
    "facility/knowledge/procedures/index.md": FK_PROCEDURES_INDEX_MD,
    "facility/knowledge/procedures/vacuum-recovery.md": FK_VACUUM_RECOVERY_MD,
}

#: The scaffolded CI pipeline. Emitted only where the profile names deploy
#: coordinates — there is nothing to render a pipeline from otherwise.
CI_PIPELINE_FILES: Mapping[str, str] = {
    ".gitlab-ci.yml": GITLAB_CI_YML,
    "ops/scripts/verify.sh": VERIFY_SH,
}

_PRESET_HASH_SENTINEL = re.compile(r"@PRESET_HASH:((?:tiers/)?[a-z0-9-]+)@")
_VERSION_SENTINEL = "@OSPREY_VERSION@"
_PROVIDERS_HASH_SENTINEL = "@PROVIDERS_HASH@"
_IMAGE_SOURCE_MARKER = "@WEB_TERMINALS_IMAGE_SOURCE@"
_DEPLOY_BLOCK_MARKER = "@DEPLOY_BLOCK@"


def _osprey_version() -> str:
    """The installed OSPREY version, as the emitters stamp it."""
    from osprey import __version__

    return __version__


def _presets_root() -> Path:
    """The preset directory in force: the package's, or one a test patched in.

    The key the cached values below are filed under, so a test that points the
    presets at its own directory gets that directory's values, never the
    package's (or the reverse).

    The key is the directory's path, not its content: a test that patches in a
    directory of its own and then edits a preset in it after the exemplar was
    first materialized must call :func:`clear_exemplar_caches` before asking
    again, or it is served the values from before its edit. No caller does
    that today (each patching test either never materializes the exemplar or
    does so in another test), which is why the path is enough.
    """
    from osprey.cli import build_profile_presets

    return build_profile_presets._presets_dir()


def clear_exemplar_caches() -> None:
    """Forget every cached preset hash and exemplar source zone.

    For a test that edits a patched presets directory in place after the
    exemplar was materialized from it (see :func:`_presets_root`).
    """
    _preset_hash_in.cache_clear()
    _exemplar_source_files_in.cache_clear()


def _preset_hash(preset_name: str) -> str:
    """Content hash of a bundled preset, or the emitters' unavailable marker.

    A login is named kind-qualified (``tiers/readonly``, ``tiers/logbook``):
    the stem alone does not say which folder of the package it comes from.
    """
    return _preset_hash_in(preset_name, _presets_root())


@functools.cache
def _preset_hash_in(preset_name: str, _presets_dir_key: Path) -> str:
    """:func:`_preset_hash` once per preset and preset directory: the package
    files it hashes do not change during a run."""
    from osprey.cli.build_profile_merge import compute_preset_hash

    return compute_preset_hash(preset_name) or "(unavailable)"


def _providers_hash() -> str:
    """Content hash of the packaged provider catalog, as init stamps it."""
    from osprey.profiles.providers import packaged_catalog_path

    return _providers_hash_of(packaged_catalog_path())


@functools.cache
def _providers_hash_of(catalog: Path) -> str:
    """:func:`_providers_hash` once per catalog path: the packaged catalog does
    not change during a run, and hashing it parses the whole catalog."""
    from osprey.profiles.providers import compute_providers_hash

    return compute_providers_hash(catalog)


def packaged_providers_yml() -> str:
    """The packaged ``providers.yml``, which ``osprey init`` copies verbatim.

    Read rather than frozen, for the same reason the hashes are sentinels: the
    package owns this file's content, so a frozen copy would prove only that
    someone remembered to update two places. What the byte comparison is for is
    that init copies the catalog through unchanged, and that is what reading it
    here asserts.
    """
    from osprey.profiles.providers import packaged_catalog_path

    return packaged_catalog_path().read_text(encoding="utf-8")


#: Where the exemplar's screen library sits, repo-relative.
CANOPY_LIBRARY_RELPATH = "web/canopy/library"


def packaged_canopy_library() -> Path:
    """The demo screen library inside the installed package.

    Read rather than frozen, as :func:`packaged_providers_yml` reads the
    catalog: the package owns the screens and their write-binding report, so
    the exemplar carries exactly what ``osprey init --preset demo``
    puts into a deployment's ``web/``.
    """
    bundle = importlib.resources.files("osprey.templates.apps.demo")
    return Path(str(bundle)) / "web" / "canopy" / "library"


def copy_canopy_library(root: Path) -> Path:
    """Copy the packaged screen library into ``root`` as bytes.

    Files land 0644 and directories 0755 whatever the installed tree's modes
    are, so the library is the same in every checkout and its write-binding
    report stays fresh. Kept out of :func:`exemplar_source_files` because the
    library holds images: that mapping is the exemplar's text.
    """
    source = packaged_canopy_library()
    target = root / CANOPY_LIBRARY_RELPATH
    for path in sorted(source.rglob("*")):
        dest = target / path.relative_to(source)
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
            dest.chmod(0o644)
    for path in [target.parent.parent, target.parent, target, *target.rglob("*")]:
        if path.is_dir():
            path.chmod(0o755)
    return target


def expand_sentinels(text: str) -> str:
    """Resolve the version, preset-hash and providers-hash sentinels in ``text``.

    The values the real emission stamps at materialization time. Resolving them
    here rather than freezing them keeps a byte-comparison against a live
    ``osprey init`` honest across version bumps, preset edits and additions to
    the provider catalog.
    """
    # Each value is computed only for a text that carries its sentinel.
    if _VERSION_SENTINEL in text:
        text = text.replace(_VERSION_SENTINEL, _osprey_version())
    if _PROVIDERS_HASH_SENTINEL in text:
        text = text.replace(_PROVIDERS_HASH_SENTINEL, _providers_hash())
    return _PRESET_HASH_SENTINEL.sub(lambda m: _preset_hash(m.group(1)), text)


def seeded_facility_rule(profile_text: str) -> str:
    """The facility rule as ``osprey init`` seeds it beside *profile_text*."""
    import tempfile

    from osprey.cli.build_persistence import ensure_profile_facility_rule

    agents = (yaml.safe_load(expand_sentinels(profile_text)) or {}).get("agents") or []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        ensure_profile_facility_rule(root, enabled_agents=agents)
        return (root / display_path("rules", "facility.md")).read_text(encoding="utf-8")


#: The name tests give the application they turn on: the shipped scaffold, as
#: ``osprey app new`` copies it.
LISTED_APP = "corrector-trim"


def add_scaffold_app(root: Path, name: str = LISTED_APP) -> None:
    """Run ``osprey app new NAME`` on the repo at *root*.

    The scaffold is copied into ``apps/NAME/`` and the profile lists it: the one
    way a repo made from a shipped preset gains an application.
    """
    from click.testing import CliRunner

    from osprey.cli.app_cmd import app

    result = CliRunner().invoke(app, ["new", name, "--repo", str(root)])
    assert result.exit_code == 0, result.output


def lay_preset_applications(preset: str, root: Path) -> None:
    """Copy what *preset* lists under ``root/apps/``, as ``osprey init`` lays it beside a profile.

    For a test that writes the emitted profile itself: the emitter lists the
    application and copies nothing, and a listing with no directory is refused.
    """
    from osprey.cli.build_profile_presets import _presets_dir, preset_apps

    for name in preset_apps(preset):
        shutil.copytree(
            _presets_dir() / "apps" / name,
            root / "apps" / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.py[co]"),
        )


#: The entry of ``profile.yml`` that lists the application the preset carries.
PRESET_APPS_ENTRY = "apps:\n  panel-builder: {}\n"


def exemplar_source_files(*, with_ci: bool = False, with_apps: bool = False) -> dict[str, str]:
    """The exemplar's source zone as repo-relative posix path -> final text.

    Sentinels are expanded, so this is byte-for-byte what
    :func:`build_exemplar_repo` writes — the mapping a byte-comparison against
    ``osprey init`` reads from.

    Args:
        with_ci: Fill in the deploy coordinates and emit the CI pipeline they
            are rendered from. The default False is the init-reproducible
            shape — a bare ``osprey init --preset demo`` has no
            coordinates to render a pipeline from, so it emits neither.
        with_apps: Keep the application the preset lists: its entry in
            ``profile.yml`` and its directory under ``apps/``, which is what
            ``osprey init --preset demo`` writes. The default False is the
            exemplar: the same deployment with that entry deleted, the base a
            test adds its own application to.
    """
    # A fresh mapping every call: callers edit what they are handed.
    return dict(_exemplar_source_files_in(with_ci, with_apps, _presets_root()))


@functools.cache
def _exemplar_source_files_in(
    with_ci: bool, with_apps: bool, _presets_dir_key: Path
) -> Mapping[str, str]:
    """:func:`exemplar_source_files` once per shape and preset directory.

    Everything it reads is this module's constants and installed package
    files, none of which change during a run; materializing it re-parses the
    provider catalog and every preset it hashes, so it is computed once.
    """
    files = {
        path: expand_sentinels(text)
        for path, text in _exemplar_source_texts(with_ci=with_ci).items()
    }
    files.update(saved_preset_copy(files))
    if with_apps:
        files.update(preset_application_files(EXEMPLAR_PRESET))
    else:
        assert files["profile.yml"].count(PRESET_APPS_ENTRY) == 1
        files["profile.yml"] = files["profile.yml"].replace(PRESET_APPS_ENTRY, "")
    return files


def preset_application_files(preset: str) -> dict[str, str]:
    """The applications *preset* lists, as ``osprey init`` copies them: ``apps/<name>/...`` -> text.

    Read from the package rather than frozen, as ``providers.yml`` is: it is
    whatever application tree the installed preset ships.
    """
    from osprey.cli.build_profile_presets import _presets_dir, preset_apps

    files: dict[str, str] = {}
    for name in preset_apps(preset):
        bundled = _presets_dir() / "apps" / name
        for path in sorted(bundled.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                relative = path.relative_to(bundled).as_posix()
                files[f"apps/{name}/{relative}"] = path.read_text(encoding="utf-8")
    return files


def saved_preset_copy(files: dict[str, str]) -> dict[str, str]:
    """The saved copy ``osprey init`` writes under ``.osprey/preset-base/`` for *files*.

    Computed from the package, for the reason ``providers.yml`` is read rather
    than frozen: it is what the installed presets produce for this repo.
    """
    from osprey.cli.build_profile_updates import covered_files, saved_copy_texts

    nowhere = Path("/nonexistent-exemplar-root")
    return saved_copy_texts(nowhere, covered_files(nowhere, texts=files))


def _exemplar_source_texts(*, with_ci: bool = False) -> dict[str, str]:
    """The exemplar's source zone with its sentinels still in place.

    The texts :func:`exemplar_source_files` expands. A patch over one of them
    stays applicable across version bumps and preset edits, because a sentinel
    line reads the same whatever value it stands for.
    """
    if with_ci:
        deploy_block = DEPLOY_BLOCK_ACTIVE
        # image_source has exactly one home. With a deploy block that home is
        # the deploy block, and a second copy under `config:` is rejected.
        profile = PROFILE_YML.replace(_IMAGE_SOURCE_MARKER + "\n", "")
    else:
        deploy_block = DEPLOY_BLOCK_COMMENTED
        profile = PROFILE_YML.replace(_IMAGE_SOURCE_MARKER, WEB_TERMINALS_IMAGE_SOURCE_LINE)

    files = dict(BASE_SOURCE_FILES)
    files["profile.yml"] = profile.replace(_DEPLOY_BLOCK_MARKER + "\n", deploy_block)
    # The provider catalog init writes beside the profile, read from the
    # package rather than frozen for the reason `triggers.yml` is: the
    # package owns the content, and a copy here would prove only that
    # someone remembered to update two places.
    files["providers.yml"] = packaged_providers_yml()
    # The facility description `osprey init` seeds for a profile selecting the
    # facility rule, rendered from the package for the same reason.
    files[display_path("rules", "facility.md")] = seeded_facility_rule(files["profile.yml"])
    if with_ci:
        files.update(CI_PIPELINE_FILES)
    return files


@contextlib.contextmanager
def preserved_environ():
    """Confine a repo's ``.env`` to the code run inside this block.

    Loading a project config exports its ``.env`` into ``os.environ``
    (``ConfigBuilder`` → ``load_dotenv(override=True)``) — correct for the real
    CLI, where the process exits afterwards, but an in-process build in a test
    shares its process with every test after it. A leaked seeded token then
    changes later tests' behavior: the service-token mint treats a var already
    present in the process env as operator-provided and writes no ``.env`` at
    all. Wrap every in-process ``osprey build`` (or config load) of a repo that
    carries a ``.env`` in this guard.
    """
    with patch.dict(os.environ):
        yield


def build_exemplar_repo(
    dest: Path,
    *,
    with_ci: bool = False,
    seed_env: bool = False,
    git: bool = False,
) -> Path:
    """Materialize the gold-standard four-zone deployment repo at ``dest``.

    ``dest`` is created if absent; it is the repo root. The exemplar's own
    identity (``name: Als Exemplar``, ``project_name: als-exemplar``) is written
    verbatim whatever the directory is called — two checkouts of one deployment
    at two paths is a real situation the lifecycle verbs have to tell apart,
    and this is how a test stages it. Every host-visible name derives from
    ``project_name``, so a checkout under another folder name is the SAME
    deployment unless the test overrides that key.

    Args:
        dest: Directory to materialize into.
        with_ci: See :func:`exemplar_source_files`.
        seed_env: Also write the SECRETS zone — a ``.env`` with fake but
            well-formed values. Off by default: a freshly emitted repo has no
            ``.env`` until an operator seeds one.
        git: Run ``git init`` and commit the source zone, as ``osprey init``
            does. Off by default because most tests do not need it and it
            costs a subprocess.

    Returns:
        The repo root (``dest``, resolved).
    """
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)

    for rel, text in exemplar_source_files(with_ci=with_ci).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if rel in EXECUTABLE_FILES:
            path.chmod(0o755)

    copy_canopy_library(root)

    # STATE zone: present and empty. Git-ignored, so no .gitkeep — a marker
    # file there would be ignored too, and would be the one thing a `reset`
    # wipe has to work around.
    for rel in STATE_DIRS:
        (root / rel).mkdir(parents=True, exist_ok=True)

    if seed_env:
        env_path = root / ".env"
        env_path.write_text(ENV_SEEDED, encoding="utf-8")
        env_path.chmod(0o600)

    if git:
        _git_init(root)

    return root.resolve()


def _git_init(root: Path) -> None:
    """``git init`` plus one commit of the source zone, as ``init`` does.

    Hermetic on purpose: the developer's global and system git config are
    routed to /dev/null and identity comes from the environment, so a machine
    with commit signing, a template directory, or a global ``core.excludesFile``
    configured cannot change what this fixture produces. Signing in particular
    would either prompt or fail the commit outright in CI.
    """
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "OSPREY",
        "GIT_AUTHOR_EMAIL": "osprey@example.org",
        "GIT_COMMITTER_NAME": "OSPREY",
        "GIT_COMMITTER_EMAIL": "osprey@example.org",
    }

    def run(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=root,
            env=env,
            check=True,
            capture_output=True,
            timeout=60,
        )

    run("init", "--quiet", "--initial-branch", "main")
    run("add", "--all")
    run("commit", "--quiet", "-m", "Initial deployment")


@pytest.fixture
def lifecycle_repo_factory(tmp_path: Path) -> Callable[..., Path]:
    """Materialize exemplar repos on demand, anywhere under ``tmp_path``.

    Called with no argument it makes ``tmp_path/als-exemplar``; pass a path for
    a second checkout, a nested repo, or a differently-named deployment.
    """

    def factory(dest: Path | str | None = None, **kwargs: object) -> Path:
        target = Path(dest) if dest is not None else tmp_path / EXEMPLAR_DIRNAME
        return build_exemplar_repo(target, **kwargs)  # type: ignore[arg-type]

    return factory


@pytest.fixture
def lifecycle_repo(lifecycle_repo_factory: Callable[..., Path]) -> Path:
    """The exemplar deployment repo at ``tmp_path/als-exemplar``, no ``.env``."""
    return lifecycle_repo_factory()
