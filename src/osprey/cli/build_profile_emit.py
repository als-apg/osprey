"""Standalone profile emission for ``osprey init``.

Materializes a bundled preset into a fully explicit, self-contained
``profile.yml`` — no ``extends:`` — so a facility profile shows every knob
it configures and never depends on upstream preset content at build time.

Content and comments are produced by two cooperating passes:

1. **Content** comes from the exact pipeline the render path uses
   (:func:`~osprey.cli.build_profile_presets._load_preset_raw` +
   :func:`~osprey.cli.build_profile_merge._resolve_extends` +
   :func:`~osprey.cli.build_profile_resolve.apply_cli_edits`), so the emitted
   profile resolves to byte-identical semantics as building from the preset
   directly (with the same ``--set`` edits).
2. **Comments** come from ruamel.yaml round-trip documents of the preset
   file(s) — the whole ``extends`` chain, root first, overlaid child-over-base
   so each layer contributes the comments for the keys it introduces. The
   commented document is then synced to the resolved content: keys absent from
   the resolved dict (``extends``, ``exclude``, excluded entries) are dropped,
   and differing values are replaced in place, which keeps the preset's
   comment attached to the key whose value changed.
"""

from __future__ import annotations

import copy
import io
import re
from collections.abc import Mapping
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML, CommentedMap, CommentedSeq
from ruamel.yaml.error import CommentMark
from ruamel.yaml.tokens import CommentToken

from osprey import __version__, repo_layout
from osprey.build.modes import VALID_CHANNEL_FINDER_MODES
from osprey.port_layout import CA_DEFAULT_PORT, PVA_DEFAULT_PORT, is_layout_port_field
from osprey.profiles.providers import compute_providers_hash, packaged_catalog_path
from osprey.utils.workspace import LAYER_DIR_KINDS, TIERS_DIRNAME
from osprey_connectors.errors import BuildProfileError

from .build_profile_archiver import COMPRESSORS, WAVEFORM_OVERSIZE_MODES, VAArchiverConfig
from .build_profile_load import _PROFILE_SCHEMA_MIN_OSPREY
from .build_profile_merge import _deep_merge, _resolve_extends, compute_preset_hash
from .build_profile_presets import (
    PRESET_APPS_KEY,
    PRESET_ONLY_KEYS,
    _load_preset_raw,
    preset_apps,
)
from .build_profile_resolve import apply_cli_edits
from .build_profile_schema import VALID_DISPATCH_TRANSPORTS, VALID_NETWORK_MODES, DispatchConfig
from .profile_conventions import BUILD_OUTPUT_DIR, PROFILE_TRIGGERS_FILENAME

# Every BuildProfile field belongs to exactly one of the three sets below. The
# sets differ in *synthesis* policy, not in whether a carried value survives —
# a value the resolved profile carries is always emitted, whatever its set.
#
# Classifying a new field is a necessary condition plus a judgement, not a
# lookup:
#   - a `None` loader default FORCES COMMENTED — writing the key would emit
#     `null`, and "commenting beats null noise";
#   - a concrete default (bool/list/dict/str) PERMITS EXPLICIT but does not
#     require it. The opt-in facility blocks (mcp_servers,
#     artifact_server) default to `{}` and still stay COMMENTED, because an
#     empty block teaches nothing while a commented example teaches the shape;
#   - build mechanics are never synthesized at all, whatever their default.

# Written in every emitted profile. Members absent from the resolved dict are
# synthesized from the loader default (see _EXPLICIT_DEFAULTS) under a rationale
# comment, so a facility never has to guess whether an unset knob is off or
# merely undocumented.
_EXPLICIT_KEYS: frozenset[str] = frozenset(
    {
        "name",  # identifies the deployment; the emitter always sets it
        "project_name",  # names the deployment on the host; init proposes it
        "deploy_services",  # self-contained vs attached project
        "config",  # config.yml overrides: the facility's main dial
        "services",  # container services the profile declares
        "env",  # environment variables the deployment requires
        "panel_presets",  # named web-terminal layouts
        "hooks",  # the five artifact-selection lists below are the agent's
        "skills",  # capability surface — silence about them would hide what
        # the deployment can actually do
        "agents",
        "output_styles",
        "web_panels",
        "requires_osprey_version",  # schema stamp; see _PROFILE_SCHEMA_MIN_OSPREY
        "provenance",  # source preset + its hash; see _PROVENANCE_COMMENT
    }
)

# Opt-in blocks: active when the resolved profile carries a value, a commented
# documented template when it does not — never absent. Each member needs an
# entry in _COMMENTED_TEMPLATES (guard-tested).
_COMMENTED_TEMPLATE_KEYS: frozenset[str] = frozenset(
    {
        "provider",  # every bundled preset sets this one, so it emits active
        "model",  # the bundled presets carry it as a commented example
        "channel_finder_mode",
        "default_panel",
        "deploy",  # CI/registry/host coordinates, filled in per facility
        "mcp_servers",  # facility tool servers
        "artifact_server",  # gallery extension types + host/port
        "dispatch",  # the seven optional feature blocks
        "bluesky",
        "virtual_accelerator",
        "va_archiver",
        "agent_record",
        "watchdogs",
        "bluesky_web",
        "optimizer",
        "optimizer_web",
        "change_proposals",
        "nextcloud_bridge",
        "gchat_bridge",
        "teams_bridge",
        "slack_bridge",
        "apps",  # the deployment's applications, one entry per apps/<name>/
    }
)

# Keys a login file spells and a deployment's profile.yml never does: never
# synthesized and never offered as a template. A carried value is not stripped
# (see above), so an emitter can write one; the build then refuses that
# profile.yml (`_refuse_root_lists`), naming the login file as the key's home.
_LOGIN_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "lists",  # own | add: how a login's lists relate to the deployment's
    }
)

# How the build runs, not what gets deployed. FR4 calls these keys "absent",
# which means absent from what the emitter ADDS: never synthesized (a facility
# should not inherit build plumbing it did not ask for) and never offered as a
# commented template. It does NOT mean stripped when carried: a build mechanic
# the resolved profile carries is emitted as it resolved.
_BUILD_MECHANICS_KEYS: frozenset[str] = frozenset(
    {
        "osprey_install",
        "python_env",
        "environment",  # interpreter + packages: the built Python env
        "dependencies",
        "lifecycle",  # pre/post-build steps
        "machine",  # a mounted machine repository: the repo's own layout, never a preset's
    }
)

# Loader defaults for EXPLICIT members, used when the resolved profile lacks
# one. `name`, `project_name`, `requires_osprey_version` and `provenance` are
# always set by the emitter, so they need no fallback.
_EXPLICIT_DEFAULTS: dict[str, Any] = {
    "deploy_services": True,
    "config": {},
    "services": {},
    "env": {},
    "panel_presets": {},
    "hooks": [],
    "skills": [],
    "agents": [],
    "output_styles": [],
    "web_panels": [],
}

# Why a synthesized key is present at all — written above it so the emitted
# profile explains its own completeness rather than looking padded.
_SYNTHESIS_RATIONALE: dict[str, str] = {
    "deploy_services": "true builds its own services stack; false attaches to another project's.",
    "config": "config.yml overrides, as dotted keys. Empty means template defaults stand.",
    "services": "Services this profile declares. Injected ones are added at build time.",
    "env": "Environment variables the deployment needs (required:/pinned:/defaults:).",
    "panel_presets": "Named web-terminal layouts, as label -> tiles of panel-id tabs.",
    "hooks": "Safety and lifecycle hooks installed into .claude/.",
    "skills": "Skills installed into .claude/skills/.",
    "agents": "Subagents installed into .claude/agents/.",
    "output_styles": "Output styles installed into .claude/output-styles/.",
    "web_panels": "Panels offered by the web terminal.",
}

# An active opt-in block is written whole: every key the block builds with that
# the profile leaves unstated is written at its dataclass default, with the
# one-fact end-of-line comment below. The keys are the block's fields that
# carry a concrete, non-empty default. A port the build derives from the port
# base (its field made by layout_port_field), a key whose default is None
# (`host`, `freshness_channel`, `tier`: derived or off), an empty default
# (`env`, `channel_strip_prefix`) and a required key are never written. A stated value is never touched, and an
# absent block gets nothing.
_BLOCK_KEY_NOTES: dict[str, tuple[type, dict[str, str]]] = {
    "dispatch": (
        DispatchConfig,
        {
            "worker_count": "dispatch workers the build deploys",
            "workspace_mode": "isolated: each run gets its own workspace; shared: one for all",
            "max_concurrent_runs": "runs a worker executes at once",
            "max_queue_depth": "queued runs held before new ones are refused",
            "worker_port_stride": "port gap between workers, host network only",
            "transport": " | ".join(VALID_DISPATCH_TRANSPORTS),
            "timeout_sec": "wall-clock ceiling on one run",
            "inactivity_sec": "seconds a run may produce nothing before it is cut off",
            "max_turns": "agent turns one run may take",
            "network": " | ".join(VALID_NETWORK_MODES),
        },
    ),
    "va_archiver": (
        VAArchiverConfig,
        {
            "retention_days": "how far back the archive reaches",
            "hot_span_hours": "how much of it is kept at the dense sample rate",
            "hot_cadence_sec": "seconds between samples inside the hot span",
            "tail_cadence_sec": "and outside it (a whole multiple of the above)",
            "recorder_cadence_sec": "how often the recorder samples the machine",
            "recorder_tail_cadence_sec": "how often a recorded sample is kept for the full span",
            "recorder_poll_sec": "how often the recorder re-reads config.yml",
            "waveform_max_elements": "largest waveform archived as it is, in elements",
            "waveform_oversize": "a larger one: " + " | ".join(WAVEFORM_OVERSIZE_MODES),
            "waveform_reduce_images": "true: an image is reduced whatever its size",
            "database": "database holding the history",
            "collection": "collection the samples go to",
            "compression": " | ".join(COMPRESSORS),
            "memory": "the store container's memory limit",
            "username": "user the agent connects as",
            "auth_database": "database that user authenticates against",
            "password_env": "variable naming that user's password",
            "timeout_sec": "seconds the agent waits to reach the store",
        },
    ),
}


def _written_defaults(cls: type) -> dict[str, Any]:
    """The keys of an active block written at their default, with that default."""
    return {
        f.name: f.default
        for f in fields(cls)
        if f.default is not MISSING
        and f.default is not None
        and f.default != ""
        and not is_layout_port_field(f)
    }


def _block_default(block: str, key: str) -> Any:
    """The value ``block.key`` builds with when the profile leaves it unstated."""
    cls, _ = _BLOCK_KEY_NOTES[block]
    return next(f.default for f in fields(cls) if f.name == key)


def _example_line(key: str, value: object, note: str | None = None) -> str:
    """One commented example line, its note aligned with the others in the block."""
    line = f"#   {key}: {value}"
    # A line that fills the column still keeps a space before its note.
    return f"{line:<31} # {note}" if note else line


# The `va_archiver:` example a profile without the block carries. Each value
# the block builds with when unstated is read from VAArchiverConfig; the port
# is derived and `host` is site-specific, so both stay placeholders.
_VA_ARCHIVER_EXAMPLE = "\n".join(
    [
        "# va_archiver:",
        _example_line(
            "retention_days", VAArchiverConfig.retention_days, "how far back history reaches"
        ),
        _example_line(
            "hot_span_hours",
            VAArchiverConfig.hot_span_hours,
            "recent window kept at the dense cadence",
        ),
        _example_line(
            "hot_cadence_sec", VAArchiverConfig.hot_cadence_sec, "seconds between samples inside it"
        ),
        _example_line(
            "tail_cadence_sec",
            VAArchiverConfig.tail_cadence_sec,
            "...and outside it (a multiple of the above)",
        ),
        _example_line(
            "recorder_cadence_sec",
            VAArchiverConfig.recorder_cadence_sec,
            "how often the live machine is sampled",
        ),
        _example_line("recorder_tail_cadence_sec", VAArchiverConfig.recorder_tail_cadence_sec),
        _example_line(
            "recorder_poll_sec",
            VAArchiverConfig.recorder_poll_sec,
            "how often the recorder re-reads config.yml",
        ),
        _example_line(
            "waveform_max_elements",
            VAArchiverConfig.waveform_max_elements,
            "largest waveform archived as it is, in elements",
        ),
        _example_line(
            "waveform_oversize",
            VAArchiverConfig.waveform_oversize,
            "a larger one: " + " | ".join(WAVEFORM_OVERSIZE_MODES),
        ),
        _example_line(
            "waveform_reduced_elements",
            VAArchiverConfig.waveform_max_elements,
            "most elements a downsampled one is stored with",
        ),
        _example_line(
            "waveform_reduced_cadence_sec",
            VAArchiverConfig.tail_cadence_sec,
            "seconds between its archived traces",
        ),
        _example_line(
            "waveform_reduce_images",
            "true",
            "store every image so, whatever its size",
        ),
        _example_line("port_host", "<host port>"),
        _example_line("database", VAArchiverConfig.database),
        _example_line("collection", VAArchiverConfig.collection),
        _example_line("compression", VAArchiverConfig.compression, " | ".join(COMPRESSORS)),
        _example_line("memory", VAArchiverConfig.memory, "the store container's memory limit"),
        _example_line("username", VAArchiverConfig.username),
        _example_line("auth_database", VAArchiverConfig.auth_database),
        _example_line("password_env", VAArchiverConfig.password_env),
        _example_line("timeout_sec", VAArchiverConfig.timeout_sec),
        _example_line("host", "archive.example.org", "only for an attached project"),
    ]
)


# The run budgets as commented example lines, for the dispatch template a
# profile without a `dispatch:` block carries.
_DISPATCH_LIMIT_EXAMPLE = "\n".join(
    f"#   {key}: {_block_default('dispatch', key)}  # {_BLOCK_KEY_NOTES['dispatch'][1][key]}"
    for key in ("timeout_sec", "inactivity_sec", "max_turns")
)


# Two keys need more than a one-line rationale: their shape is not obvious from
# the empty default the emitter writes, and guessing it wrong is a build error
# rather than a quiet no-op. Each entry replaces that key's rationale line with
# a block written above the key. Every line is already '#'-prefixed (like
# _PROVENANCE_COMMENT below), so an annotated key's value is left exactly as the
# profile resolved it.
_ANNOTATIONS: dict[str, tuple[str, ...]] = {
    "web_panels": (
        "# Tabs the web workspace offers beside the terminal. To turn on a panel",
        "# the framework already ships, uncomment one listed under this key.",
        "# A panel of your own is a list entry plus its address under `config:`:",
        "#",
        "#   web_panels:",
        "#     - elog",
        "#",
        "# and, under `config:`, web.panels.elog.url alongside web.panels.elog.label,",
        "# web.panels.elog.path and — optional — web.panels.elog.health_endpoint.",
    ),
    "env": (
        "# Environment variables the deployment needs. Replace `env: {}` with any",
        "# of `required` (the variable must be set somewhere), `pinned` (this",
        "# repo's own env chain owns it outright, and nowhere else) and `defaults`",
        "# (name to value):",
        "#",
        "#   env:",
        "#     required: [DISPATCH_WORKER_TOKEN]",
        "#     pinned: [ARIEL_DB_PASSWORD]",
        "#     defaults:",
        '#       OSPREY_FACILITY_NAME: "Example Facility"',
        "#",
        "# If `env:` already has children, add yours under it.",
    ),
}

# Always written beside `name:`, the field it is easiest to mistake it for: one
# is a display label, the other the name every container, volume and image of
# the deployment is derived from on the host.
_PROJECT_NAME_COMMENT = (
    "# Names the compose project, volumes, images, login renders; not the folder."
)

# The stamp is always written, so it carries its explanation rather than a
# synthesis rationale: it is a floor for readers, not a preset choice.
_REQUIRES_VERSION_COMMENT = (
    "# Minimum OSPREY release that understands this profile's keys. Builds below it abort."
)

# Same rationale as the version stamp: always written, so it explains itself.
# Emitted as a key rather than left to the header comment because a later build
# reads it — the header says the same thing for people.
_PROVENANCE_COMMENT = [
    "# What this profile was materialized from. Emitted, not hand-written: a",
    "# build mentions it when the preset has changed since the repo last took",
    "# it. This profile is the source of truth: edit it freely.",
    "# `providers_hash` is the same record for providers.yml beside this file;",
    "# `osprey init --revalidate` applies what the presets changed since.",
]

# Round-trip mode preserves comments, key order, and quoting style (same
# conventions as osprey.utils.config_writer).
_yaml = YAML(typ="rt")
_yaml.preserve_quotes = True
_yaml.width = 4096
# Match the bundled presets' list style (`  - item` under the key).
_yaml.indent(mapping=2, sequence=4, offset=2)


# Appended when the resolved profile has no ``mcp_servers:`` section — the
# facility's own tool servers, which bundled presets never carry.
_MCP_SERVERS_APPENDIX: tuple[str, str] = (
    """\
# --- Facility MCP servers ----------------------------------------------------
# Your own MCP servers, injected into the build's .mcp.json next to the
# framework ones. An entry is either stdio (command/args/env) or remote (url,
# or just port to derive http://localhost:<port>/mcp). transport defaults to
# "http"; "sse" is the legacy event-stream wire and needs an explicit url.
# Tool names under permissions are bare — `allow` runs them unprompted, `ask`
# prompts the operator on every call.
# A Python server's package lives at __SERVERS__/<package>/ beside this file;
# the build copies it to __BUILD__/_mcp_servers/<package>/ for `-m <package>`.""".replace(
        "__BUILD__", BUILD_OUTPUT_DIR
    ).replace("__SERVERS__", repo_layout.entry("mcp_servers").path),
    """\
# mcp_servers:
#   my_server:
#     command: "{current_python_env}"
#     args: [-m, my_server]
#     env:
#       OSPREY_CONFIG: "{project_root}/__BUILD__/config.yml"
#       PYTHONPATH: "{project_root}/__BUILD__/_mcp_servers"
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
""".replace("__BUILD__", BUILD_OUTPUT_DIR),
)

# Appended when the resolved profile has no ``artifact_server:`` block.
_EXTENSION_TYPES_APPENDIX: tuple[str, str] = (
    """\
# --- Artifacts gallery: extension types -------------------------------------
# Facility artifact kinds, each conforming to one gallery base form (plots,
# trends, tables, documents, dashboards, images, data) and listed under it.
# A label may not repeat a base form's or another type's. The optional viewer
# is a .js/.mjs ES module under this profile's project/ directory, given
# relative to it. The block also accepts host/port/auto_launch overrides for
# the gallery server.""",
    """\
# artifact_server:
#   extension_types:
#     beam_scan:
#       label: Beam scan
#       base_form: plots
#       viewer: viewers/beam_scan.js
""",
)


#: The channel-finder paradigms this release accepts, rendered into the emitted
#: profile's comment for that key. Read from the constant rather than typed out,
#: for the same reason no comment below carries a port number: a literal here
#: would keep describing the release it was written in.
_CHANNEL_FINDER_MODE_LIST = ", ".join(VALID_CHANNEL_FINDER_MODES)


# One slot per opt-in block, keyed by FIELD name and written in
# _COMMENTED_TEMPLATE_ORDER, so every opt-in knob is visible and documented in
# every emitted profile rather than being discoverable only from the docs. A
# slot is a pair: the section header (the rule line and its prose) and the
# commented example, which starts at the `# <field>:` line. A block the
# profile does not carry is written as header plus example; one the emitter
# places itself is written as header plus the live block.
#
# NOTHING HERE SPELLS A HOST PORT. Every framework port is a slot of the
# deployment's own port block (`config: deployment.port_base` moves all of
# them at once), so a number written into a comment is wrong for every
# deployment that moved its base — the comments name the slot instead.
_COMMENTED_TEMPLATES: dict[str, tuple[str, str]] = {
    "provider": (
        """\
# --- LLM provider ------------------------------------------------------------
# Provider the deployment's agents talk to. The name must be an entry in
# providers.yml, the catalog beside this file; `osprey build` renders that whole
# file into api.providers, and a `config:` key under api.providers is refused.
#
# To reach a gateway the catalog does not list yet, add it there:
#
#   providers:
#     my-gateway:
#       api_key: ${MY_GATEWAY_API_KEY}
#       base_url: https://my-gateway.example.com/v1
#       # Optional — the gateway speaks Anthropic natively (e.g. a LiteLLM
#       # proxy in Anthropic mode), so the local translation proxy is skipped:
#       api_protocol: anthropic
#       # The model a deployment runs when `model:` names none, and the ids
#       # the gateway serves, spelled as it spells them:
#       default_model: claude-sonnet-5
#       models:
#         - claude-opus-5
#         - claude-sonnet-5
#         - claude-haiku-4-5
#
# then name it here. Its key goes in this repo's .env under the variable the
# entry's `api_key:` references.""",
        """\
# provider: anthropic
""",
    ),
    "model": (
        """\
# --- Default model -----------------------------------------------------------
# A model id the provider serves. Omitted: the provider's default_model.""",
        """\
# model: claude-sonnet-5
""",
    ),
    "channel_finder_mode": (
        f"""\
# --- Channel-finder paradigm -------------------------------------------------
# How the agent looks up the facility's channels. One of:
# {_CHANNEL_FINDER_MODE_LIST}.
# Most of them build a channel-finder index into the project from the facility;
# one reads the store named by services.graphdb instead and writes no database
# of its own. The channel-finder guide compares what each one costs and answers.""",
        """\
# channel_finder_mode: <paradigm>
""",
    ),
    "default_panel": (
        """\
# --- Default web-terminal panel ----------------------------------------------
# Panel id opened when the web terminal loads. Must be a built-in, an entry in
# the web_panels list above, or a custom panel backed by a web.panels.<id>.url
# config override.""",
        """\
# default_panel: artifacts
""",
    ),
    "dispatch": (
        """\
# --- Event dispatch ----------------------------------------------------------
# Runs the agent unattended against a trigger file (facility events in, agent
# runs out). triggers names that file: one beside this profile, or a bundled
# trigger set by name. worker_count sets parallelism; workspace_mode isolated
# gives each run its own copy of the project. timeout_sec, inactivity_sec and
# max_turns are the per-run budgets. The dashboard shows the facility name the
# build's identity records.""",
        f"""\
# dispatch:
#   triggers: {PROFILE_TRIGGERS_FILENAME}
#   worker_count: 1
#   workspace_mode: isolated
{_DISPATCH_LIMIT_EXAMPLE}
""",
    ),
    "bluesky": (
        """\
# --- Bluesky bridge -----------------------------------------------------
# Exposes Bluesky plans to the agent. tiled_enabled adds the data-access
# service; excluded_plans removes shipped plans from the catalog. The bridge
# and the Tiled catalog take the bluesky and tiled slots of this deployment's
# port block, so neither is a number you write here: move the whole block with
# `config: deployment.port_base`, or pin this one service outside it with a
# `port` key in this block.""",
        """\
# bluesky:
#   port: <host port>
#   tiled_enabled: false
#   excluded_plans: []
""",
    ),
    "virtual_accelerator": (
        """\
# --- Virtual accelerator -----------------------------------------------------
# Containerized soft-IOC serving simulated channels, so the deployment can be
# exercised without touching the machine. live_standin runs a second copy of it
# as the deployment's live target, so operators rehearse switching lanes before
# any of it reaches the machine; delete the key to go live for real, or to save
# the second container. Write `true` and the stand-in takes this deployment's
# own stand-in port, so two deployments on one host never collide over it; a
# number pins it somewhere specific instead. The first instance stays on the
# Channel Access port below and publishes its model surface on the pvAccess port
# below it; the port block moves neither, so a second deployment on this host
# sets both.""",
        f"""\
# virtual_accelerator:
#   port: {CA_DEFAULT_PORT}
#   pva_port: {PVA_DEFAULT_PORT}
#   live_standin: true
""",
    ),
    "agent_record": (
        """\
# --- Agent record ------------------------------------------------------------
# Every session fact the deployment's agents produce — prompts, answers,
# thinking, tool calls, decisions, runs — kept once, in one record, and read
# through one service. Every deployment has one; this block only changes
# where it is kept and who may read it. Leave it out for the defaults: the
# embedded backend, which keeps the record in the agent-record service itself
# with no store container, and 14 days of retention.
#
# The block is the deployment's, so a tier file may not spell it. The service
# takes the agent_record slot of this deployment's port block; a `port` key in
# this block pins it outside that block instead of moving the block with
# `config: deployment.port_base`.
#
# A named reader reads only the kinds it lists (every kind when `kinds` is
# left out), over at most `days_back` days (retention_days when left out).
# `oidc_subject` lets someone who is not on the roster open the history page
# under OIDC sign-on.""",
        """\
# agent_record:
#   backend: embedded           # embedded | clickhouse
#   retention_days: 14          # days an entry is kept after it arrives
#   memory: 1g                  # the agent-record container's memory limit
#   port: <host port>
#   readers:
#     - name: ops
#       kinds: [prompt, answer, decision]
#       days_back: 7
#       oidc_subject: <subject>
#   clickhouse:                 # read only with backend: clickhouse
#     image: clickhouse/clickhouse-server:26.8.18.2
#     memory: 2g
""",
    ),
    "watchdogs": (
        """\
# --- Watchdogs ---------------------------------------------------------------
# Independent judges of each prompt in a session. A watchdog reads the session
# and answers a verdict; it never acts on the machine. Declare any number, under
# any names, in any mix of engines. Each one's instructions live in
# __WATCHDOGS__/<name>/instructions.md, with optional __WATCHDOGS__/<name>/references/.
#
# A decision watchdog chooses among your options and flags when the flag options'
# summed probability reaches `threshold`; it needs at least one flag option and
# one non-flag option. An agent watchdog runs a read-only agent, and its `tools`
# may not reach a write tool. An enabled watchdog needs `turn-state` under `hooks:`.
#
# The block is the deployment's, so a tier file may not spell it.""".replace(
            "__WATCHDOGS__", repo_layout.entry("watchdogs").path
        ),
        """\
# watchdogs:
#   <decision-name>:
#     engine: decision
#     enabled: false            # stays off until you turn it on
#     threshold: 0.5            # between 0 and 1, exclusive
#     options:
#       - {id: risky, text: <what a flagged prompt looks like>, flag: true}
#       - {id: routine, text: <what an ordinary prompt looks like>, flag: false}
#   <agent-name>:
#     engine: agent
#     enabled: false
#     tools: [<read-only tool>]
#     model: null               # null takes the deployment's default model
#     timeout_s: 90
#     max_cost_usd: 0.25
""",
    ),
    "va_archiver": (
        """\
# --- Stored archive ----------------------------------------------------------
# Where a simulated deployment keeps its history: a MongoDB store the build
# seeds with a deterministic base series, a recorder samples the running
# machine into, and the mongodb_archiver connector reads back. Declaring it
# makes history stored data rather than values synthesized at read time.
#
# Every knob below travels into the rendered config.yml, so retention and
# cadence are profile edits rather than code changes. The connector's own
# connection keys are DERIVED from this block — do not also write
# archiver.mongodb_archiver.* under `config:`, which would be the same fact
# twice. Selecting the archiver stays a separate decision: set
# `archiver.type: mongodb_archiver` in `config:` to read from this store.
#
# The password is never written here: `osprey up` mints it into the
# deployment's .env under the name password_env gives. The store takes the
# mongo slot of this deployment's port block; a `port_host` key in this block
# pins it outside that block instead of moving the block with
# `config: deployment.port_base`.
#
# An attached project (deploy_services: false) deploys no store of its own and
# must set `host` to the machine whose archive it reads.""",
        f"""\
{_VA_ARCHIVER_EXAMPLE}
""",
    ),
    "bluesky_web": (
        """\
# --- Bluesky web panels ------------------------------------------------------
# Scan-monitoring panels for the web terminal (requires the bluesky block). The
# sidecar takes the bluesky_web slot of this deployment's port block; a `port`
# key in this block pins it outside that block.""",
        """\
# bluesky_web:
#   port: <host port>
""",
    ),
    "optimizer": (
        """\
# --- Optimizer ---------------------------------------------------------------
# Tunes machine variables against an objective with Bayesian optimization. The
# service takes the optimizer slot of this deployment's port block and keeps
# its jobs in a Redis sidecar. `targets` lists the control targets it may
# drive (va, standin); the live machine is not allowed yet. Environment files
# (YAML) in `environments_dir` are mounted read-only into the service.""",
        """\
# optimizer:
#   targets: [va]
#   environments_dir: optimizer/environments
""",
    ),
    "optimizer_web": (
        """\
# --- Optimizer web panel -----------------------------------------------------
# The OPTIMIZER tab for the web terminal (requires the optimizer block): where
# a person reviews and starts the run an agent drafted. The sidecar takes the
# optimizer_web slot of this deployment's port block; a `port` key in this
# block pins it outside that block.""",
        """\
# optimizer_web:
#   port: <host port>
""",
    ),
    "change_proposals": (
        """\
# --- Settings pull requests --------------------------------------------------
# Lets the admin turn accepted settings changes into one pull request on the
# deployment's repository. The forge and its token are named in .env
# (CHANGE_PROPOSALS_FORGE, CHANGE_PROPOSALS_FORGE_URL, CHANGE_PROPOSALS_PROJECT,
# CHANGE_PROPOSALS_TOKEN) and reach this service's container only. The service
# takes the change_proposals slot of this deployment's port block; a `port`
# key in this block pins it outside that block.""",
        """\
# change_proposals: {}
""",
    ),
    "nextcloud_bridge": (
        """\
# --- Nextcloud bridge --------------------------------------------------------
# Answers questions asked from a Nextcloud Talk room. The trigger name must
# match one declared in the dispatch triggers file.""",
        """\
# nextcloud_bridge:
#   trigger: nextcloud-question
#   mentions: true               # false posts the agent's @mentions as plain text
""",
    ),
    "gchat_bridge": (
        """\
# --- Google Chat bridge ------------------------------------------------------
# Answers questions asked from a Google Chat space or direct message. The
# trigger name must match one declared in the dispatch triggers file.
#
# The Google credentials and destinations are runtime env, not profile keys:
# declare GCHAT_SA_KEY, GCHAT_SUBSCRIPTION and GCHAT_APP_ID under `env.required`
# (plus GCS_BUCKET / GCS_PROJECT to deliver plots and files as links).""",
        """\
# gchat_bridge:
#   trigger: gchat-question
#   mentions: true               # false posts the agent's @mentions as plain text
#   progress_card: true          # false leaves the "on it" reply a single line
""",
    ),
    "teams_bridge": (
        """\
# --- Microsoft Teams bridge --------------------------------------------------
# Answers questions asked from a Microsoft Teams channel or chat. The trigger
# name must match one declared in the dispatch triggers file.
#
# The Azure credentials and destinations are runtime env, not profile keys:
# declare TEAMS_APP_ID, TEAMS_APP_SECRET, TEAMS_TENANT_ID,
# TEAMS_SERVICEBUS_CONNECTION_STRING and TEAMS_SERVICEBUS_QUEUE under
# `env.required` (plus TEAMS_CLOUD for a non-public Azure cloud, and
# TEAMS_FILES_DRIVE_ID / TEAMS_FILES_FOLDER to share files).""",
        """\
# teams_bridge:
#   trigger: teams-question
#   mentions: true               # false posts the agent's @mentions as plain text
""",
    ),
    "slack_bridge": (
        """\
# --- Slack bridge ------------------------------------------------------------
# Answers questions asked from a Slack channel, thread or direct message. The
# trigger name must match one declared in the dispatch triggers file.
#
# The Slack credentials are runtime env, not profile keys: declare
# SLACK_BOT_TOKEN (the xoxb- bot token) and SLACK_APP_TOKEN (the xapp- Socket
# Mode app token) under `env.required`.""",
        """\
# slack_bridge:
#   trigger: slack-question
#   mentions: true               # false posts the agent's @mentions as plain text
""",
    ),
    "deploy": (
        """\
# --- Deployment coordinates --------------------------------------------------
# Where this deployment is built, pushed, and run. Needed only once it leaves
# the laptop; `osprey scaffold ci` renders the pipeline from it.
#
# Credentials are named here, never written here: declare each variable under
# `env.required` and put its value in the deploy host's .env.""",
        """\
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
""",
    ),
    "apps": (
        """\
# --- Applications ------------------------------------------------------------
# The applications this deployment runs, one entry per apps/<name>/ directory
# holding its app.yml. Listing one turns it on; to turn it off, remove the
# entry. Its tool server is added by the build, so no tool-server key goes here,
# and its writes follow each login's control_system.writes tier.""",
        """\
# apps:
#   corrector-trim:
#     config:                    # free-form; handed to the application as a file
#       step: 0.5
#     services:
#       corrector-trim:          # a container key from its app.yml
#         network: host          # bridge | host
#         env: [TRIM_LOG_LEVEL]  # host variables passed through
#
#     shown: [host, tier:admin, alice]  # who sees it: host, tier:<t>,
#                                       # user:<id>, roster or a card name
#
# With no `shown` line an application is shown on the host and on each login
# whose `lists:` is `add`. A login file (tiers/<name>.yml) carries no `apps:`.
""",
    ),
    # The two long-form blocks above this module's helpers, registered here so
    # the partition has a single template table to guard.
    "mcp_servers": _MCP_SERVERS_APPENDIX,
    "artifact_server": _EXTENSION_TYPES_APPENDIX,
}


def _commented_template(field: str) -> str:
    """The commented slot for *field*: its header, a lone ``#``, its example."""
    header, example = _COMMENTED_TEMPLATES[field]
    return f"\n{header}\n#\n{example}"


# Slot order for the opt-in blocks, so two emissions of the same preset
# are byte-identical and diffs between presets stay readable. Deployment-shaping
# keys first, facility extension points next, optional services last.
_COMMENTED_TEMPLATE_ORDER: tuple[str, ...] = (
    "provider",
    "model",
    "channel_finder_mode",
    "default_panel",
    "deploy",
    "mcp_servers",
    "artifact_server",
    "dispatch",
    "bluesky",
    "virtual_accelerator",
    "va_archiver",
    "agent_record",
    "watchdogs",
    "bluesky_web",
    "optimizer",
    "optimizer_web",
    "change_proposals",
    "nextcloud_bridge",
    "gchat_bridge",
    "teams_bridge",
    "slack_bridge",
    "apps",
)

# The five artifact-selection lists, in profile spelling. Each gets a generated
# "available but not selected" menu of commented entries at emit time, so the
# emitted file shows the whole opt-in surface the same way the commented
# templates above show the whole opt-in block surface.
_ARTIFACT_LIST_KEYS: tuple[str, ...] = (
    "hooks",
    "skills",
    "agents",
    "output_styles",
    "web_panels",
)
_MENU_HEADER = "# Available — uncomment to enable:"


def _first_sentence(text: str) -> str:
    """First sentence of a catalog description, for a one-line menu comment."""
    head, sep, _rest = text.partition(". ")
    return f"{head}." if sep else head


def artifact_menu_catalog() -> dict[str, list[tuple[str, str]]]:
    """Selectable artifact names with one-line descriptions, per profile list key.

    Names come from the same sources the profile validator trusts — the
    artifact library for the .claude kinds a list selects, the web-panel registry for
    panels — so this menu can never disagree with what a profile may name.
    Universal panels (always served), hook helpers (shipped with the hooks
    that need them) and skills an always-on pointer ships are excluded: they
    are not opt-ins.
    """
    from osprey.agent_runner.build_artifacts import BuildArtifactCatalog
    from osprey.cli.templates.artifact_library import _TYPE_TO_SUBDIR, list_artifacts
    from osprey.profiles.web_panels import BUILTIN_PANELS, SIDECAR_PANELS, UNIVERSAL_PANELS
    from osprey.registry.web import FRAMEWORK_WEB_SERVERS

    catalog = BuildArtifactCatalog.default()
    shipped = {name for row in catalog.all_artifacts() for name in row.requires}
    menu: dict[str, list[tuple[str, str]]] = {}
    for artifact_type, subdir in _TYPE_TO_SUBDIR.items():
        if artifact_type == "rules":
            # No list selects a rule: each is placed by what the login enables.
            continue
        entries: list[tuple[str, str]] = []
        for name in list_artifacts(artifact_type):
            if f"{subdir}/{name}" in shipped:
                continue
            artifact = catalog.get(f"{subdir}/{name}")
            entries.append((name, _first_sentence(artifact.description) if artifact else ""))
        menu[artifact_type] = entries
    labels = {d.panel_id: d.name for d in FRAMEWORK_WEB_SERVERS.values()}
    labels |= {panel_id: entry.name for panel_id, entry in SIDECAR_PANELS.items()}
    menu["web_panels"] = [
        (panel, labels.get(panel, "")) for panel in sorted(BUILTIN_PANELS - UNIVERSAL_PANELS)
    ]
    return menu


def _insert_artifact_menus(text: str) -> str:
    """Append "available but not selected" commented entries to each artifact list.

    Text-level like the commented-template append: the dumped document is
    scanned for the five top-level list keys, each block runs until the first
    non-indented line, and unselected artifacts are offered as comments at the
    block's end. A name already present in the block — active or mentioned in
    a hand-written comment — is skipped, so curated preset commentary wins.
    """
    menu = artifact_menu_catalog()
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        out.append(line)
        index += 1
        key = next((k for k in _ARTIFACT_LIST_KEYS if line.startswith(f"{k}:")), None)
        if key is None:
            continue
        block: list[str] = [line]
        while index < len(lines) and lines[index][:1] in (" ", "\t"):
            block.append(lines[index])
            out.append(lines[index])
            index += 1
        block_text = "".join(block)
        offers = [
            (name, description)
            for name, description in menu.get(key, [])
            if not re.search(rf"\b{re.escape(name)}\b", block_text)
        ]
        if offers:
            out.append(f"  {_MENU_HEADER}\n")
            for name, description in offers:
                suffix = f"  # {description}" if description else ""
                out.append(f"  # - {name}{suffix}\n")
    return "".join(out)


def _config_segments(config: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Split each dotted ``config`` key into its path segments.

    Non-string keys (a YAML ``on:`` parsed as a bool, say) address no path and
    are left out, so they can never be read as anyone's prefix.
    """
    return {key: tuple(key.split(".")) for key in config if isinstance(key, str)}


def _collapse_config_prefixes(config: dict[str, Any]) -> dict[str, Any]:
    """Fold every ``config`` key that addresses a subtree of another one into it.

    ``config_update_fields`` applies dotted keys in iteration order, each one
    setting its addressed path verbatim. Two keys where one path-prefixes the
    other therefore have an order-dependent result: reordering
    ``modules.web_terminals:`` (a whole subtree, ``enabled: true``) and
    ``modules.web_terminals.enabled: false`` flips the deployment's web tier
    back on. An emitted profile is meant to be edited, so it must not carry a
    pair whose meaning depends on where the user leaves the lines.

    Prefixing is by SEGMENT, not by string: ``modules.web`` does not address
    anything inside ``modules.web_terminals``. The deeper key wins — its value
    is set at its path inside the shallower key's mapping — which is what
    applying the two in file order does today, and stays true however the
    emitted file is later reordered.

    Raises:
        BuildProfileError: if the shallower key's value (or an intermediate
            node under it) is not a mapping, so it cannot carry the deeper
            key's nested override. Applying such a pair is the ``TypeError``
            ``config_update_fields`` raises mid-build, reported here instead.
    """
    segments = _config_segments(config)
    # Shallowest ancestor per key: a chain a < b < c collapses wholly into a,
    # so c's override is placed relative to a rather than to the b that is
    # itself about to disappear.
    roots: dict[str, str] = {}
    for key, path in segments.items():
        chain = [
            other
            for other, segs in segments.items()
            if len(segs) < len(path) and path[: len(segs)] == segs
        ]
        if chain:
            roots[key] = min(chain, key=lambda other: len(segments[other]))
    if not roots:
        return dict(config)

    result = {key: copy.deepcopy(value) for key, value in config.items() if key not in roots}
    # Shallowest first, so a deeper key's override lands after the shallower
    # ones it refines however the file happened to order them.
    for key in sorted(roots, key=lambda k: len(segments[k])):
        root = roots[key]
        node = result[root]
        # The path the override has to travel through, named as it goes so a
        # non-mapping on the way can be reported as the key a reader sees.
        blocking = root
        for part in segments[key][len(segments[root]) : -1]:
            if not isinstance(node, dict):
                break
            node.setdefault(part, {})
            blocking = f"{blocking}.{part}"
            node = node[part]
        if not isinstance(node, dict):
            raise BuildProfileError(
                f"config: {key!r} sets a value inside {blocking!r}, but {blocking!r} holds a "
                f"{type(node).__name__}, not a mapping — a scalar cannot carry a nested "
                f"override. Drop one of the two keys, or give the shallower one a mapping value."
            )
        node[segments[key][-1]] = copy.deepcopy(config[key])
    return result


# The ``config:`` subtree the multi-user web-terminal stack lives under.
_WEB_TERMINALS_PATH: tuple[str, ...] = ("modules", "web_terminals")


def _merge_subtree(into: dict[str, Any], value: Mapping[str, Any]) -> None:
    """Deep-merge ``value`` into ``into`` in place; ``value`` wins on conflict."""
    for key, item in value.items():
        current = into.get(key)
        if isinstance(current, dict) and isinstance(item, Mapping):
            _merge_subtree(current, item)
        else:
            into[key] = copy.deepcopy(item)


def effective_config_subtree(
    config: Mapping[str, Any], subtree_path: tuple[str, ...]
) -> dict[str, Any]:
    """The single subtree a ``config:`` block sets at ``subtree_path``.

    ORDER IS THE WHOLE POINT, and it is fixed here so no caller can get it
    wrong. A ``config:`` block is a flat bag of dotted keys applied verbatim in
    iteration order, and two keys may address the same path at different
    depths — a whole subtree beside a single leaf under it — where reading
    either key alone answers wrong. So:

    1. :func:`_collapse_config_prefixes` runs FIRST, folding every
       prefix-related pair deeper-key-wins — over only the keys on this
       path (the path itself, its ancestors, keys under it), so a conflict
       between keys elsewhere in the block cannot refuse a reader that never
       asked about them;
    2. then every key that still addresses this path — the path itself, a key
       under it, or an ancestor carrying it nested inside its value — is folded
       into one subtree, shallowest first so the deeper key again wins.

    Returns a plain dict (empty when the config addresses nothing here); the
    caller owns it and may mutate it freely.
    """
    depth = len(subtree_path)
    on_path = {
        key: config[key]
        for key, path in _config_segments(config).items()
        if path[:depth] == subtree_path or subtree_path[: len(path)] == path
    }
    collapsed = _collapse_config_prefixes(on_path)
    segments = _config_segments(collapsed)
    subtree: dict[str, Any] = {}
    for key in sorted(segments, key=lambda k: len(segments[k])):
        path = segments[key]
        value = collapsed[key]
        if path == subtree_path:
            if isinstance(value, Mapping):
                _merge_subtree(subtree, value)
        elif path[:depth] == subtree_path:
            # A key addressing INSIDE the subtree, e.g.
            # `modules.web_terminals.renders.ops.build_profile`.
            node = subtree
            for part in path[depth:-1]:
                child = node.get(part)
                if not isinstance(child, dict):
                    child = {}
                    node[part] = child
                node = child
            node[path[-1]] = copy.deepcopy(value)
        elif subtree_path[: len(path)] == path:
            # An ancestor key (`modules:`) carrying the subtree nested inside
            # its own value. Bundled presets never spell it this way — they
            # warn against it, since a nested `modules:` wholesale-replaces the
            # rendered subtree — but a facility's own profile may, and a
            # predicate that missed it would silently read no subtree.
            probe: Any = value
            for part in subtree_path[len(path) :]:
                probe = probe.get(part) if isinstance(probe, Mapping) else None
            if isinstance(probe, Mapping):
                _merge_subtree(subtree, probe)
    return subtree


def effective_web_terminals(config: Mapping[str, Any]) -> dict[str, Any]:
    """The single ``modules.web_terminals`` subtree a ``config:`` block sets.

    The bundled tier presets inherit their parent's whole
    ``modules.web_terminals:`` subtree (``enabled: true``, catalog and all)
    while switching the module off with a separate
    ``modules.web_terminals.enabled: false`` — the pair whose folding order
    :func:`effective_config_subtree` exists to fix.
    """
    return effective_config_subtree(config, _WEB_TERMINALS_PATH)


def emits_layer_profiles(config: Mapping[str, Any]) -> bool:
    """Whether ``config`` stands up a web-terminal stack with renders of its own.

    True exactly when the effective ``modules.web_terminals`` subtree (see
    :func:`effective_web_terminals`) is enabled AND carries a non-empty
    ``renders`` projection — which only a rendered ``build/config.yml`` does:
    the build writes it, a profile never spells it, and the retired
    render catalog is dropped when a profile is read. False for a login
    render, which disables the module: a render never carries
    renders-of-a-render.
    """
    web_terminals = effective_web_terminals(config)
    renders = web_terminals.get("renders")
    return bool(web_terminals.get("enabled")) and isinstance(renders, Mapping) and bool(renders)


def _to_plain(value: Any) -> Any:
    """Recursively convert ruamel container types to plain dict/list.

    Scalars are left as-is: ruamel scalar wrappers subclass their plain
    counterparts, so equality against plain values holds.
    """
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    return value


def _comment_block(text: str) -> list[str]:
    """Split raw comment text into lines, dropping the blank ones at each edge.

    ruamel's comment tokens carry the newlines that separated the block from
    its neighbors; those blanks are layout, not content, and re-emitting them
    would compound a blank line per round trip.
    """
    lines = text.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _tokens_to_lines(tokens: list[Any] | None) -> list[str]:
    """Flatten comment tokens to raw text lines, trimming edge blank lines."""
    if not tokens:
        return []
    return _comment_block("".join(tok.value for tok in tokens if tok is not None))


def _entry_texts(entry: list[Any]) -> tuple[str | None, list[str]]:
    """Split a ruamel ca entry into (eol comment, trailing block lines).

    ruamel packs the end-of-line comment on a key's own line *and* every
    comment line up to the next key into one token (index 2 of the entry).
    The first line is the key's eol comment; the rest visually belongs to the
    NEXT key in the file.
    """
    tok = entry[2]
    if tok is None:
        return None, []
    first, _, rest = tok.value.partition("\n")
    eol = first.strip() if first.strip().startswith("#") else None
    return eol, _comment_block(rest)


def _extract_visual(
    cm: CommentedMap, parent_entry: list[Any] | None = None
) -> tuple[dict[Any, list[str]], dict[Any, str]]:
    """Map each key of ``cm`` to the comments that visually belong to it.

    Returns ``(pre, eol)``: ``pre[key]`` is the comment block ABOVE the key's
    line (stored by ruamel on the predecessor key — or, for a nested map's
    first key, on the parent's ca entry), ``eol[key]`` the comment on the
    key's own line.
    """
    pre: dict[Any, list[str]] = {}
    eol: dict[Any, str] = {}
    keys = list(cm.keys())
    if keys and parent_entry is not None and parent_entry[3]:
        lines = _tokens_to_lines(parent_entry[3])
        if lines:
            pre[keys[0]] = lines
    for idx, key in enumerate(keys):
        entry = cm.ca.items.get(key)
        if entry is None:
            continue
        own_pre = _tokens_to_lines(entry[1])
        if own_pre:
            pre[key] = pre.get(key, []) + own_pre
        eol_text, trailing = _entry_texts(entry)
        if eol_text:
            eol[key] = eol_text
        if trailing and idx + 1 < len(keys):
            pre[keys[idx + 1]] = trailing
    return pre, eol


def _set_pre_comment(cm: CommentedMap, key: Any, lines: list[str], indent: int) -> None:
    """Attach comment ``lines`` above ``key``, indented to the key's depth."""
    tokens = [CommentToken(line.strip() + "\n", CommentMark(indent), None) for line in lines]
    entry = cm.ca.items.setdefault(key, [None, None, None, None])
    entry[1] = (entry[1] or []) + tokens


def _deepest_leaf(cm: Any, key: Any) -> tuple[Any, Any]:
    """Return the collection and key whose ca entry holds ``key``'s trailing block.

    ruamel stores a trailing comment on the last node actually rendered under
    ``key``: the deepest last key or item when ``key``'s value is a block
    mapping or a block list.
    """
    container, leaf_key = cm, key
    while True:
        value = container[leaf_key]
        if (
            not isinstance(value, (CommentedMap, CommentedSeq))
            or not len(value)
            or value.fa.flow_style()
        ):
            return container, leaf_key
        container = value
        leaf_key = list(value.keys())[-1] if isinstance(value, CommentedMap) else len(value) - 1


def _trailing_slot(container: Any) -> int:
    """Where a ca entry of *container* keeps the token a trailing block is part of."""
    return 2 if isinstance(container, CommentedMap) else 0


def _take_trailing(cm: Any, key: Any) -> str | None:
    """Detach and return the comment block ``key`` holds for its successor.

    ruamel packs a key's own end-of-line comment and every comment line up to
    the next key into one token, so the block that visually introduces the NEXT
    key lives on this one. Returns ``None`` when there is no such block.
    """
    container, leaf_key = _deepest_leaf(cm, key)
    entry = container.ca.items.get(leaf_key)
    slot = _trailing_slot(container)
    if not entry or entry[slot] is None:
        return None
    # `entry` is ruamel's untyped ca list, so pin the token text to `str`
    # before splitting it — the three parts are what this returns.
    first, sep, rest = str(entry[slot].value).partition("\n")
    if not sep or not rest.strip():
        return None
    entry[slot].value = first + "\n"
    return rest


def _append_trailing(cm: Any, key: Any, block: str) -> None:
    """Render ``block`` after ``key``, keeping any block ``key`` already holds."""
    container, leaf_key = _deepest_leaf(cm, key)
    entry = container.ca.items.setdefault(leaf_key, [None, None, None, None])
    slot = _trailing_slot(container)
    if entry[slot] is None:
        entry[slot] = CommentToken("\n" + block, CommentMark(0), None)
    else:
        entry[slot].value += block


def _drop_key_and_pre_comment(cm: Any, key: Any) -> str | None:
    """Delete ``key`` from ``cm`` together with the comment block above it.

    :func:`_sync_to_resolved` deletes a key the resolved profile does not carry
    but deliberately KEEPS the block above it, because for a preset-authored
    key that block is usually a section header introducing what follows. For a
    key the emitted profile must not document at all — a key the preset consumes
    on its own behalf — the block is the key's own explanation and has to go
    with it, or the emitted file explains a key it does not contain.

    The block the key holds for its SUCCESSOR still survives: moved onto the
    predecessor exactly as the sync would have moved it, or, when the key was
    the first, put above the key that is first now.

    Args:
        cm: The mapping or list to edit, in place.
        key: The key, or the list index, to remove. A no-op when it is absent.

    Returns:
        The successor's block when ``key`` was the only one, so nothing in
        ``cm`` can hold it: it introduces whatever follows ``cm``, and only the
        caller can reach that. ``None`` otherwise.
    """
    keys = list(cm.keys()) if isinstance(cm, CommentedMap) else list(range(len(cm)))
    if key not in keys:
        return None
    index = keys.index(key)
    successor_block = _take_trailing(cm, key)
    if index > 0:
        predecessor = keys[index - 1]
        # Whatever the predecessor holds IS this key's introduction, so it is
        # taken and discarded before the successor's block is put back.
        _take_trailing(cm, predecessor)
        if successor_block is not None:
            _append_trailing(cm, predecessor, successor_block)
            successor_block = None
    else:
        # The first key's introduction is the collection's own leading comment.
        # Only the block directly above the key goes: what a blank line sets
        # apart (a file header) is not about this key.
        above = cm.ca.comment[1] if cm.ca.comment else None
        while above and not str(above[-1].value).endswith("\n\n"):
            above.pop()
    del cm[key]
    if isinstance(cm, CommentedMap):
        cm.ca.items.pop(key, None)
    if successor_block is None or not len(cm):
        return successor_block
    lines = [line for line in successor_block.splitlines() if line.strip()]
    indent = len(lines[0]) - len(lines[0].lstrip())
    if not cm.ca.comment:
        cm.ca.comment = [None, []]
    cm.ca.comment[1].extend(
        CommentToken(line.strip() + "\n", CommentMark(indent), None) for line in lines
    )
    return None


def _relocate_trailing(cm: CommentedMap, old_last_key: Any, new_last_key: Any) -> None:
    """Move ``old_last_key``'s trailing comment block behind ``new_last_key``.

    A section-header comment for the NEXT sibling section is stored by ruamel
    as the trailing block of a map's last key. Appending new keys to the map
    would render them AFTER that header, visually placing them in the wrong
    section — so the trailing block moves to the appended final key.
    """
    block = _take_trailing(cm, old_last_key)
    if block is not None:
        _append_trailing(cm, new_last_key, block)


def _merge_commented(
    base: CommentedMap,
    child: CommentedMap,
    child_parent_entry: list[Any] | None = None,
    indent: int = 0,
) -> None:
    """Overlay ``child`` onto ``base`` in place, carrying comments.

    Keys already in ``base`` keep the base file's comments (their values are
    replaced); keys new in ``child`` bring along the comments that visually
    belong to them in the child file (block above + eol), re-anchored to the
    key itself so later deletions of neighboring keys cannot orphan them.
    List semantics deliberately do not mirror the render path's union-dedup —
    :func:`_sync_to_resolved` enforces content afterwards; this pass only
    decides which file's comments win.
    """
    pre, eol = _extract_visual(child, child_parent_entry)
    base_keys = list(base.keys())
    old_last_key = base_keys[-1] if base_keys else None
    appended = False
    for key, child_val in child.items():
        base_val = base.get(key)
        if isinstance(base_val, CommentedMap) and isinstance(child_val, CommentedMap):
            _merge_commented(base_val, child_val, child.ca.items.get(key), indent + 2)
            continue
        is_new = key not in base
        base[key] = child_val
        if is_new:
            appended = True
            if key in pre:
                _set_pre_comment(base, key, pre[key], indent)
            if key in eol:
                base.yaml_add_eol_comment(eol[key], key)
    if appended and old_last_key is not None:
        new_last_key = list(base.keys())[-1]
        if new_last_key != old_last_key:
            _relocate_trailing(base, old_last_key, new_last_key)


def _sync_to_resolved(doc: CommentedMap, resolved: dict[str, Any]) -> None:
    """Make ``doc``'s content exactly match ``resolved``, keeping comments.

    Values that already compare equal are left untouched so their item-level
    comments survive; differing values are replaced (the key-level comment
    stays attached); keys absent from ``resolved`` are deleted together with
    their comments. A key appended to a map takes over the trailing block its
    old last key held, which introduces whatever follows the map, so the new
    key renders inside its own section.
    """
    for key in [k for k in doc if k not in resolved]:
        # The block a key holds introduces the key AFTER it (a collapsed
        # `config` entry is typically the last one in its section, holding the
        # next section's header), so it survives on the preceding key rather
        # than dying with this one.
        block = _take_trailing(doc, key)
        keys = list(doc.keys())
        index = keys.index(key)
        if block is not None and index > 0:
            _append_trailing(doc, keys[index - 1], block)
        del doc[key]
        doc.ca.items.pop(key, None)
    keys = list(doc.keys())
    old_last_key = keys[-1] if keys else None
    for key, value in resolved.items():
        current = doc.get(key)
        if isinstance(current, CommentedMap) and isinstance(value, dict):
            _sync_to_resolved(current, value)
        elif key not in doc or _to_plain(current) != _to_plain(value):
            doc[key] = value
    if old_last_key is not None:
        new_last_key = list(doc.keys())[-1]
        if new_last_key != old_last_key:
            _relocate_trailing(doc, old_last_key, new_last_key)


def _replace_header(text: str, header: str) -> str:
    """Swap the leading comment block of ``text`` for ``header``.

    The preset file's own header addresses preset readers ("copy this file
    ..."); the emitted profile gets a header describing what it is and how to
    rebuild from it.
    """
    lines = text.splitlines()
    body_start = 0
    while body_start < len(lines) and (
        lines[body_start].startswith("#") or not lines[body_start].strip()
    ):
        body_start += 1
    return header.rstrip("\n") + "\n\n" + "\n".join(lines[body_start:]).rstrip("\n") + "\n"


def _layer_header(
    own: bool, stem: str, title: str, profile_filename: str, host: str, preset_hash: str
) -> str:
    """The leading comment block of an emitted login file.

    The two shapes say different things about the host because they ARE
    different things: a login that adds to the host is a delta, while a
    ``lists: own`` login brings its own lists and borrows only the host's
    services, data, provider and config — and the host's model, unless it
    names its own.
    """
    if not own:
        lead = (
            f"# {title} — one access level of this deployment's agent\n"
            f"#\n"
            f"# A tier adds to {host} and never subtracts from it: the build lays this\n"
            f"# file over that one, picking up any edit you make there. Services, data and\n"
            f"# ports stay {host}'s. To see the combined result:\n"
        )
    else:
        lead = (
            f"# {title} — a narrow login of this deployment (`lists: own`)\n"
            f"#\n"
            f"# The lists below are its whole selection: nothing is inherited from\n"
            f"# {host}'s lists or subtracted from them, and {host}'s PreToolUse\n"
            f"# guards reach it whatever they say. Services, data and provider are\n"
            f"# {host}'s, and so is the model unless a top-level `model:` here names one\n"
            f"# the provider serves. Its config: keys are laid over {host}'s. To see the\n"
            f"# combined result:\n"
        )
    return (
        lead + f"#   osprey validate {profile_filename}\n"
        f"#\n"
        f"# Made from the bundled `{stem}` login. Everything it sets is written out\n"
        f"# below and is yours to edit. Nothing is hidden or inherited from the package.\n"
        f"#\n"
        f"#   emitted by OSPREY {__version__}\n"
        f"#   content hash: {preset_hash}"
    )


def emit_layer_delta_yaml(
    preset_name: str,
    profile_name: str,
    profile_filename: str,
    host_filename: str = "profile.yml",
) -> str:
    """Materialize one bundled login as the explicit file a repo holds.

    The same explicit emission ``profile.yml`` gets: everything the bundled
    file sets is written out, with its comments, under a header saying what
    the file is and a ``provenance:`` block naming what it was made from. No
    ``extends:`` and no pointer into the package — the materialized repo never
    carries one, so nothing a deployment runs is hidden in an installed file.

    The bundled logins are already written as the layer a repo holds, each key
    carrying its own explanatory comment, so the body is the bundled file's raw
    text, comments and all. Two things change: the leading comment block, which
    addresses package readers, is replaced by the header; and a login that adds
    to the deployment has its ``name:`` retitled after the deployment
    (``<profile> (<tier>)``), since it is one access level of that deployment's
    agent. A ``lists: own`` login keeps its own ``name:``: it is the title of
    the card it runs behind.

    Args:
        preset_name: The bundled layer, kind-qualified: ``tiers/<name>``.
        profile_name: The deployment's display name, which a tier is titled
            after.
        profile_filename: The path the header's validate hint names
            (``tiers/readonly.yml``).
        host_filename: The deployment's own profile file, which the header
            explains the file's relation to.

    Returns:
        The complete file text.

    Raises:
        BuildProfileError: If ``preset_name`` is not kind-qualified, names no
            bundled layer, or the bundled file declares ``extends`` — a layer
            materialized with a parent it does not carry would be neither the
            bundled definition nor explicit.
    """
    kind, _sep, stem = preset_name.partition("/")
    if kind not in LAYER_DIR_KINDS or not stem or "/" in stem:
        raise BuildProfileError(
            f"{preset_name!r} names no login: a layer is named '{TIERS_DIRNAME}/<name>'."
        )
    word = LAYER_DIR_KINDS[kind]
    raw, preset_path = _load_preset_raw(preset_name)
    if "extends" in raw:
        raise BuildProfileError(
            f"Bundled {word} {stem!r} declares extends, so it cannot be "
            f"materialized as an explicit file: a {word} is laid over "
            f"{host_filename} by its location, never by a parent it names."
        )
    preset_hash = compute_preset_hash(preset_name) or "(unavailable)"
    own = raw.get("lists") == "own"
    title = str(raw.get("name") or stem) if own else f"{profile_name} ({stem})"
    body: list[str] = []
    titled = False
    for line in preset_path.read_text(encoding="utf-8").splitlines():
        if not own and line.startswith("name:"):
            body.append(f"name: {title}")
            titled = True
        else:
            body.append(line)
    text = _replace_header(
        "\n".join(body),
        _layer_header(own, stem, title, profile_filename, host_filename, preset_hash),
    )
    if not own and not titled:
        text = text.rstrip("\n") + "\n\n" + f"name: {title}\n"

    provenance = (
        f"# What this file was materialized from. Emitted, not hand-written: `osprey\n"
        f"# validate` mentions it when the {word} has changed since the repo last\n"
        f"# took it. This file is the source of truth: edit it freely.\n"
        f"provenance:\n"
        f"  preset: {stem}\n"
        f"  preset_hash: {preset_hash}\n"
    )
    return text.rstrip("\n") + "\n\n" + provenance


# The zone map at the top of a materialized profile: what the repo holds, which
# parts of it are the operator's and which the build owns, and the loop between
# them. No box-drawing glyphs and <= 80 columns, so it survives any editor a
# facility opens config files in. Emitted only into the main profile.yml —
# login files share the mental model and repeating the picture in each
# per repo would just be noise.
_ZONE_MAP = """\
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
#   STATE    var/, the agent's memory and audit log. Not in git. Kept"""


def triggers_layer() -> dict[str, Any]:
    """A raw profile fragment repointing ``dispatch.triggers`` at the profile's own file.

    The materialized ``triggers.yml`` is what the build must read (FR-3), so the
    emitted key names it rather than the bundled trigger set it was copied from.
    Merged through the same channel as every other emitted value, so nothing
    here is a second path into the resolved content.
    """
    return {"dispatch": {"triggers": PROFILE_TRIGGERS_FILENAME}}


def materialized_profile_text(preset_name: str, *, project_name: str, profile_name: str) -> str:
    """The text of the profile ``osprey init`` writes for *preset_name* today.

    One layering for every reader of the reference: :func:`materialized_profile`
    parses it as data, and the revalidate fill parses it with its comments.

    Raises:
        BuildProfileError: When the preset is unknown or will not emit.
    """
    raw, anchor = _load_preset_raw(preset_name)
    resolved = _resolve_extends(dict(raw), anchor)
    layers: tuple[Mapping[str, Any], ...] = (
        (triggers_layer(),) if isinstance(resolved.get("dispatch"), Mapping) else ()
    )
    return emit_standalone_profile_yaml(
        preset_name, (), profile_name, project_name=project_name, extra_layers=layers
    )


def materialized_profile(
    preset_name: str, *, project_name: str, profile_name: str
) -> dict[str, Any]:
    """The profile ``osprey init`` writes for *preset_name* today, as data.

    What the saved copy records for ``profile.yml``, and what it is compared
    with (:mod:`~osprey.cli.build_profile_updates`): not the
    preset's raw layer, which no repo ever holds, but the document the emitter
    makes of it — ``extends`` resolved, defaults synthesized, ``config:``
    prefixes collapsed, ``dispatch.triggers`` repointed at the file the repo
    owns. Produced by the emitter itself, so a
    difference between this and the profile on disk is either an operator's
    edit or a change in the preset, never an artifact of how ``osprey init``
    spells things.

    Args:
        preset_name: Bundled preset, any CLI spelling.
        project_name: The profile's ``project_name:``, copied in so it never
            reads as a difference.
        profile_name: The profile's display ``name:``, copied in so it never
            reads as a difference.

    Returns:
        The emitted profile, parsed.

    Raises:
        BuildProfileError: When the preset is unknown or will not emit.
    """
    from .build_profile_document import _parse_profile_document

    text = materialized_profile_text(
        preset_name, project_name=project_name, profile_name=profile_name
    )
    # Parsed the way the profile on disk is, so the comparison downstream sees
    # exactly the keys a build would load from this text.
    document = _parse_profile_document(text, f"materialized preset {preset_name!r}")
    return document if isinstance(document, dict) else {}


def _with_preset_apps(document: dict[str, Any], preset_name: str) -> dict[str, Any]:
    """*document* with the applications *preset_name* lists, the one init writes."""
    listed = preset_apps(preset_name)
    return {**document, PRESET_APPS_KEY: listed} if listed else document


def init_applications(preset_name: str, set_pairs: tuple[str, ...]) -> list[str]:
    """The applications ``osprey init`` copies: what its emitted profile will list."""
    edited = apply_cli_edits(_with_preset_apps({}, preset_name), set_pairs)
    return sorted(edited.get(PRESET_APPS_KEY) or {})


def emit_standalone_profile_yaml(
    preset_name: str,
    set_pairs: tuple[str, ...],
    profile_name: str,
    extra_layers: tuple[Mapping[str, Any], ...] = (),
    include_flow_diagram: bool = False,
    *,
    project_name: str,
) -> str:
    """Render the standalone ``profile.yml`` text for ``osprey init``.

    Args:
        preset_name: Bundled preset to materialize (any CLI spelling).
        set_pairs: ``--set KEY=VALUE`` pairs — edits of the resolved document,
            each replacing the value at the key it names
            (:func:`~osprey.cli.build_profile_resolve.apply_cli_edits`).
        profile_name: Display name written to the profile's ``name:`` key.
        project_name: The deployment's name, written to ``project_name:``
            directly below ``name:``. The caller passes it compose-normalized.
        extra_layers: Raw profile fragments merged after the user's edits,
            through the :func:`_deep_merge` channel — so they win over the
            user's, and so nothing here is a second path into the resolved
            content. ``osprey init`` uses
            this to repoint keys at the files it is about to write: those
            values are derived from the resolved preset, so they cannot come
            from a file the caller passes.
        include_flow_diagram: Embed the four-zone map and the edit → build → up
            loop in the generated header. Set for the main ``profile.yml``
            only; render siblings keep the compact header.

    Returns:
        Complete ``profile.yml`` content: fully explicit (no ``extends:``),
        preset comments preserved, edits applied in place.
    """
    # Content authority — identical to the render path: preset raw, extends
    # resolution (which also applies any exclude: subtractions and consumes the
    # extends/exclude keys), then the command line's edits of the resolved
    # document — an edit replaces the value at the key it names, so a list the
    # operator states is the list the profile holds.
    raw, base_anchor = _load_preset_raw(preset_name)
    chain: list[Path] = []
    resolved = _resolve_extends(raw, base_anchor, chain)
    resolved = apply_cli_edits(_with_preset_apps(resolved, preset_name), set_pairs)
    for layer in extra_layers:
        resolved = _deep_merge(resolved, dict(layer))

    # An active opt-in block is written whole, so every key it builds with is
    # visible where a deployer edits it, at the value it builds with.
    block_filled: dict[str, list[str]] = {}
    for block, (cls, _) in _BLOCK_KEY_NOTES.items():
        value = resolved.get(block)
        if not isinstance(value, Mapping):
            continue
        missing = {
            key: default for key, default in _written_defaults(cls).items() if key not in value
        }
        if missing:
            resolved[block] = {**value, **missing}
            block_filled[block] = list(missing)
    resolved["name"] = profile_name
    resolved["project_name"] = project_name

    # The schema floor a *reader* of this profile needs — pinned, never the
    # running version, which would let the emitting release satisfy its own gate
    # while ignoring the keys it just wrote.
    resolved["requires_osprey_version"] = f">={_PROFILE_SCHEMA_MIN_OSPREY}"

    # Where this profile came from, as data rather than as a comment a later
    # build would have to parse (FR-6). The generated header says the same thing
    # in prose for people; both are written here from the same two values, so
    # they cannot disagree.
    normalized = base_anchor.stem
    preset_hash = compute_preset_hash(preset_name) or "(unavailable)"
    # The catalog stamp is the same kind of fact about a second file: the
    # packaged catalog `providers.yml` was written from, so a later build can
    # say the packaged catalog has moved on without guessing. Never the hash of
    # the repo's own file, whose entries are the operator's to add and edit.
    resolved["provenance"] = {
        "preset": normalized,
        "preset_hash": preset_hash,
        "providers_hash": compute_providers_hash(packaged_catalog_path()),
    }

    # Defaults-synthesis: every EXPLICIT member the preset left unset is written
    # out at its loader default, so the emitted profile shows the whole
    # deployment-shaping surface rather than only the keys the preset happened
    # to mention.
    synthesized = [field for field in _EXPLICIT_DEFAULTS if field not in resolved]
    for field in synthesized:
        resolved[field] = _EXPLICIT_DEFAULTS[field]

    # A preset layer that refines an inherited subtree leaves the emitted file
    # with both keys; collapsing them is what makes the emitted config safe to
    # reorder (see _collapse_config_prefixes).
    if isinstance(resolved.get("config"), dict):
        resolved["config"] = _collapse_config_prefixes(resolved["config"])

    # Comment source — the extends chain's files, root first, so the richly
    # commented base contributes most comments and each child layer brings the
    # comments for the keys it introduces.
    doc: CommentedMap | None = None
    chain_texts: list[str] = []
    for layer_path in reversed(chain):
        layer_text = layer_path.read_text(encoding="utf-8")
        chain_texts.append(layer_text)
        layer_doc = _yaml.load(layer_text)
        if not isinstance(layer_doc, CommentedMap):  # pragma: no cover - presets are mappings
            continue
        if doc is None:
            doc = layer_doc
        else:
            _merge_commented(doc, layer_doc)
    if doc is None:  # pragma: no cover - _load_preset_raw already validated
        doc = CommentedMap()

    # `app_template:` and `facility:` are preset-side only: they name the
    # packaged data tree `osprey init` copies, and are not profile keys (a
    # profile spelling one is refused). `apps:` is written when this preset lists
    # it, and goes with the others when only a parent does. Each comment goes with
    # its key — left behind, it would read as the introduction to whichever key
    # followed.
    for key in PRESET_ONLY_KEYS:
        if key not in resolved:
            _drop_key_and_pre_comment(doc, key)

    # `project_name` sits directly below `name:`, the field it is most easily
    # mistaken for. No preset carries it (the emitter sets it), so the sync
    # below would otherwise append it at the end of the document.
    if "project_name" not in doc and "name" in doc:
        doc.insert(list(doc.keys()).index("name") + 1, "project_name", project_name)
        _relocate_trailing(doc, "name", "project_name")

    # An opt-in block the preset's text does not place (a `--set` or an extra
    # layer made it) is written in its own slot, under its section header,
    # rather than appended by the sync. A preset that carries the block's
    # commented key at column 0 keeps that placement instead.
    slots = {
        field: CommentedMap({field: resolved[field]})
        for field in _COMMENTED_TEMPLATE_ORDER
        if field in resolved
        and field not in doc
        and not any(re.search(rf"^# {field}:", layer, re.MULTILINE) for layer in chain_texts)
    }
    _sync_to_resolved(doc, {key: value for key, value in resolved.items() if key not in slots})

    # Each written default says what it bounds or names, the comments aligned
    # two columns past the longest written line. The trailing block a key holds
    # (the next section's header, which the sync moved onto the last appended
    # key) is lifted off and put back so the end-of-line comment sits before it.
    for block, keys in block_filled.items():
        holder = slots.get(block, doc)
        node = holder[block]
        if not isinstance(node, CommentedMap):
            node = holder[block] = CommentedMap(node)
        column = max(len(f"  {key}: {node[key]}") for key in keys) + 2
        for key in keys:
            trailing = _take_trailing(node, key)
            node.yaml_add_eol_comment(_BLOCK_KEY_NOTES[block][1][key], key, column=column)
            if trailing is not None:
                node.ca.items[key][2].value += "\n"
                _append_trailing(node, key, trailing)

    # Rationale above each synthesized key, so a reader can tell a deliberate
    # default from a value the preset chose. Applied after the sync, which is
    # what appends resolved-only keys to the document.
    for field in synthesized:
        rationale = _SYNTHESIS_RATIONALE.get(field)
        if rationale and field in doc and field not in _ANNOTATIONS:
            _set_pre_comment(doc, field, [f"# {rationale}"], 0)

    # Annotated keys carry a worked example instead of a rationale line, and get
    # it whether or not the preset left them unset: the shape of a custom panel
    # or an env block is what a facility has to be told, not the fact that the
    # key is present. Appending keeps any preset's own header above the key
    # first, and column 0 keeps the block out of the artifact menus, which are
    # inserted into the dumped text further down.
    for field, annotation in _ANNOTATIONS.items():
        if field in doc:
            _set_pre_comment(doc, field, list(annotation), 0)
    if "project_name" in doc:
        _set_pre_comment(doc, "project_name", [_PROJECT_NAME_COMMENT], 0)
    if "requires_osprey_version" in doc:
        _set_pre_comment(doc, "requires_osprey_version", [_REQUIRES_VERSION_COMMENT], 0)
    if "provenance" in doc:
        _set_pre_comment(doc, "provenance", _PROVENANCE_COMMENT, 0)

    buffer = io.StringIO()
    _yaml.dump(doc, buffer)
    text = buffer.getvalue()

    zone_block = f"{_ZONE_MAP}\n#\n" if include_flow_diagram else ""
    header = (
        f"# {profile_name} — OSPREY deployment repo\n"
        f"#\n"
        f"{zone_block}"
        f"# Made from the bundled `{normalized}` preset. Everything it sets is written\n"
        f"# out below and is yours to edit. Nothing is hidden or inherited.\n"
        f"#\n"
        f"#   emitted by OSPREY {__version__}\n"
        f"#   preset content hash: {preset_hash}"
    )
    text = _replace_header(text, header)

    # Unselected artifacts appear as commented menu entries inside their list,
    # so the opt-in surface of the five selection lists is visible in place.
    text = _insert_artifact_menus(text)

    # Each opt-in slot in order: a slotted block live under its section header,
    # and a knob the resolved profile does not carry as its documented commented
    # template, so no configurable surface is invisible. A preset whose own
    # comments already carry the commented key keeps that one, so uncommenting
    # either can never produce a duplicate key.
    for field in _COMMENTED_TEMPLATE_ORDER:
        if field in slots:
            rendered = io.StringIO()
            _yaml.dump(slots[field], rendered)
            text += f"\n{_COMMENTED_TEMPLATES[field][0]}\n{rendered.getvalue()}"
        elif field not in resolved and f"\n# {field}:" not in text:
            text += _commented_template(field)
    return text
