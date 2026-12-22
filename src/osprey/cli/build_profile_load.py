"""YAML-to-``BuildProfile`` parsing and the single-file loader.

Turns a raw profile mapping into the typed dataclasses — validating the
per-server and per-section shapes that only the parser can see (MCP
command/url/port exclusivity, mapping-vs-scalar sections) and rejecting keys
the schema does not define, both at the top level and inside the closed
``environment:`` and ``bluesky:`` blocks, and inside the closed blocks of the
otherwise open ``config:`` block (the bundled services). A ``config:`` key the
agent record replaced is refused with its replacement named
(:func:`~osprey.agent_record.config.refuse_retired_config_keys`).
:func:`load_profile` is the
plain single-file entry point; the preset/override/``--set`` layering path in
:mod:`osprey.cli.build_profile_resolve` reuses :func:`_parse_profile` after it has
assembled its own raw dict.
"""

from __future__ import annotations

import copy
import difflib
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from osprey import repo_layout
from osprey.agent_record.config import parse_agent_record_block, refuse_retired_config_keys
from osprey.bluesky_bridge_connection import LANE_ONE, SECOND_LANE_KEYS
from osprey.config_guards import is_positive_int
from osprey.dispatch_pool_defaults import DEFAULT_MAX_CONCURRENT_RUNS, DEFAULT_MAX_QUEUE_DEPTH
from osprey.port_layout import (
    DEFAULT_PORT_BASE,
    PORT_BASE_CONFIG_KEY,
    default_port,
    resolve_port_base,
)
from osprey.repo_layout import display_path
from osprey.utils.workspace import PROFILE_FILENAME, USERS_DIRNAME
from osprey_connectors.call_timeout import refuse_renamed_timeout_keys
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.simulation import (
    FAST_TICK_KEY,
    TICK_KEY,
    resolve_fast_tick_s,
    resolve_tick_s,
)
from osprey_connectors.types import (
    RETIRED_CONTROL_SYSTEM_TYPES,
    SET_CONTROL_SYSTEM_TYPES,
    TARGET_STANDIN,
    TARGET_VA,
    default_target,
    retired_type_message,
    talks_to_network,
)
from osprey_facility.errors import FacilityBuildError
from osprey_facility.served import SIMULATION_MODELS_KEY

from .build_profile_archiver import _expand_dotted, parse_va_archiver_block
from .build_profile_deploy import _limits_block_leaf, _rendered_leaf_paths, parse_deploy_block
from .build_profile_document import (
    RENDER_KEYS,
    RETIRED_APP_LINE_FIX,
    RETIRED_EXCLUDE_RULES_REFUSAL,
    RETIRED_INSTRUCTION_KEYS,
    _normalize_empty_collections,
    _parse_profile_document,
    _read_profile_document,
    drop_retired_default_panel,
    retired_app_line_spellings,
)
from .build_profile_merge import (
    ResolvedProfileDocument,
    refuse_inputs_outside_repository,
    resolve_profile_document,
)
from .build_profile_model import SERVICE_AXES, BuildProfile
from .build_profile_presets import (
    PRESET_DATA_BUNDLE_KEY,
    PRESET_FACILITY_KEY,
    bundled_service_names,
)
from .build_profile_schema import (
    DEFAULT_LISTS_MODE,
    LISTS_MODES,
    AppEntry,
    AppServiceAxes,
    BlueskyConfig,
    BlueskyExternalConfig,
    BlueskyWebConfig,
    ChangeProposalsConfig,
    DispatchConfig,
    EnvConfig,
    EnvironmentConfig,
    GChatBridgeProfileConfig,
    LifecycleConfig,
    LifecycleStep,
    McpServerDef,
    NextcloudBridgeProfileConfig,
    OptimizerConfig,
    OptimizerWebConfig,
    ProfileProvenance,
    ServiceDef,
    SlackBridgeProfileConfig,
    TeamsBridgeProfileConfig,
    VAConfig,
)
from .build_sources import ConfigProvenance, ProfileLines, profile_lines
from .profile_root import ProfileKind, person_name, resolve_profile_root


@dataclass(frozen=True)
class LoadedProfile:
    """A validated profile plus what resolving it revealed.

    Attributes:
        profile: The parsed, validated profile.
        profile_dir: The profile ROOT — where every relative path in
            ``profile`` anchors. For a layer this is the directory
            above ``tiers/``, so a render reads the same data tree and
            convention directories as the profile it lives under.
        is_layer: Whether this file was resolved as a layer.
        excluded_artifacts: Convention-dir artifacts to omit, as
            ``"<source>/<name>"``. The build skips these files and derives
            ownership from what remains.
        document: The fully resolved document ``profile`` was parsed from —
            the ``extends`` chain, the selected host variant and any command
            line edits folded in, with the files the chain read. It is what
            the protected-path emitter reads, because the parsed model drops
            the ``config:`` spellings and the extends files it needs.
        provenance: Where each ``config:`` leaf and top-level field of
            ``document`` came from, anchored at ``profile_dir``; ``None`` when
            resolution was not asked to record it.
    """

    profile: BuildProfile
    profile_dir: Path
    document: ResolvedProfileDocument
    is_layer: bool = False
    excluded_artifacts: frozenset[str] = field(default_factory=frozenset)
    provenance: ConfigProvenance | None = None


def layer_file_label(path: Path) -> str:
    """How a refusal names a login file: ``<layer dir>/<file name>``."""
    return f"{path.parent.name}/{path.name}"


#: The only top-level keys a person file may spell.
PERSON_KEYS: frozenset[str] = frozenset({"config", "skills"})


@dataclass(frozen=True)
class PersonDocument:
    """One person file, ``users/<name>.yml``, as written.

    Read by :func:`load_person_document` with no retired-spelling normalizer,
    so a retired or governed spelling is still here for the person-layer rules
    to refuse. Only the shapes are checked: what each key may set is judged
    against the person's access level by those rules.

    Attributes:
        raw: The document as parsed; only ``config`` and ``skills`` keys, each
            possibly ``None`` when spelled with nothing under it.
        path: The person file.
        provenance: The line of every key the file spells.
    """

    raw: dict[str, Any]
    path: Path
    provenance: ProfileLines

    @property
    def name(self) -> str:
        """The person the file belongs to — its stem."""
        return self.path.stem

    @property
    def label(self) -> str:
        """How a message names the file: ``users/<name>.yml``."""
        return f"{USERS_DIRNAME}/{self.path.name}"

    @property
    def config(self) -> dict[str, Any]:
        """The ``config:`` mapping as written; empty when absent or empty."""
        return self.raw.get("config") or {}

    @property
    def skills(self) -> tuple[str, ...]:
        """The skill names under ``skills:``; empty when absent or empty."""
        return tuple(self.raw.get("skills") or ())

    def source(self, dotted: str) -> str:
        """Where the file spells ``config:`` path *dotted*: ``users/<name>.yml:<line>``.

        A path the file does not spell names its nearest spelled ancestor's line.
        """
        return f"{self.label}:{self.provenance.line_of(dotted)}"

    def field_source(self, key: str) -> str:
        """Where the file spells top-level *key*: ``users/<name>.yml:<line>``."""
        return f"{self.label}:{self.provenance.fields.get(key, 1)}"


def load_person_document(path: Path) -> PersonDocument:
    """Read a person file into a :class:`PersonDocument`.

    The file is parsed at the pipeline's one parse point, which refuses a
    retired spelling there as it does in every profile file, never through
    :func:`_parse_profile` or validation: a person file is not a profile, and
    it is anchored at ``path.parent.parent`` without resolving a profile root
    (which refuses person files).

    Args:
        path: ``users/<name>.yml`` beside a deployment's ``profile.yml``.

    Returns:
        The document with the line of every key it spells.

    Raises:
        BuildProfileError: When *path* is not a person file, on invalid YAML,
            on a retired spelling, on a document that is not a mapping, on a top-level key other than
            ``config`` and ``skills`` (each named with its line), when
            ``skills:`` is not a list of skill names, or when ``config:`` is
            not a mapping.
    """
    path = Path(path)
    if person_name(path) is None:
        raise BuildProfileError(
            f"{path} is not a person file: a person file is "
            f"{USERS_DIRNAME}/<name>.yml beside a deployment's {PROFILE_FILENAME}."
        )
    label = f"{USERS_DIRNAME}/{path.name}"
    text = path.read_text(encoding="utf-8")
    raw = _parse_profile_document(text, label)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise BuildProfileError(
            f"{label} must be a YAML mapping with `config:` and/or `skills:`, "
            f"got {type(raw).__name__}."
        )
    lines = profile_lines(text)

    def at(key: str) -> str:
        return f"{label}:{lines.fields.get(key, 1)}"

    legal = sorted(PERSON_KEYS)
    offenders = [key for key in raw if not (isinstance(key, str) and key in PERSON_KEYS)]
    if offenders:
        named = []
        for key in offenders:
            where = at(str(key))
            if key in ROOT_KIND_KEYS:
                named.append(
                    f"{key!r} at {where} (legal only in the deployment's {PROFILE_FILENAME})"
                )
                continue
            close = difflib.get_close_matches(str(key), legal, n=1)
            hint = f", did you mean {close[0]!r}?" if close else ""
            named.append(f"{key!r} at {where}{hint}")
        raise BuildProfileError(
            f"Unknown person-file key(s) in {label}: {'; '.join(named)}. "
            f"Remove or correct them — a person file holds only: {', '.join(legal)}."
        )

    skills = raw.get("skills")
    if skills is not None:
        if not isinstance(skills, list):
            raise BuildProfileError(
                f"{at('skills')}: `skills:` must be a list of skill names, "
                f"got {type(skills).__name__}."
            )
        for index, entry in enumerate(skills, start=1):
            if not isinstance(entry, str) or not entry.strip():
                raise BuildProfileError(
                    f"{at('skills')}: `skills:` entry {index} must be a skill name, got {entry!r}."
                )

    config = raw.get("config")
    if config is not None and not isinstance(config, dict):
        raise BuildProfileError(
            f"{at('config')}: `config:` must be a mapping of setting paths to values, "
            f"got {type(config).__name__}."
        )

    return PersonDocument(raw=raw, path=path, provenance=lines)


def load_profile(path: Path) -> BuildProfile:
    """Load a build profile from YAML.

    Args:
        path: Path to the profile YAML file.

    Returns:
        Parsed and validated BuildProfile.

    Raises:
        BuildProfileError: If the file is invalid or validation fails.
    """
    return load_profile_document(path).profile


def load_profile_document(path: Path, *, track_provenance: bool = False) -> LoadedProfile:
    """Load a build profile, keeping what resolution derived alongside it.

    :func:`load_profile` is the answer to "what does this profile say"; this is
    the answer to "what should the build do with this file", which is more than
    the model carries. Two things resolution knows and :class:`BuildProfile`
    does not: the profile ROOT (for a layer, the directory above
    ``tiers/`` — every relative path anchors there, not at the file's own
    parent), and the convention artifacts the profile excludes, which the build
    omits and ownership derivation scans post-exclusion.

    Args:
        path: Path to the profile YAML file.
        track_provenance: Record where each ``config:`` leaf and top-level
            field came from (:attr:`LoadedProfile.provenance`).

    Returns:
        The parsed, validated profile with its root and exclusion record.

    Raises:
        BuildProfileError: If the file is invalid or validation fails.
    """
    if not path.exists():
        raise BuildProfileError(f"Profile not found: {path}")

    raw = _read_profile_document(path)

    if not isinstance(raw, dict):
        raise BuildProfileError(f"Profile must be a YAML mapping, got {type(raw).__name__}")

    root, kind = resolve_profile_root(path)
    _refuse_retired_floor(raw, path, root)
    if kind.is_layer:
        reject_unknown_kind_keys(raw, kind, layer_file_label(path))

    provenance = ConfigProvenance() if track_provenance else None
    document = resolve_profile_document(raw, path, provenance=provenance)
    _refuse_inherited_floor(raw, path, document)
    if provenance is not None:
        provenance.root = document.root_dir
        provenance.settle(record_shorthand_folds(document.raw, provenance))

    profile = _parse_profile(document.raw)
    # Resolution consumed the preset-side `app_template:` on the way through, so
    # the preset it passed through is the only remaining answer to which
    # packaged data bundle this profile's tree came from. Stamped here rather
    # than parsed, because no key of the resolved document says it.
    profile.inherited_preset = document.inherited_preset
    refuse_inputs_outside_repository(document)
    profile.validate(document.root_dir)
    return LoadedProfile(
        profile=profile,
        profile_dir=document.root_dir,
        document=document,
        is_layer=document.is_layer,
        excluded_artifacts=document.excluded_artifacts,
        provenance=provenance,
    )


def record_shorthand_folds(raw: dict[str, Any], provenance: ConfigProvenance) -> dict[str, Any]:
    """Record the ``config:`` leaves the top-level shorthands fold into, on a copy.

    The ``connector:`` and ``port_base:`` shorthands are folded into the
    ``config:`` keys they stand for (:func:`_apply_connector_shorthand`,
    :func:`_apply_port_base_shorthand`); each leaf a fold sets takes the line
    of the shorthand that set it. *raw* itself is left as it is.

    Returns:
        The folded copy.

    Raises:
        BuildProfileError: Whatever the folds raise.
    """
    folded = copy.deepcopy(raw)
    before = provenance.snapshot(folded)
    _apply_connector_shorthand(folded)
    provenance.shorthand(before, folded, CONNECTOR_PROFILE_KEY)
    before = provenance.snapshot(folded)
    _apply_port_base_shorthand(folded)
    provenance.shorthand(before, folded, PORT_BASE_PROFILE_KEY)
    return folded


# Top-level keys recognized by BuildProfile. Anything else is almost certainly
# a typo of one of these (e.g. mcp_server vs mcp_servers).
_KNOWN_PROFILE_KEYS = frozenset(
    {
        "name",
        "project_name",
        "extends",
        "exclude",
        "machine",
        "deploy",
        "deploy_services",
        # Shorthand for config's `control_system.type`, consumed by
        # _apply_connector_shorthand before the profile is parsed. Listed here
        # because a materialized or hand-written profile may spell it, and
        # because this frozenset doubles as the "valid keys are:" list.
        "connector",
        # Shorthand for config's `deployment.port_base`, consumed by
        # _apply_port_base_shorthand — same contract as `connector` above.
        "port_base",
        "provider",
        "model",
        "channel_finder_mode",
        "config",
        "mcp_servers",
        "services",
        "lifecycle",
        "env",
        "environment",
        "dependencies",
        "osprey_install",
        "python_env",
        "hooks",
        "skills",
        "agents",
        "output_styles",
        "web_panels",
        "default_panel",
        "panel_presets",
        "artifact_server",
        "dispatch",
        "bluesky",
        "virtual_accelerator",
        "bluesky_web",
        "optimizer",
        "optimizer_web",
        "change_proposals",
        "nextcloud_bridge",
        "gchat_bridge",
        "teams_bridge",
        "slack_bridge",
        "va_archiver",
        "agent_record",
        "watchdogs",
        "provenance",
        # The applications the deployment runs, and on a login the ones its
        # card shows; `lists` is spelled in a login file only.
        "apps",
        "lists",
    }
)

#: The known keys of a root profile — every key the schema defines.
ROOT_KIND_KEYS = _KNOWN_PROFILE_KEYS

#: Keys only a root profile may spell: inheritance, subtraction, and every fact
#: that belongs to the deployment rather than to one access level of its agent.
ROOT_ONLY_KEYS = frozenset(
    {
        "extends",
        # The machine root the deployment mounts: one machine per deployment,
        # so no access level may point at another.
        "machine",
        "project_name",
        "deploy",
        "deploy_services",
        "services",
        "lifecycle",
        "env",
        "environment",
        "dependencies",
        "exclude",
        # Where the deployment's one agent record lives: a fact about the whole
        # deployment, never about one access level of its agent.
        "agent_record",
        # What judges the deployment's sessions. A tier may not spell it: the
        # access level being watched does not get to choose its own watchdog.
        "watchdogs",
        # The deployment's applications and, on each one's line, who sees it:
        # one line per application, never a per-login selection.
        "apps",
    }
)

#: Root keys a login may not spell beside :data:`ROOT_ONLY_KEYS`: the facts of
#: the deployment (its connector, model provider, port block, shared services
#: and install), which are one per deployment, never one per access level. A
#: login may pick a ``model`` the deployment's provider serves.
LOGIN_DEPLOYMENT_FACTS = frozenset(
    {
        "connector",
        "provider",
        "port_base",
        "dispatch",
        "bluesky",
        "bluesky_web",
        "optimizer",
        "optimizer_web",
        "change_proposals",
        "virtual_accelerator",
        "nextcloud_bridge",
        "gchat_bridge",
        "teams_bridge",
        "slack_bridge",
        "va_archiver",
        "artifact_server",
        "osprey_install",
        "python_env",
    }
)

#: The known keys of a tier (a login), declared by name: what the card's agent
#: is, the ``provenance:`` block ``osprey init`` writes, and the per-render
#: keys. A login adds to the deployment's agent and never inherits from
#: elsewhere, subtracts, or restates a deployment fact.
TIER_KIND_KEYS = (
    frozenset(
        {
            "name",
            "model",
            "channel_finder_mode",
            "default_panel",
            "panel_presets",
            "hooks",
            "skills",
            "agents",
            "output_styles",
            "web_panels",
            "mcp_servers",
            "config",
            "provenance",
            "lists",
        }
    )
    | RENDER_KEYS
)

_KIND_KEYS: Mapping[ProfileKind, frozenset[str]] = {
    ProfileKind.ROOT: ROOT_KIND_KEYS,
    ProfileKind.TIER: TIER_KIND_KEYS,
}


def known_profile_keys(kind: ProfileKind) -> frozenset[str]:
    """The top-level keys legal in a profile file of *kind*.

    Args:
        kind: What the file is, as :func:`~.profile_root.resolve_profile_root`
            decides from where it sits.

    Returns:
        The closed key set for that kind.
    """
    return _KIND_KEYS[kind]


#: The ``provenance:`` key earlier releases read as the tag of the
#: ``# <TAG>: <why>`` comments that excused a difference from the preset. Nothing
#: reads it now: a profile that still carries it loads, and ``osprey init
#: --revalidate`` drops it.
RETIRED_PROVENANCE_KEY = "deviation_marker"

# Keys recognized inside the ``provenance:`` block. Closed like the others, so a
# misspelled key is refused rather than silently ignored.
_KNOWN_PROVENANCE_KEYS = frozenset(
    {"preset", "preset_hash", "providers_hash", RETIRED_PROVENANCE_KEY}
)


_LOGGER = logging.getLogger(__name__)

# Keys recognized inside one ``mcp_servers.<name>`` entry, derived from the
# dataclass so a new field is a known key the moment it exists. An unknown key
# is refused.
_KNOWN_MCP_SERVER_KEYS = frozenset(f.name for f in fields(McpServerDef))

#: The keys of one ``apps.<name>`` entry in a profile, from its dataclass.
_APP_ENTRY_KEYS = frozenset(f.name for f in fields(AppEntry))

#: The axes one ``apps.<name>.services.<key>`` may set, from its dataclass.
_APP_SERVICE_AXIS_KEYS = frozenset(f.name for f in fields(AppServiceAxes))


def _app_entry_key_problem(name: str, key: str) -> str | None:
    """Why ``apps.<name>.<key>`` may not be spelled, or ``None`` when it may.

    Args:
        name: The application's name.
        key: The key spelled inside its entry.
    """
    spelled = f"apps.{name}.{key}"
    if key in _APP_ENTRY_KEYS:
        return None
    if key == "enabled":
        return (
            f"{spelled} is not a key: an application is on when it is listed and off "
            f"when it is not; remove the entry to turn {name} off, or write "
            f"apps.{name}.shown: [] to show it to nobody."
        )
    if key == "arm_writes":
        return (
            f"{spelled} is not a key: an application's writes are armed by the login's "
            "control_system.writes tier; set `control_system.writes: allowed` there instead."
        )
    if key in _KNOWN_MCP_SERVER_KEYS:
        return (
            f"{spelled} is a tool-server key: the build projects mcp_servers.{name} "
            f"from apps/{name}/app.yml; remove it."
        )
    return f"{spelled} is not a key; valid keys are: {', '.join(sorted(_APP_ENTRY_KEYS))}."


def _lists_problems(raw: Mapping[Any, Any]) -> list[str]:
    """Why the document's ``lists:`` value cannot be read, or nothing."""
    lists = raw.get("lists")
    if lists is not None and lists not in LISTS_MODES:
        return [f"lists must be one of {', '.join(LISTS_MODES)} (got {lists!r})."]
    return []


def _member_problems(name: str, key: str, members: Any) -> list[str]:
    """Why the members keying ``apps.<name>.<key>`` cannot be read, or nothing.

    Every member is parsed by the roster's one app-line parser, roster-free:
    whether a named card exists is decided where the roster is read.
    """
    from osprey.deployment.web_terminals.roster import parse_shown_member

    problems: list[str] = []
    for member in members:
        try:
            parse_shown_member(member, f"apps.{name}.{key}")
        except ValueError as exc:
            problems.append(f"{exc}.")
    return problems


def _app_line_problems(name: str, entry: Mapping[Any, Any]) -> list[str]:
    """Every problem with the ``shown``, ``panel_hidden`` and ``access`` keys of one line.

    A retired spelling (a boolean or a single value for every render) is named
    with its replacement; anything else is checked as a member list or a
    mapping keyed by members. The access sets themselves are
    :meth:`BuildProfile.validate`'s.
    """
    retired = retired_app_line_spellings({"apps": {name: dict(entry)}})
    problems = [
        f"{spelling.problem}. Run `osprey init --revalidate` to {RETIRED_APP_LINE_FIX}."
        for spelling in retired
    ]
    shown = entry.get("shown")
    if shown is not None and not isinstance(shown, bool):
        from osprey.deployment.web_terminals.roster import resolve_shown_members

        try:
            resolve_shown_members(shown, f"apps.{name}.shown")
        except ValueError as exc:
            problems.append(f"{exc}.")
    panel_hidden = entry.get("panel_hidden")
    if panel_hidden is not None and not isinstance(panel_hidden, bool):
        if not isinstance(panel_hidden, dict):
            problems.append(
                f"apps.{name}.panel_hidden must be a mapping from member to true or false "
                f"(got {panel_hidden!r})."
            )
        else:
            problems.extend(_member_problems(name, "panel_hidden", panel_hidden))
            problems.extend(
                f"apps.{name}.panel_hidden[{member!r}] must be true or false (got {value!r})."
                for member, value in panel_hidden.items()
                if not isinstance(value, bool)
            )
    access = entry.get("access")
    if access is not None and not isinstance(access, list | str):
        if not isinstance(access, dict):
            problems.append(
                f"apps.{name}.access must be a mapping from member to its access set "
                f"(got {access!r})."
            )
        else:
            problems.extend(_member_problems(name, "access", access))
    return problems


def _app_block_problems(raw: Mapping[Any, Any]) -> list[str]:
    """Every problem with the ``apps:`` and ``lists:`` keys of one document.

    Shapes only: whether a listed name is an application, whether its
    services are that application's containers, and whether each access set
    reads, is decided against the manifests by :meth:`BuildProfile.validate`.

    Args:
        raw: The resolved profile.

    Returns:
        Human-readable problems; empty when both keys are well-formed.
    """
    problems = _lists_problems(raw)
    apps = raw.get("apps")
    if apps is None:
        return problems
    if not isinstance(apps, dict):
        problems.append(
            f"apps must be a mapping of application name to its entry (got {type(apps).__name__})."
        )
        return problems
    for name, entry in apps.items():
        if entry is None:
            continue
        if not isinstance(entry, dict):
            problems.append(f"apps.{name} must be a mapping (got {type(entry).__name__}).")
            continue
        for key in entry:
            problem = _app_entry_key_problem(name, str(key))
            if problem:
                problems.append(problem)
        problems.extend(_app_line_problems(name, entry))
        config = entry.get("config")
        if config is not None and not isinstance(config, dict):
            problems.append(f"apps.{name}.config must be a mapping (got {type(config).__name__}).")
        services = entry.get("services")
        if services is None:
            continue
        if not isinstance(services, dict):
            problems.append(
                f"apps.{name}.services must be a mapping of container key to its axes "
                f"(got {type(services).__name__})."
            )
            continue
        for key, axes in services.items():
            where = f"apps.{name}.services.{key}"
            if axes is None:
                continue
            if not isinstance(axes, dict):
                problems.append(f"{where} must be a mapping (got {type(axes).__name__}).")
                continue
            problems.extend(
                f"{where}.{axis} is not a service axis; valid axes are: "
                f"{', '.join(sorted(_APP_SERVICE_AXIS_KEYS))}. Everything else about "
                f"the container is the application's own, in apps/{name}/."
                for axis in sorted(set(map(str, axes)) - _APP_SERVICE_AXIS_KEYS)
            )
    return problems


def _raise_app_block_problems(raw: Mapping[Any, Any], where: str) -> None:
    """Refuse the document's ``apps:``/``lists:`` keys, naming every problem at once."""
    problems = _app_block_problems(raw)
    if problems:
        raise BuildProfileError(
            f"Invalid application keys in {where}:\n" + "\n".join(f"  - {p}" for p in problems)
        )


def _tier_apps_refusal(raw: Mapping[Any, Any], where: str) -> str | None:
    """Why a login file's ``apps:`` block is refused, or ``None`` when it spells none.

    Who sees an application is its line in the deployment's ``profile.yml``,
    one line per application naming every render that shows it; a login file
    selects nothing.
    """
    if "apps" not in raw:
        return None
    apps = raw.get("apps")
    names = sorted(str(name) for name in apps) if isinstance(apps, dict) else []
    spelled = ", ".join(f"apps.{name}" for name in names) or "apps"
    return (
        f"{where} spells {spelled}, and a login file no longer selects applications: "
        f"who sees an application is its line in the deployment's {PROFILE_FILENAME}, "
        f"e.g. `apps.<app>.shown: [host, tier:<tier>]`. Move the choice there and delete "
        f"apps: from {where}, or run `osprey init --revalidate` to move it."
    )


def _parse_apps(raw: Mapping[str, Any]) -> dict[str, AppEntry]:
    """Parse a resolved profile's ``apps:`` block, already shape-checked."""
    parsed: dict[str, AppEntry] = {}
    for name, entry in _block(raw, "apps").items():
        entry = entry or {}
        parsed[str(name)] = AppEntry(
            config=dict(entry.get("config") or {}),
            services={
                str(key): AppServiceAxes(
                    network=(axes or {}).get("network"),
                    env=(axes or {}).get("env"),
                    mounts=(axes or {}).get("mounts"),
                )
                for key, axes in (entry.get("services") or {}).items()
            },
            shown=None if entry.get("shown") is None else tuple(entry["shown"]),
            access=None if entry.get("access") is None else dict(entry["access"]),
            panel_hidden=dict(entry.get("panel_hidden") or {}),
        )
    return parsed


# The hook events a server's ``hooks:`` block may name — the ones
# registry.mcp._custom_server_from_spec reads back.
_KNOWN_MCP_SERVER_HOOK_EVENTS = frozenset({"pre_tool_use"})

# A ``writes:`` entry is one bare tool name. Anything outside this alphabet is
# a wildcard, a regex or a prefix, which the registry would turn into a
# matcher covering tools the facility never listed.
_BARE_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")

# Keys recognized inside the ``environment:`` block. Rejected outright like the
# top-level schema (see _reject_unknown_keys): the block is small and closed,
# and a silently ignored ``package:`` would leave the built environment missing
# what the facility asked for.
_KNOWN_ENVIRONMENT_KEYS = frozenset({"python", "packages", "inherit_exclude"})

# Keys recognized inside the ``env:`` block, derived from its dataclass like the
# bluesky set below. Closed so a key the schema does not declare is refused
# rather than silently ignored.
_KNOWN_ENV_KEYS = frozenset(f.name for f in fields(EnvConfig))


# Keys recognized inside the ``bluesky:`` block, derived from the dataclass the
# block is parsed into rather than listed by hand: every field below is read by
# _parse_profile, so the check can never drift from what the parser honors when
# a field is added or renamed. Rejected like the top-level schema — a dropped
# `tiled_enabld:` would ship a bridge without the catalog the facility asked
# for, and a knob a release removed (e.g. `demo_runner:`) has to announce its
# removal instead of being silently ignored.
_KNOWN_BLUESKY_KEYS = frozenset(f.name for f in fields(BlueskyConfig))

# Keys recognized inside the ``optimizer:`` block, derived from its dataclass
# for the same reason the bluesky set is: a misspelled `target:` would leave the
# deployment on its default target with no word said.
_KNOWN_OPTIMIZER_KEYS = frozenset(f.name for f in fields(OptimizerConfig))
_KNOWN_OPTIMIZER_WEB_KEYS = frozenset(f.name for f in fields(OptimizerWebConfig))
_KNOWN_CHANGE_PROPOSALS_KEYS = frozenset(f.name for f in fields(ChangeProposalsConfig))

# Keys recognized inside the ``bluesky.external:`` block, derived from its
# dataclass exactly as the parent block's are, and for the same reason.
_KNOWN_BLUESKY_EXTERNAL_KEYS = frozenset(f.name for f in fields(BlueskyExternalConfig))


# Keys recognized inside the ``dispatch:`` block, derived from its dataclass for
# the same reason the bluesky set is. A dropped key here is expensive: a
# misspelled `netwrok: host` would leave the dispatcher and its workers on the
# default bridge network, and the deployment would come up looking healthy while
# unreachable from the address the facility asked for.
_KNOWN_DISPATCH_KEYS = frozenset(f.name for f in fields(DispatchConfig))


# Keys recognized inside the ``virtual_accelerator:`` block, derived from its
# dataclass like the two sets above. What a dropped key costs here is a
# deployment that quietly stays on simulated channels: a misspelled
# `standin` leaves the stand-in unbuilt, so the deployment never gains its
# `standin` target — `control_target_set standin` has no machine to point at,
# and a session meant for the soft IOC runs against the same lane the operator
# was already on.
_KNOWN_VA_KEYS = frozenset(f.name for f in fields(VAConfig))


def _profile_port_base(raw: dict[str, Any]) -> int:
    """Return the port base this profile's ``config:`` block resolves to.

    The one rule the port layout runs on is that a port is derived from the base
    the deployment actually resolved, never from the layout's own default — so a
    loader that places a service by slot has to read the profile's own
    ``deployment.port_base`` first. :func:`config_port_base` is that reading;
    this is the loader's way in, taking the whole merged document.

    Args:
        raw: The fully-merged raw profile mapping — presets, ``extends``
            parents, overlays and ``--set`` edits already folded in.

    Returns:
        The base the profile configures, or
        :data:`~osprey.port_layout.DEFAULT_PORT_BASE` when it configures none.

    Raises:
        ValueError: If the profile names a base whose thousand-port block could
            not exist (below 1024, or running past port 65535).
    """
    return config_port_base(raw.get("config"))


def config_port_base(config: Any) -> int:
    """The port base a profile's flat ``config:`` block resolves to.

    The rule itself, taken by the block rather than by the document that
    carries it, so the profile parse above and the build (which holds a
    resolved profile and no raw document) read one implementation. A second
    one, however faithfully copied, is a base the two could disagree about —
    and the whole layout hangs off this number.

    Args:
        config: A profile's ``config:`` block, or anything else; a
            non-mapping resolves to the layout default the way an absent block
            does.

    Returns:
        The base the block configures, or
        :data:`~osprey.port_layout.DEFAULT_PORT_BASE` when it configures none.

    Raises:
        ValueError: If the block names a base whose thousand-port block could
            not exist (below 1024, or running past port 65535).
    """
    # Imported inside the function on purpose: build_profile_emit imports this
    # module at import time, so a module-level import would close the cycle.
    from .build_profile_emit import effective_config_subtree

    if not isinstance(config, Mapping):
        return DEFAULT_PORT_BASE
    # Only the keys that address `deployment` are folded. Handing the whole
    # block to the folder would make a prefix conflict anywhere in it — a
    # scalar `env:` beside an `env.required:`, say — a refusal raised here, on
    # behalf of a key this function never reads. Those conflicts are reported
    # once, for the whole block, by the profile's validation.
    deployment_keys = {
        key: value
        for key, value in config.items()
        if key == "deployment" or (isinstance(key, str) and key.startswith("deployment."))
    }
    return resolve_port_base(
        {"deployment": effective_config_subtree(deployment_keys, ("deployment",))}
    )


def config_base_registry(config: Any) -> str:
    """The registry standing in for docker.io a profile's flat ``config:`` block resolves to.

    The block's ``images`` keys, folded as :func:`config_port_base` folds the
    ``deployment`` ones and resolved by
    :func:`osprey.deployment.compose_generator.resolve_base_registry`, so the
    environment override and the trailing-``/`` drop are the axis's own.

    Args:
        config: A profile's ``config:`` block, or anything else; a
            non-mapping declares no registry.

    Returns:
        The registry, or ``""`` when the profile declares none.

    Raises:
        BuildProfileError: If the ``images`` keys carry a value no image
            reference can.
    """
    from osprey.deployment.compose_generator import resolve_base_registry

    try:
        return str(resolve_base_registry({"images": _config_images_subtree(config)}))
    except ValueError as exc:
        raise BuildProfileError(f"The profile's config: block: {exc}") from exc


def config_image_platform(config: Any) -> str | None:
    """The platform a profile's flat ``config:`` block states for its images.

    The one reading of ``images.platform``: the parse runs it so a value no
    builder accepts is refused here, and the build reads the same answer from
    the root profile. Only the keys addressing ``images`` are folded, for the
    reason :func:`config_port_base` gives.

    Returns:
        The stated platform, or None when the block states none.

    Raises:
        BuildProfileError: The block names a platform outside
            :data:`~osprey.deployment.image_facts.IMAGE_PLATFORMS`.
    """
    from osprey.deployment.image_facts import stated_image_platform

    try:
        return stated_image_platform(_config_images_subtree(config).get("platform"))
    except ValueError as error:
        raise BuildProfileError(f"{PROFILE_FILENAME} config: {error}") from error


def _config_images_subtree(config: Any) -> dict[str, Any]:
    """The ``images`` subtree of a profile's flat ``config:`` block, folded.

    Only the keys addressing ``images`` are folded, for the reason
    :func:`config_port_base` gives; a non-mapping block yields an empty tree.
    """
    from .build_profile_emit import effective_config_subtree

    if not isinstance(config, Mapping):
        return {}
    images_keys = {
        key: value
        for key, value in config.items()
        if key == "images" or (isinstance(key, str) and key.startswith("images."))
    }
    return effective_config_subtree(images_keys, ("images",))


def _parse_optimizer(raw: Any, base: int) -> OptimizerConfig | None:
    """Parse the ``optimizer:`` block, or ``None`` when the profile has none.

    Shapes are checked here; the port range is a validation rule
    (:func:`~.build_profile_schema.optimizer_errors`), reported with the rest.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise BuildProfileError("Profile 'optimizer' must be a mapping")
    _reject_unknown_block_keys(raw, _KNOWN_OPTIMIZER_KEYS, "optimizer")
    environments_dir = raw.get("environments_dir")
    if environments_dir is not None and (
        not isinstance(environments_dir, str) or not environments_dir
    ):
        raise BuildProfileError(
            f"optimizer.environments_dir must be a non-empty path string (got {environments_dir!r})"
        )
    return OptimizerConfig(
        port=raw.get("port", default_port("optimizer", base=base)),
        environments_dir=environments_dir,
    )


def _parse_standin(value: Any, base: int) -> int | None:
    """Normalise ``virtual_accelerator.standin`` to a port or ``None``.

    ``true`` is the spelling a profile should use: it asks for the stand-in
    without naming a number, and the number it gets is the layout's
    ``va_standin`` slot on *this deployment's* base, so two deployments on one
    host never collide over it. An explicit integer is still honoured — a
    facility may have to place the second soft-IOC somewhere specific — and the
    field stays an ``int | None`` either way, so nothing downstream has to know
    which spelling was used.

    ``false`` is refused rather than read as "off": a profile that inherits the
    key from a preset switches the stand-in off by excluding the key, and
    silently accepting ``false`` here would leave two spellings for absence.

    Args:
        value: The raw ``standin`` value, or ``None`` when unset.
        base: The base the profile resolved, from :func:`_profile_port_base`.

    Returns:
        The Channel Access port of the stand-in, or ``None`` when the profile
        does not deploy one.

    Raises:
        BuildProfileError: If the value is ``false`` or is neither ``true`` nor
            an integer.
    """
    if value is None:
        return None
    if value is True:
        return default_port("va_standin", base=base)
    if value is False:
        raise BuildProfileError(
            "virtual_accelerator.standin: false is not a way to switch the "
            "stand-in off. Write `true` to deploy it on the layout's stand-in port, "
            "or omit the key (exclude it, if a parent profile sets it) to deploy no "
            "stand-in at all."
        )
    if not isinstance(value, int):
        raise BuildProfileError(
            "virtual_accelerator.standin must be `true` — the layout's stand-in "
            f"port on this deployment's base — or a Channel Access port number (got {value!r})"
        )
    return value


def _parse_environment(raw: dict[str, Any]) -> EnvironmentConfig:
    """Parse the raw ``environment:`` block into an :class:`EnvironmentConfig`.

    Structural problems (wrong container types, unknown keys) raise here;
    semantic ones (interpreter must exist, inherit_exclude needs a venv base)
    are accumulated by :meth:`BuildProfile._validate_environment`.

    Args:
        raw: The full raw profile dict.

    Returns:
        The parsed config — all defaults when the block is absent or ``null``.

    Raises:
        BuildProfileError: If the block or one of its fields has the wrong
            shape, or names an unknown key.
    """
    block = raw.get("environment") or {}
    if not isinstance(block, dict):
        raise BuildProfileError(
            f"Profile 'environment' must be a mapping (got {type(block).__name__})"
        )

    _reject_unknown_block_keys(block, _KNOWN_ENVIRONMENT_KEYS, "environment")

    python = block.get("python")
    if python is not None and not isinstance(python, str):
        raise BuildProfileError(
            f"environment.python must be a string path (got {type(python).__name__})"
        )

    lists: dict[str, list[str]] = {}
    for key in ("packages", "inherit_exclude"):
        value = block.get(key, [])
        if not isinstance(value, list):
            raise BuildProfileError(
                f"environment.{key} must be a list of strings (got {type(value).__name__})"
            )
        lists[key] = list(value)

    return EnvironmentConfig(
        python=python,
        packages=lists["packages"],
        inherit_exclude=lists["inherit_exclude"],
    )


def _reject_unknown_block_keys(keys: Iterable[str], known_keys: frozenset[str], label: str) -> None:
    """Reject unrecognized keys in a closed profile block, naming every one at once.

    The shared body behind the closed-schema blocks this module parses — the
    top level, ``env``, ``environment``, ``dispatch``, ``bluesky``, ``provenance``, the
    virtual-accelerator blocks and the closed blocks inside ``config:``
    (:func:`reject_unknown_closed_config_keys`) — so an operator meets one
    wording whichever of them they mistyped. Two closed blocks parsed elsewhere answer in their
    own words instead, because they COLLECT problems rather than raise on the
    first: ``va_archiver``
    (:func:`~osprey.cli.build_profile_archiver._reject_unknown_keys`) and the
    ``deploy`` block. A caller that can raise belongs here.

    Args:
        keys: The keys present in the block being checked.
        known_keys: The block's closed key set.
        label: What the block is called in the message (``profile`` for the
            top level, otherwise the block's own key, e.g. ``bluesky``).

    Raises:
        BuildProfileError: If any key is unrecognized. The message names every
            offender, its closest known spelling, and the full valid set.
    """
    unknown = sorted(set(keys) - known_keys)
    if not unknown:
        return

    known = sorted(known_keys)
    named = []
    for key in unknown:
        close = difflib.get_close_matches(key, known, n=1)
        named.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
    raise BuildProfileError(
        f"Unknown {label} key(s): {', '.join(named)}. "
        f"Remove or correct them — valid keys are: {', '.join(known)}."
    )


def service_family(name: str) -> str:
    """The service whose manifest rows close the ``services.<name>`` block.

    A plan lane beyond lane one (``bluesky_va``, ``bluesky_live``,
    ``bluesky_standin``) is an instance of the bluesky service, rendered off its
    template, so it is closed against ``services.bluesky.*``. Every other
    service — the live stand-in included — is its own family.
    """
    return LANE_ONE if name in SECOND_LANE_KEYS.values() else name


@lru_cache(maxsize=1)
def manifest_rows() -> Mapping[str, Any]:
    """The config-key manifest's ``keys:`` rows, read once per process.

    The same packaged manifest ``osprey config --defaults`` renders, through
    its one loader, so a missing or unreadable manifest is refused as a broken
    installation here too.

    Returns:
        Dotted key → the row's entry.
    """
    from .config_cmd import _load_key_manifest

    return _load_key_manifest()


def _reject_unknown_manifest_keys(
    block: Mapping[Any, Any],
    path: str,
    extra: frozenset[str] = frozenset(),
    *,
    label: str | None = None,
) -> None:
    """Close one config block against the manifest rows beneath *path*.

    A block's valid keys are the next segment of every manifest row under
    ``<path>.``, plus *extra*. A member that is itself a mapping is checked the
    same way when the manifest has rows below it, unless its own row is a
    ``data-map`` (user-extensible data, open below). Non-string keys are left
    to :meth:`~.build_profile_model.BuildProfile._validate_service_key_shapes`.

    *label* is what the message calls the block when that differs from
    *path* — a lane instance checked against its family's rows is still named
    by its own key.

    Raises:
        BuildProfileError: Naming every unknown key, its closest spelling and
            the valid set, in :func:`_reject_unknown_block_keys`'s wording.
    """
    rows = manifest_rows()
    head = f"{path}."
    known = {key[len(head) :].split(".", 1)[0] for key in rows if key.startswith(head)}
    _reject_unknown_block_keys(
        (key for key in block if isinstance(key, str)),
        frozenset(known) | extra,
        label or path,
    )
    for key, value in block.items():
        if not isinstance(key, str) or not isinstance(value, Mapping):
            continue
        child = f"{path}.{key}"
        entry = rows.get(child)
        if isinstance(entry, Mapping) and entry.get("data-map"):
            continue
        if any(row.startswith(f"{child}.") for row in rows):
            _reject_unknown_manifest_keys(value, child, label=f"{label or path}.{key}")


def reject_unknown_closed_config_keys(config: Any) -> None:
    """Refuse a key no reader takes in one of the closed blocks inside ``config:``.

    The ``config:`` block is open — it addresses the rendered config, whose key
    space belongs to every reader in the tree — except for the blocks whose
    readers are known exactly: ``services.<name>`` for every bundled service
    (:func:`bundled_service_names`), closed to the manifest's rows under its
    family (:func:`service_family`) plus the generic service axes. A custom
    service's block stays open: its template is the facility's own.

    Read over every spelling at once — a nested mapping, a partly nested one
    and dotted keys address the same tree
    (:func:`~.build_profile_archiver._expand_dotted`) — so the check cannot be
    stepped around by spelling a key differently. Works the same on a rendered
    ``config.yml``, which is the fully nested spelling.

    Args:
        config: A profile's ``config:`` block, or a rendered config mapping.

    Raises:
        BuildProfileError: On the first closed block holding an unknown key,
            naming every unknown key in it.
    """
    tree = _expand_dotted(config)
    services = tree.get("services")
    if isinstance(services, Mapping):
        bundled = bundled_service_names()
        for name, block in services.items():
            if name in bundled and isinstance(block, Mapping):
                _reject_unknown_manifest_keys(
                    block,
                    f"services.{service_family(name)}",
                    SERVICE_AXES,
                    label=f"services.{name}",
                )


#: What a profile that still carries the retired ``app_template:`` key is told.
#: It gets its own message rather than the generic unknown-key one because the
#: key was valid in every profile emitted before this schema: the build no
#: longer renders an app template, so the config the template used to supply
#: has to be written into the profile's own ``config:`` block, and
#: ``osprey init --revalidate`` is what writes it.
_RETIRED_APP_TEMPLATE_REFUSAL = (
    "app_template is no longer a profile key — the config an app template used "
    "to supply is now written out in this profile's own `config:` block. Run "
    "`osprey init --revalidate` to fill in every key this profile is missing and "
    "drop the key."
)

#: What a profile that spells the preset-side ``facility:`` key is told. The
#: key only names which bundled facility ``osprey init`` copies into
#: ``facility/``; a profile's facility is the tree beside it.
_PRESET_FACILITY_REFUSAL = (
    "facility is a preset key, not a profile key — this profile's facility is "
    f"the {display_path('facility')}/ tree beside it. Drop the key."
)


#: A profile key that selects nothing: the ``in_context`` tag on a channel
#: record is what puts it in the in_context index, and ``channel_finder_mode``
#: picks the benchmark query set, so a profile that spells it is stopped with
#: what does the selecting rather than told the key is merely unknown.
_RETIRED_TIER_KEY = "tier"


def _retired_tier_refusal() -> FacilityBuildError:
    """The ``profile-invalid`` stop for a profile that spells ``tier:``."""
    return FacilityBuildError(
        "profile-invalid",
        _RETIRED_TIER_KEY,
        [PROFILE_FILENAME],
        f"remove `{_RETIRED_TIER_KEY}` from the profile",
        record_kind="path",
        detail=(
            "`tier` is not a profile key; the `in_context` tag on a channel "
            "selects the in_context subset"
        ),
    )


_RETIRED_DATA_KEY = "data"

_RETIRED_DATA_REFUSAL = (
    f"`{_RETIRED_DATA_KEY}:` is a retired profile key: the deployment's facility tree is "
    f"`{repo_layout.entry('facility').path}/` and its web content "
    f"`{repo_layout.entry('web').path}/`, both beside the profile, so nothing names them. "
    f"Delete the `{_RETIRED_DATA_KEY}:` line; `osprey init --revalidate` migrates a "
    f"repository that still holds a `{_RETIRED_DATA_KEY}/` tree."
)


#: The retired version-floor key. A deployment's CI installs the release its
#: stamp records, so no profile file states a version.
RETIRED_FLOOR_KEY = "requires_osprey_version"

#: The deployment format whose ``osprey upgrade`` entry deletes
#: :data:`RETIRED_FLOOR_KEY`. A repository stamped at it or above has nothing
#: left for ``osprey upgrade`` to do about the key.
_FLOOR_REMOVED_AT_FORMAT = 3

_RETIRED_FLOOR_REFUSAL = (
    f"`{RETIRED_FLOOR_KEY}` is a retired profile key: CI installs the OSPREY "
    "release recorded in `.osprey/format`, so no profile states a version."
)


def retired_floor_refusal(where: str, *, upgrade_removes_it: bool = False) -> BuildProfileError:
    """The refusal for a profile file that spells :data:`RETIRED_FLOOR_KEY`.

    Args:
        where: How the message names the file that spells the key.
        upgrade_removes_it: Whether ``osprey upgrade`` deletes the key from
            that file: it sits inside the repository and the repository's
            stamp is below the format whose entry deletes it.
    """
    fix = f"Remove `{RETIRED_FLOOR_KEY}` from {where}"
    if upgrade_removes_it:
        fix += " or run `osprey upgrade`"
    return BuildProfileError(f"{_RETIRED_FLOOR_REFUSAL} {fix}.")


def _upgrade_removes_floor(root: Path) -> bool:
    """Whether the deployment stamp at *root* is below the format that deletes the key."""
    from osprey.upgrade.stamp import read_deployment_stamp

    read = read_deployment_stamp(root)
    if read.error is not None:
        return False
    return (1 if read.number is None else read.number) < _FLOOR_REMOVED_AT_FORMAT


def _refuse_retired_floor(raw: Mapping[Any, Any], path: Path, root: Path) -> None:
    """Refuse the retired floor key in the file *path*, as written, named from *root*."""
    if RETIRED_FLOOR_KEY not in raw:
        return
    try:
        where = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise retired_floor_refusal(str(path)) from None
    raise retired_floor_refusal(where, upgrade_removes_it=_upgrade_removes_floor(root))


def _refuse_inherited_floor(
    raw: dict[str, Any], path: Path, document: ResolvedProfileDocument
) -> None:
    """Refuse the retired floor key a profile inherits, naming the base that spells it.

    The file itself was checked as it was read, so a key left in the resolved
    document came from what it extends. A base inside the repository renders
    relative to the root; one outside it, or a bundled preset, is outside what
    ``osprey upgrade`` may rewrite.
    """
    if RETIRED_FLOOR_KEY not in document.raw:
        return
    provenance = ConfigProvenance()
    traced = resolve_profile_document(raw, path, provenance=provenance, warn=False)
    provenance.root = traced.root_dir
    source = provenance.field_source(RETIRED_FLOOR_KEY) or "a profile it extends"
    where = source.rsplit(":", 1)[0] if ":" in source else source
    inside = not Path(where).is_absolute() and (traced.root_dir / where).is_file()
    raise retired_floor_refusal(
        source,
        upgrade_removes_it=inside and _upgrade_removes_floor(traced.root_dir),
    )


def _check_simulation_periods(raw: dict[str, Any]) -> None:
    """Stop a profile whose simulation tick period or fast period is not a positive number.

    Args:
        raw: The resolved raw profile dict.

    Raises:
        FacilityBuildError: ``profile-invalid`` naming ``simulation.tick_s``
            or ``simulation.fast_tick_s`` if the value is not a number of
            seconds greater than zero.
    """
    config = _expand_dotted(raw.get("config"))
    for key, resolve in ((TICK_KEY, resolve_tick_s), (FAST_TICK_KEY, resolve_fast_tick_s)):
        try:
            resolve(config)
        except ValueError as error:
            raise FacilityBuildError(
                "profile-invalid",
                key,
                [PROFILE_FILENAME],
                f"set `{key}` to a number of seconds greater than 0",
                record_kind="path",
                detail=str(error),
            ) from error


def _check_default_scenarios(raw: dict[str, Any]) -> None:
    """Stop a profile whose start set is not a list of scenario names.

    The names themselves are resolved when the set is activated, not here.

    Args:
        raw: The resolved raw profile dict.

    Raises:
        FacilityBuildError: ``profile-invalid`` naming
            ``simulation.default_scenarios`` if the value is neither a list of
            non-empty strings nor a mapping of ``va`` and ``standin`` to such
            lists.
    """
    from osprey.simulation import DEFAULT_SCENARIOS_KEY
    from osprey.simulation.apply import resolve_default_scenarios

    try:
        resolve_default_scenarios(_expand_dotted(raw.get("config")))
    except ValueError as error:
        raise FacilityBuildError(
            "profile-invalid",
            DEFAULT_SCENARIOS_KEY,
            [PROFILE_FILENAME],
            f"set `{DEFAULT_SCENARIOS_KEY}` to a list of scenario names, or to a mapping "
            "with such a list under `va` and under `standin`",
            record_kind="path",
            detail=str(error),
        ) from error


#: The limits leaf that names a limits database file.
_LIMITS_DATABASE_LEAF = "database_path"


def _check_limits_database_path(raw: dict[str, Any]) -> None:
    """Stop a profile that names its own limits database.

    The build writes ``data/channel_limits.json`` from
    ``facility/limits.yaml`` and names it as the limits database, so a
    profile stating ``database_path`` in a limits block, deployment-wide or per
    connector type, in any spelling, is refused. The deployment-wide key is
    named before a per-type one, and per-type keys in sorted type order.

    With ``machine:`` in the profile the facility's limits live in the machine
    repository, so the stop names ``<machine>/limits.yaml``; without it the
    text is unchanged. Only this build-time site, which holds the profile,
    names the machine location: runtime and static strings (compose generator,
    roster constants, templates) keep saying ``data/facility``, because the
    render places the facility description there.

    Args:
        raw: The resolved raw profile dict.

    Raises:
        FacilityBuildError: ``profile-invalid`` naming the rendered key, if the
            profile states one.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    stated: set[tuple[str, ...]] = set()
    for _written, rendered, _value in _rendered_leaf_paths(config):
        if _limits_block_leaf(rendered) != _LIMITS_DATABASE_LEAF:
            continue
        # The leaf sits at index 2 deployment-wide and at index 4 per type.
        depth = 3 if rendered[1] != "connector" else 5
        stated.add(tuple(rendered[:depth]))
    if not stated:
        return
    first = min(stated, key=lambda path: (len(path), path))
    key = ".".join(first)

    from .build_injectors import LIMITS_DATABASE_PATH

    machine = raw.get("machine")
    if isinstance(machine, str) and machine:
        limits = f"{PurePosixPath(machine).as_posix()}/limits.yaml"
    else:
        limits = display_path("facility", "limits.yaml")
    raise FacilityBuildError(
        "profile-invalid",
        key,
        [PROFILE_FILENAME],
        f"move its limits into {limits} and remove {key} from the profile",
        record_kind="path",
        detail=(
            f"the build writes {LIMITS_DATABASE_PATH} from {limits} "
            "and names it as the limits database"
        ),
    )


def _refuse_retired_keys(raw: Mapping[Any, Any]) -> None:
    """Refuse a top-level key no profile file may spell, each with its own message.

    Raises:
        BuildProfileError: If *raw* names a preset-only or retired key.
        FacilityBuildError: ``profile-invalid`` if it spells ``tier``.
    """
    if PRESET_DATA_BUNDLE_KEY in raw:
        raise BuildProfileError(_RETIRED_APP_TEMPLATE_REFUSAL)
    if PRESET_FACILITY_KEY in raw:
        raise BuildProfileError(_PRESET_FACILITY_REFUSAL)
    if _RETIRED_TIER_KEY in raw:
        raise _retired_tier_refusal()
    if _RETIRED_DATA_KEY in raw:
        raise BuildProfileError(_RETIRED_DATA_REFUSAL)
    if RETIRED_FLOOR_KEY in raw:
        raise retired_floor_refusal("the profile")
    for key, refusal in RETIRED_INSTRUCTION_KEYS.items():
        if key in raw:
            raise BuildProfileError(refusal)
    exclude = raw.get("exclude")
    if isinstance(exclude, Mapping) and "rules" in exclude:
        raise BuildProfileError(RETIRED_EXCLUDE_RULES_REFUSAL)


def _reject_unknown_keys(raw: dict[str, Any]) -> None:
    """Reject unknown top-level profile keys, naming every one at once.

    A key the schema does not define is a facility asking for something the
    build will never do; ignoring it with a warning buries that in the log and
    ships a deployment missing what the profile asked for.

    Args:
        raw: The resolved raw profile dict (``extends``/``exclude`` already
            consumed, though both stay allowlisted for pre-resolution callers).

    Raises:
        BuildProfileError: If any key is unrecognized.
        FacilityBuildError: ``profile-invalid`` if the profile spells ``tier``.
    """
    _refuse_retired_keys(raw)
    _reject_unknown_block_keys(raw.keys(), _KNOWN_PROFILE_KEYS, "profile")


def reject_unknown_kind_keys(raw: Mapping[Any, Any], kind: ProfileKind, where: str) -> None:
    """Refuse a top-level key that is not legal in a profile file of *kind*.

    Run on the file's own document, before it is merged over its root: a login
    holds only what it adds, so a deployment key spelled there would
    otherwise be laundered into the merged document, where the root set
    accepts it. A root profile is checked against the root set.

    The message names every offender, says which of them are deployment keys
    legal only in ``profile.yml`` (``extends`` among them), and lists the keys
    legal in a file of this kind.

    Args:
        raw: The file's document as read.
        kind: What the file is, decided by where it sits.
        where: How the message names the file, e.g. ``tiers/readonly.yml``.

    Raises:
        BuildProfileError: If any key is not legal in a file of *kind*.
        FacilityBuildError: ``profile-invalid`` if the file spells ``tier``.
    """
    if kind is ProfileKind.ROOT:
        _reject_unknown_keys(dict(raw))
        return
    if RETIRED_FLOOR_KEY in raw:
        raise retired_floor_refusal(where)
    _refuse_retired_keys(raw)

    legal = known_profile_keys(kind)
    offenders = sorted({key for key in raw if isinstance(key, str)} - legal)
    app_problems = _lists_problems(raw) if kind is ProfileKind.TIER else []
    apps_refusal = _tier_apps_refusal(raw, where) if kind is ProfileKind.TIER else None
    if not offenders and not app_problems:
        return

    message = ""
    if offenders:
        known = sorted(legal)
        named = []
        for key in offenders:
            if key in ROOT_KIND_KEYS:
                named.append(f"{key!r} (legal only in the deployment's {PROFILE_FILENAME})")
                continue
            close = difflib.get_close_matches(key, known, n=1)
            named.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
        message = (
            f"Unknown {kind.value} key(s) in {where}: {', '.join(named)}. "
            f"Remove or correct them — valid keys in a {kind.value} are: "
            f"{', '.join(known)}."
        )
    if apps_refusal:
        message += "\n" + apps_refusal
    if app_problems:
        message += (
            ("\n" if message else "")
            + f"Invalid application keys in {where}:\n"
            + "\n".join(f"  - {p}" for p in app_problems)
        )
    raise BuildProfileError(message)


#: The ``claude_code.permissions`` keys whose value is a list of tool matchers.
#:
#: Every one of them is consumed by *iterating* it: ``settings.json.j2`` renders
#: each element as one JSON array entry, and the deny composition subtracts with
#: ``d not in remove_deny`` over the raw value
#: (:func:`osprey.cli.templates.claude_code._rendered_deny_list`). A value that
#: is not a list of strings therefore does not mean what its author meant — a
#: bare string iterates as its characters, and ``in`` against it is *substring*
#: containment. Refusing the shape here is what lets every later reader assume a
#: list and still agree with the render and with each other; see
#: :func:`osprey.cli.profile_conventions.permission_entries`, which reads a
#: non-list as no entries precisely because this refusal stands in front of it.
_PERMISSION_LIST_KEYS: tuple[str, ...] = ("allow", "ask", "deny", "remove_ask", "remove_deny")

#: The ``config:`` key the Claude Code block lives under, and the dotted path to
#: its permissions mapping. Both spellings of the block reach the same rendered
#: ``config.yml`` keys, so both are checked.
_CLAUDE_CODE_CONFIG_KEY = "claude_code"
_PERMISSIONS_CONFIG_PATH = f"{_CLAUDE_CODE_CONFIG_KEY}.permissions"


def _permission_lists(config: dict[str, Any]) -> list[tuple[str, Any]]:
    """Every permissions list a ``config:`` block spells, in each of its spellings.

    A ``config:`` block is a flat bag of dotted keys, but ``config_update_fields``
    accepts three ways of reaching the same rendered leaf: the fully dotted key
    (``claude_code.permissions.deny``), a dotted key carrying a mapping
    (``claude_code.permissions:`` with ``deny:`` under it), and the fully nested
    ``claude_code:`` mapping. A shape check that saw only the flattest one would
    wave the other two straight through to the render.

    Args:
        config: The profile's ``config:`` block.

    Returns:
        ``(label, value)`` pairs, where the label names the key AND the spelling
        it was written in, so a refusal points at the line the author wrote.
    """
    found: list[tuple[str, Any]] = []
    for key in _PERMISSION_LIST_KEYS:
        dotted = f"{_PERMISSIONS_CONFIG_PATH}.{key}"
        if dotted in config:
            found.append((dotted, config[dotted]))
    sources = (
        (
            config.get(_PERMISSIONS_CONFIG_PATH),
            f"nested under the {_PERMISSIONS_CONFIG_PATH!r} mapping",
        ),
        (
            block.get("permissions")
            if isinstance(block := config.get(_CLAUDE_CODE_CONFIG_KEY), dict)
            else None,
            f"nested under the {_CLAUDE_CODE_CONFIG_KEY + ':'!r} mapping",
        ),
    )
    for permissions, spelling in sources:
        if not isinstance(permissions, dict):
            continue
        found.extend(
            (f"{_PERMISSIONS_CONFIG_PATH}.{key} ({spelling})", permissions[key])
            for key in _PERMISSION_LIST_KEYS
            if key in permissions
        )
    return found


def _misshapen_permission_list(value: Any) -> str | None:
    """Why *value* cannot serve as a permissions list, or ``None`` when it can.

    Args:
        value: The value written under one of :data:`_PERMISSION_LIST_KEYS`.

    Returns:
        A phrase completing "…, but <reason>", or ``None`` if the value is a
        list of non-empty strings.
    """
    if isinstance(value, str):
        return (
            f"it is a bare string ({value!r}). The render iterates the value, so this "
            f"renders one entry per character and names no tool at all"
        )
    if not isinstance(value, list):
        return f"it is a {type(value).__name__} ({value!r})"
    bad = [entry for entry in value if not isinstance(entry, str) or not entry.strip()]
    if bad:
        shown = ", ".join(repr(entry) for entry in bad[:3])
        more = f" (and {len(bad) - 3} more)" if len(bad) > 3 else ""
        return f"it contains {shown}{more}, which is not a non-empty tool-matcher string"
    return None


def _reject_permission_list_shapes(config: Any) -> None:
    """Refuse a ``config:`` block whose permission lists are not lists of strings.

    The one place a loose spelling of ``claude_code.permissions.deny`` and
    friends is caught, so that everything downstream may assume the shape. Two
    readers compose these lists — the ``settings.json`` render and the
    deployment-edit guards' predicate
    :func:`osprey.cli.profile_conventions.is_setup_patch_capable` — and a
    non-list makes them disagree in *both* directions at once: a bare-string
    ``deny`` renders 34 single-character deny entries and denies the tool
    nowhere, while a bare-string ``remove_deny`` lifts by substring and can drop
    a deny nobody named. There is no reading that is right for both, so the
    profile is refused instead of guessed at.

    Runs on the fully-resolved ``config:`` block, so no source escapes: the
    preset, a host-variant overlay, a ``--set`` pair, an ``extends`` parent or
    a render base.

    Args:
        config: The profile's ``config:`` block (ignored when not a mapping —
            ``BuildProfile.validate`` rejects that by name).

    Raises:
        BuildProfileError: naming every offending key at once, in the spelling
            it was written in, with the shape that was expected.
    """
    if not isinstance(config, dict):
        return
    problems = [
        f"  {label} — {reason}"
        for label, value in _permission_lists(config)
        if (reason := _misshapen_permission_list(value))
    ]
    if not problems:
        return
    keys = ", ".join(repr(key) for key in _PERMISSION_LIST_KEYS)
    raise BuildProfileError(
        "Misshapen Claude Code permission list(s) in the profile's config: block:\n"
        + "\n".join(problems)
        + f"\n\nEach of {_PERMISSIONS_CONFIG_PATH}.<{keys}> must be a YAML list of "
        "non-empty tool-matcher strings. Write it as a list — '[]' or no key at all "
        "for none:\n"
        "  config:\n"
        f"    {_PERMISSIONS_CONFIG_PATH}.deny:\n"
        "      - mcp__osprey_workspace__setup_patch\n"
        "The build will not guess at a looser spelling: settings.json renders these "
        "lists by iterating them and subtracts remove_deny with 'not in', so a bare "
        "string renders one entry per character and lifts denies by substring."
    )


def _reject_mixed_claude_code_spellings(config: Any) -> None:
    """Refuse a ``config:`` block that addresses one ``claude_code`` path twice over.

    Two keys where one path-PREFIXES the other are different dict keys, so both
    survive every merge — and then one of them is silently discarded.
    ``config_update_fields`` applies keys in iteration order and sets each
    addressed path verbatim (``node[leaf] = value``), so the shallower key
    applied second REPLACES the whole subtree the deeper one just wrote;
    :func:`~osprey.cli.build_profile_emit._collapse_config_prefixes` folds the
    same pair the other way, deeper-key-wins. Which of the author's two values
    reaches ``config.yml`` depends on where they left the lines.

    Prefixing is by SEGMENT and the rule covers every split point, not just the
    bare ``claude_code:`` mapping it was originally written for. The middle
    spelling is the one that got away: ``claude_code.permissions:`` holding a
    ``deny`` list beside a dotted ``claude_code.permissions.deny`` is exactly
    the same hazard — measured, it renders whichever of the two comes last —
    and the guard that only looked for the bare key let it through.

    That is the same hazard
    :func:`~osprey.cli.build_profile_resolve._drop_shadowed_config_keys` handles
    for a key the command line states — same hazard, opposite remedy. There the
    later layer is the operator, whose key simply outranks the inherited ones
    beneath it, so the pair is resolved rather than refused. Here both spellings
    come from inside the profile, and nothing says which of them the author
    meant to win, so the shape is refused.

    It is a privilege question and not only a tidiness one. The deployment-edit
    guards' reader
    (:func:`~osprey.deployment.web_terminals.roster.render_capability_document`)
    reads BOTH spellings and unions them, which is exact only while at most one
    of them is present: a profile carrying
    ``claude_code.permissions.remove_deny: [setup_patch]`` beside
    ``claude_code: {permissions: {deny: [setup_patch]}}`` renders a
    ``config.yml`` with the deny and no lift — settings.json denies the tool —
    while the union reads the lift and counts the render as holding the setup
    door. Refusing the shape is what makes that union honest.

    Args:
        config: The profile's ``config:`` block.

    Raises:
        BuildProfileError: naming the nested key and every dotted key beside it.
    """
    if not isinstance(config, dict):
        return
    # Every key that addresses somewhere inside `claude_code`, as segments. The
    # bare key is one of them: a nested `claude_code:` mapping is just the
    # shallowest way to address the subtree, not a different kind of thing.
    addressed = {
        key: tuple(key.split("."))
        for key in config
        if isinstance(key, str)
        and (key == _CLAUDE_CODE_CONFIG_KEY or key.startswith(f"{_CLAUDE_CODE_CONFIG_KEY}."))
    }
    for shallow, shallow_segments in sorted(addressed.items()):
        deeper = sorted(
            key
            for key, segments in addressed.items()
            if len(segments) > len(shallow_segments)
            and segments[: len(shallow_segments)] == shallow_segments
        )
        if not deeper:
            continue
        raise BuildProfileError(
            f"The profile's config: block addresses {shallow!r} twice over: the key "
            f"{shallow!r} itself, and the deeper key(s) "
            f"{', '.join(repr(key) for key in deeper)} inside it. Both survive the merge "
            "as separate keys, and which one reaches config.yml depends on key order — "
            f"the value at {shallow!r} is written verbatim and replaces that whole "
            "subtree — so one of the two would be discarded silently. That includes the "
            "permissions lists the build's setup-capability check reads, which is why "
            "this is refused rather than resolved by a rule. Keep one spelling: fold the "
            "shallower key's leaves into the deeper spelling, e.g.\n"
            "  config:\n"
            f"    {_PERMISSIONS_CONFIG_PATH}.deny:\n"
            "      - mcp__osprey_workspace__setup_patch"
        )


# The top-level shorthand for the control-system connector, and the literal
# dotted `config:` key it resolves to. `connector: epics` is the short spelling
# of `config: {control_system.type: epics}` — one place in the schema sets the
# connector, so the two can never disagree in the rendered project.
CONNECTOR_PROFILE_KEY = "connector"
CONNECTOR_CONFIG_KEY = "control_system.type"

#: Top-level shorthand for ``config: {deployment.port_base: N}`` — the
#: convenient spelling that moves a whole deployment off the default port
#: block (``osprey init --set port_base=42000``), so a dev or CI stack never
#: collides with a real deployment running on the defaults.
PORT_BASE_PROFILE_KEY = "port_base"


def _apply_connector_shorthand(raw: dict[str, Any]) -> dict[str, Any]:
    """Fold a top-level ``connector:`` shorthand into the ``config:`` block.

    Applied to the command line's edit
    (:func:`~osprey.cli.build_profile_resolve.cli_edit_layer`) and again
    here at parse time, so no entry path — preset, ``--set`` pair,
    ``extends`` parent, or a hand-written profile loaded directly — can carry
    the shorthand and have it silently ignored. Idempotent: a mapping without
    the key is returned unchanged.

    The value is validated against
    :data:`~osprey_connectors.types.SET_CONTROL_SYSTEM_TYPES` — the built-in
    connector types the CLI offers, plus ``live_standin``. That list rather
    than :data:`~osprey_connectors.types.CLI_CONTROL_SYSTEM_TYPES` because the
    two questions differ: a deployment that already runs a stand-in may be
    pointed at it (``osprey set connector=live_standin``), while ``osprey
    init`` never materializes a project onto one, having no stand-in to point
    at. The nearest-type suggestion draws from the same list, so a typo for the
    stand-in is corrected rather than told the type does not exist.

    A custom connector is addressed by its dotted module path, which the
    shorthand does not cover — write ``config: {control_system.type: ...}``
    for those.

    Args:
        raw: Raw profile mapping, mutated in place like the alias
            normalization it sits beside.

    Returns:
        The same mapping, with the shorthand consumed.

    Raises:
        BuildProfileError: If the value is not one of the built-in connector
            types, or ``config:`` is not a mapping to fold it into.
    """
    if CONNECTOR_PROFILE_KEY not in raw:
        return raw

    value = raw.pop(CONNECTOR_PROFILE_KEY)
    known = sorted(SET_CONTROL_SYSTEM_TYPES)
    if not isinstance(value, str) or not value.strip():
        raise BuildProfileError(
            f"Profile key 'connector' must name a connector type (got {value!r}) — "
            f"one of: {', '.join(known)}."
        )
    value = value.strip()
    if value in RETIRED_CONTROL_SYSTEM_TYPES:
        raise BuildProfileError(retired_type_message(value))
    if value not in SET_CONTROL_SYSTEM_TYPES:
        # Case-insensitive first: difflib scores 'EPICS' against 'epics' at
        # zero, so the likeliest mistake would otherwise get no suggestion.
        close = [name for name in known if name.lower() == value.lower()] or (
            difflib.get_close_matches(value, known, n=1)
        )
        suggestion = f" (did you mean {close[0]!r}?)" if close else ""
        raise BuildProfileError(
            f"Unknown connector {value!r}{suggestion}. Valid connectors are: "
            f"{', '.join(known)}. A custom connector is set by its dotted module "
            f"path instead: config: {{{CONNECTOR_CONFIG_KEY}: mypackage.MyConnector}}."
        )

    config = raw.setdefault("config", {})
    if not isinstance(config, dict):
        raise BuildProfileError(
            f"Profile 'config' must be a mapping to carry the 'connector' shorthand "
            f"(got {type(config).__name__})"
        )
    config[CONNECTOR_CONFIG_KEY] = value
    return raw


def render_served_models_error(
    delta: Mapping[str, Any], resolved: Mapping[str, Any], delta_rel: str
) -> FacilityBuildError | None:
    """Refuse a render's served-model list on a render served by a container.

    A render's ``simulation.models`` selects what its simulator in process
    runs. A render whose default target is a VA instance (``va`` or
    ``standin``) reached over the network is served by the deployment's
    container, which serves one list: the deployment render's. A list in the
    delta would silently not apply.

    Args:
        delta: The layer as read, before the merge.
        resolved: The delta merged over its root profile.
        delta_rel: The delta's path relative to the profile root.

    Returns:
        The ``profile-invalid`` stop, or ``None`` when the delta leaves the key
        alone or the render's default target is not a VA instance.
    """
    simulation = _expand_dotted(delta.get("config")).get("simulation")
    if not (isinstance(simulation, dict) and "models" in simulation):
        return None
    control_system = _expand_dotted(resolved.get("config")).get("control_system")
    section = dict(control_system) if isinstance(control_system, dict) else {}
    shorthand = resolved.get(CONNECTOR_PROFILE_KEY)
    if isinstance(shorthand, str) and shorthand.strip():
        section["type"] = shorthand.strip()
    target = default_target(section)
    if target not in (TARGET_VA, TARGET_STANDIN):
        return None
    try:
        if not talks_to_network(section):
            return None
    except ValueError:
        return None
    return FacilityBuildError(
        "profile-invalid",
        delta_rel,
        [delta_rel],
        f"remove `{SIMULATION_MODELS_KEY}` from {delta_rel}",
        record_kind="path",
        detail=(
            f"a render on the `{target}` target sets `{SIMULATION_MODELS_KEY}`, and that "
            f"target serves the deployment's list"
        ),
    )


def _apply_port_base_shorthand(raw: dict[str, Any]) -> dict[str, Any]:
    """Fold a top-level ``port_base:`` shorthand into the ``config:`` block.

    Applied beside :func:`_apply_connector_shorthand` on both entry paths
    (CLI-layer merge and parse), for the same reason: no path a profile can
    arrive by may carry the shorthand and have it silently ignored. Idempotent:
    a mapping without the key is returned unchanged.

    The value is range-checked through
    :func:`~osprey.port_layout.resolve_port_base` — the resolver every runtime
    consumer uses — so a base whose thousand-port block cannot exist fails the
    parse with the layout's own refusal rather than surfacing at deploy.

    Args:
        raw: Raw profile mapping, mutated in place like the connector
            shorthand it sits beside.

    Returns:
        The same mapping, with the shorthand consumed.

    Raises:
        BuildProfileError: If the value is not an in-range integer, or
            ``config:`` is not a mapping to fold it into.
    """
    if PORT_BASE_PROFILE_KEY not in raw:
        return raw

    value = raw.pop(PORT_BASE_PROFILE_KEY)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BuildProfileError(
            f"Profile key 'port_base' must be an integer port base (got {value!r}) "
            "— e.g. port_base: 42000."
        )
    try:
        resolve_port_base({"deployment": {"port_base": value}})
    except ValueError as exc:
        raise BuildProfileError(f"Profile key 'port_base': {exc}") from exc

    config = raw.setdefault("config", {})
    if not isinstance(config, dict):
        raise BuildProfileError(
            f"Profile 'config' must be a mapping to carry the 'port_base' shorthand "
            f"(got {type(config).__name__})"
        )
    config[PORT_BASE_CONFIG_KEY] = value
    return raw


def _block(raw: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Read one block-shaped key, reading a present-but-empty one as ``{}``.

    A block written with nothing under it — every entry commented out — parses
    to ``None``, and its author means "nothing here", exactly as omitting the
    key does. The selection keys (``hooks``, ``web_panels``, ...) get the same
    flattening from :func:`~.build_profile_document._normalize_empty_collections`
    before any merge; the blocks are deliberately left out of that pass, so this
    is where their empty spelling is narrowed, at the one reader each has.

    Without this, ``None`` reaches a ``.items()`` or ``.get()`` and dies with a
    bare ``TypeError`` far from the profile that caused it. ``or {}`` is
    deliberately not used: it would also swallow a value of the *wrong* shape,
    which the validator must still see.

    Args:
        raw: The profile mapping being parsed.
        key: The block key to read.

    Returns:
        The key's value, or ``{}`` when the key is absent or empty.
    """
    value = raw.get(key)
    return {} if value is None else value


def _config_server_definitions(raw: dict[str, Any]) -> dict[str, Any]:
    """``config:``'s ``claude_code.servers`` tree, whichever spelling addressed it."""
    claude_code = _expand_dotted(raw.get("config")).get("claude_code")
    servers = claude_code.get("servers") if isinstance(claude_code, dict) else None
    return servers if isinstance(servers, dict) else {}


def _refuse_second_server_spelling(name: str, config_servers: dict[str, Any]) -> None:
    """Refuse a server defined both in ``mcp_servers`` and in ``config:``.

    ``claude_code.servers.<name>`` is where the build persists a profile
    server, so a definition key there (anything ``mcp_servers`` takes) is the
    same server spelled twice, and which one the render keeps would depend on
    write order. An ``enabled`` switch alone is not a definition.
    """
    entry = config_servers.get(name)
    if not isinstance(entry, dict):
        return
    spelled = sorted(k for k in entry if k in _KNOWN_MCP_SERVER_KEYS)
    if spelled:
        raise BuildProfileError(
            f"MCP server '{name}' is defined under both `mcp_servers.{name}` and "
            f"`config: claude_code.servers.{name}` ({', '.join(spelled)}), two "
            f"spellings of one server. Keep `mcp_servers.{name}` only."
        )


#: The keys of a ``config: claude_code.servers.<name>`` entry: a server's
#: definition, the switch that turns it on or off, the framework server it is a
#: second instance of, and the address block the build persists.
_CONFIG_SERVER_KEYS = _KNOWN_MCP_SERVER_KEYS | {"enabled", "extends", "network"}


def _refuse_unknown_server_keys(
    name: str,
    sdef: dict[str, Any],
    where: str | None = None,
    known: frozenset[str] = _KNOWN_MCP_SERVER_KEYS,
) -> None:
    """Refuse a key a server entry does not define, naming the closest known one.

    Args:
        name: The server's name.
        sdef: Its entry.
        where: The entry's key path; default ``mcp_servers.<name>``.
        known: The keys the entry may spell.
    """
    where = where or f"mcp_servers.{name}"
    for key in sdef:
        if key in known:
            continue
        close = difflib.get_close_matches(str(key), sorted(known), n=1)
        hint = f" (did you mean '{close[0]}'?)" if close else ""
        raise BuildProfileError(
            f"MCP server '{name}' (`{where}`) has unknown key '{key}'{hint}. Rename or "
            f"delete it; known keys: {', '.join(sorted(known))}"
        )


def refuse_config_server_spellings(raw: Mapping[str, Any], source: str) -> None:
    """Refuse what ``mcp_servers.<name>`` refuses, spelled under ``config: claude_code.servers``.

    A server spelled there is rendered as one declared in ``mcp_servers``, so
    an unknown key — a ``write:`` for ``writes:`` gates nothing — and a retired
    hook preset are refused here too, naming the key path the profile holds.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such spelling.
    """
    from osprey.registry.mcp import hook_preset_refusal

    if not isinstance(raw, dict):
        return
    for name, spec in _config_server_definitions(raw).items():
        if not isinstance(spec, dict):
            continue
        where = f"config.claude_code.servers.{name}"
        try:
            _refuse_unknown_server_keys(str(name), spec, where, _CONFIG_SERVER_KEYS)
        except BuildProfileError as refused:
            raise BuildProfileError(f"{source}: {refused}") from None
        hooks = spec.get("hooks")
        presets = hooks.get("pre_tool_use") if isinstance(hooks, dict) else None
        if isinstance(presets, list):
            refusal = hook_preset_refusal(str(name), presets)
            if refusal is not None:
                raise BuildProfileError(f"{source} (`{where}`): {refusal}")


def _parse_server_hooks(name: str, hooks: Any) -> dict[str, list[str]]:
    """``mcp_servers.<name>.hooks``: ``{pre_tool_use: [<preset>, ...]}`` or absent."""
    if hooks is None:
        return {}
    if not isinstance(hooks, dict):
        raise BuildProfileError(
            f"MCP server '{name}' hooks must be a mapping like "
            f"{{pre_tool_use: [<preset>, ...]}} (got {type(hooks).__name__})"
        )
    parsed: dict[str, list[str]] = {}
    for event, presets in hooks.items():
        if event not in _KNOWN_MCP_SERVER_HOOK_EVENTS:
            raise BuildProfileError(
                f"MCP server '{name}' hooks has unknown event {event!r}; known: "
                f"{', '.join(sorted(_KNOWN_MCP_SERVER_HOOK_EVENTS))}"
            )
        if not isinstance(presets, list) or not all(isinstance(p, str) for p in presets):
            raise BuildProfileError(
                f"MCP server '{name}' hooks.{event} must be a list of preset names "
                f"(got {presets!r})"
            )
        parsed[event] = list(presets)
    from osprey.registry.mcp import hook_preset_refusal

    refusal = hook_preset_refusal(name, parsed.get("pre_tool_use", []))
    if refusal is not None:
        raise BuildProfileError(refusal)
    return parsed


def _parse_server_writes(name: str, writes: Any) -> list[str] | None:
    """``mcp_servers.<name>.writes``: bare tool names, validated as written (CC-5).

    The build never asks the server for its tool list: a name the server does
    not serve is the facility's to fix, and nothing here can tell it apart.
    """
    if writes is None:
        return None
    if not isinstance(writes, list):
        raise BuildProfileError(
            f"MCP server '{name}' writes must be a list of bare tool names "
            f"(got {type(writes).__name__})"
        )
    seen: set[str] = set()
    for tool in writes:
        if not isinstance(tool, str):
            raise BuildProfileError(
                f"MCP server '{name}' writes entry {tool!r} is not a string; list bare tool names"
            )
        if tool.startswith("mcp__"):
            raise BuildProfileError(
                f"MCP server '{name}' writes entry {tool!r} carries the mcp__ "
                "prefix; list the bare tool name the server serves"
            )
        if not _BARE_TOOL_NAME.fullmatch(tool):
            raise BuildProfileError(
                f"MCP server '{name}' writes entry {tool!r} is not a bare tool name "
                "(letters, digits, '_' and '-' only); wildcards and regexes are refused"
            )
        if tool in seen:
            raise BuildProfileError(f"MCP server '{name}' writes lists {tool!r} more than once")
        seen.add(tool)
    return list(writes)


def _parse_server_confirms(
    name: str, confirms: Any, app: str | None, writes: list[str] | None
) -> list[str] | None:
    """``mcp_servers.<name>.confirms``: an application server's confirm tools, bare names.

    The build projects the key from an application's ``tools.confirm``; a
    server that names no application may not carry it, because only an
    application's declaration says how such a call is put to a person.
    """
    if confirms is None:
        return None
    if app is None:
        raise BuildProfileError(
            f"MCP server '{name}' confirms is an application server's key: the build "
            "projects it from an application's tools.confirm; remove it"
        )
    if not isinstance(confirms, list):
        raise BuildProfileError(
            f"MCP server '{name}' confirms must be a list of bare tool names "
            f"(got {type(confirms).__name__})"
        )
    seen: set[str] = set()
    for tool in confirms:
        if (
            not isinstance(tool, str)
            or tool.startswith("mcp__")
            or not _BARE_TOOL_NAME.fullmatch(tool)
        ):
            raise BuildProfileError(
                f"MCP server '{name}' confirms entry {tool!r} is not a bare tool name"
            )
        if tool in seen or tool in (writes or ()):
            raise BuildProfileError(
                f"MCP server '{name}' confirms lists {tool!r} twice or beside writes; a "
                "tool is a write or a confirm tool, never both"
            )
        seen.add(tool)
    return list(confirms)


def _parse_server_projection(name: str, sdef: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """``mcp_servers.<name>.{condition, app}``: a non-empty string and an application name."""
    from osprey.apps.manifest import APP_NAME_PATTERN

    condition = sdef.get("condition")
    if condition is not None and not (isinstance(condition, str) and condition):
        raise BuildProfileError(
            f"MCP server '{name}' condition must be a non-empty string naming a render "
            f"context key (got {condition!r})"
        )
    app = sdef.get("app")
    if app is not None and not (isinstance(app, str) and re.fullmatch(APP_NAME_PATTERN, app)):
        raise BuildProfileError(
            f"MCP server '{name}' app must be an application name ([a-z0-9-]+) (got {app!r})"
        )
    return condition, app


def _parse_profile(raw: dict[str, Any]) -> BuildProfile:
    """Parse raw YAML dict into a BuildProfile.

    A present-but-empty selection key is flattened here as well as in the
    document pass: the document pass flattens it before the merge, and this
    pass flattens it for a hand-assembled mapping that never went through one.

    Raises:
        BuildProfileError: If the profile is malformed.
        FacilityBuildError: ``profile-invalid`` for a retired tier key, an
            unusable simulation tick, fast period or start set, or a limits database path
            the profile states.
    """
    _normalize_empty_collections(raw)
    _reject_unknown_keys(raw)
    _raise_app_block_problems(raw, "the profile")
    drop_retired_default_panel(raw)
    _check_simulation_periods(raw)
    _check_default_scenarios(raw)
    _check_limits_database_path(raw)
    _apply_connector_shorthand(raw)
    _apply_port_base_shorthand(raw)
    mcp_servers: dict[str, McpServerDef] = {}
    config_servers = _config_server_definitions(raw)
    for name, sdef in _block(raw, "mcp_servers").items():
        if not isinstance(sdef, dict):
            raise BuildProfileError(f"MCP server '{name}' must be a mapping")
        _refuse_second_server_spelling(name, config_servers)
        _refuse_unknown_server_keys(name, sdef)
        hooks = _parse_server_hooks(name, sdef.get("hooks"))
        writes = _parse_server_writes(name, sdef.get("writes"))
        condition, app = _parse_server_projection(name, sdef)
        confirms = _parse_server_confirms(name, sdef.get("confirms"), app, writes)
        perms = sdef.get("permissions", {})
        url = sdef.get("url")
        command = sdef.get("command", "")
        port = sdef.get("port")
        if port is not None and (
            not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535)
        ):
            raise BuildProfileError(
                f"MCP server '{name}' port must be an integer in 1..65535 (got {port!r})"
            )
        if url and command:
            raise BuildProfileError(
                f"MCP server '{name}' has both 'command' and 'url' — use one or the other"
            )
        transport = sdef.get("transport", "http")
        if transport not in ("http", "sse"):
            raise BuildProfileError(
                f"MCP server '{name}' transport must be 'http' or 'sse' (got {transport!r})"
            )
        if "transport" in sdef and command:
            raise BuildProfileError(
                f"MCP server '{name}' declares 'transport' with 'command' — stdio "
                "servers have no transport choice"
            )
        if transport == "sse" and not url:
            # The port-derived URL below is a streamable-HTTP /mcp endpoint;
            # an SSE server must spell out where its event stream lives.
            raise BuildProfileError(
                f"MCP server '{name}' transport 'sse' requires an explicit 'url'"
            )
        if port is not None and command:
            raise BuildProfileError(
                f"MCP server '{name}' has both 'command' and 'port' — stdio servers cannot declare a port"
            )
        # Derive url from port when only port is set (HTTP host-published service).
        # Web terminals run host-networked, so localhost is the right host for .mcp.json.
        if port is not None and not url:
            url = f"http://localhost:{port}/mcp"
        if not url and not command:
            raise BuildProfileError(f"MCP server '{name}' must have either 'command' or 'url'")
        mcp_servers[name] = McpServerDef(
            command=command,
            args=sdef.get("args", []),
            env=sdef.get("env", {}),
            permissions={
                "allow": perms.get("allow", []),
                "ask": perms.get("ask", []),
            },
            url=url,
            transport=transport,
            port=port,
            hooks=hooks,
            writes=writes,
            condition=condition,
            app=app,
            confirms=confirms,
        )

    services: dict[str, ServiceDef] = {}
    for name, sdef in _block(raw, "services").items():
        if not isinstance(sdef, dict):
            raise BuildProfileError(f"Service '{name}' must be a mapping")
        services[name] = ServiceDef(
            template=sdef.get("template", ""),
            config=sdef.get("config", {}),
        )

    lifecycle_raw = _block(raw, "lifecycle")
    lifecycle = LifecycleConfig(
        pre_build=[LifecycleStep(**s) for s in lifecycle_raw.get("pre_build", [])],
        post_build=[LifecycleStep(**s) for s in lifecycle_raw.get("post_build", [])],
        validate=[LifecycleStep(**s) for s in lifecycle_raw.get("validate", [])],
    )

    env_raw = _block(raw, "env")
    _reject_unknown_block_keys(env_raw, _KNOWN_ENV_KEYS, "env")
    env = EnvConfig(
        required=env_raw.get("required", []),
        pinned=env_raw.get("pinned", []),
        defaults=env_raw.get("defaults", {}),
    )

    environment = _parse_environment(raw)

    dependencies = raw.get("dependencies", [])

    # Resolved ONCE, here, and handed to every block below. The layout's rule is
    # that a port comes from the base the deployment actually resolved, so an
    # unspelled port key cannot fall back to the dataclass default: those are
    # computed at the layout's own base and would bake 10010 into a deployment
    # that asked for 20000, leaving the rendered config disagreeing with the
    # compose templates that derive from `osprey_ports`.
    port_base = _profile_port_base(raw)
    config_image_platform(raw.get("config"))

    dispatch_raw = raw.get("dispatch")
    dispatch = None
    if dispatch_raw is not None:
        if not isinstance(dispatch_raw, dict):
            raise BuildProfileError("Profile 'dispatch' must be a mapping")
        # Checked on the merged block, like bluesky's: parents, -O layers and
        # --set pairs are all folded in by the time the parser runs.
        _reject_unknown_block_keys(dispatch_raw, _KNOWN_DISPATCH_KEYS, "dispatch")
        max_turns = dispatch_raw.get("max_turns", DispatchConfig.max_turns)
        if not is_positive_int(max_turns):
            raise BuildProfileError(
                f"dispatch.max_turns must be an integer >= 1 (got {max_turns!r})"
            )
        dispatch = DispatchConfig(
            triggers=dispatch_raw.get("triggers", ""),
            worker_count=dispatch_raw.get("worker_count", DispatchConfig.worker_count),
            workspace_mode=dispatch_raw.get("workspace_mode", DispatchConfig.workspace_mode),
            max_concurrent_runs=dispatch_raw.get(
                "max_concurrent_runs", DEFAULT_MAX_CONCURRENT_RUNS
            ),
            max_queue_depth=dispatch_raw.get("max_queue_depth", DEFAULT_MAX_QUEUE_DEPTH),
            dispatcher_port=dispatch_raw.get(
                "dispatcher_port", default_port("dispatcher", base=port_base)
            ),
            worker_port_base=dispatch_raw.get(
                "worker_port_base", default_port("worker", 1, base=port_base)
            ),
            worker_port_stride=dispatch_raw.get(
                "worker_port_stride", DispatchConfig.worker_port_stride
            ),
            transport=dispatch_raw.get("transport", DispatchConfig.transport),
            bus_port=dispatch_raw.get("bus_port", default_port("dispatch_bus", base=port_base)),
            timeout_sec=dispatch_raw.get("timeout_sec", DispatchConfig.timeout_sec),
            inactivity_sec=dispatch_raw.get("inactivity_sec", DispatchConfig.inactivity_sec),
            max_turns=max_turns,
            channel_strip_prefix=dispatch_raw.get(
                "channel_strip_prefix", DispatchConfig.channel_strip_prefix
            ),
            network=dispatch_raw.get("network", DispatchConfig.network),
            env=dispatch_raw.get("env", []),
            tier=dispatch_raw.get("tier"),
        )

    bluesky_raw = raw.get("bluesky")
    bluesky = None
    if bluesky_raw is not None:
        if not isinstance(bluesky_raw, dict):
            raise BuildProfileError("Profile 'bluesky' must be a mapping")
        # Checked on the merged block: extends parents, -O layers and --set
        # pairs have all been folded in by the time the parser runs, so a key
        # a parent declares is not an unknown key seen from its child.
        _reject_unknown_block_keys(bluesky_raw, _KNOWN_BLUESKY_KEYS, "bluesky")
        excluded_plans = bluesky_raw.get("excluded_plans", [])
        if not isinstance(excluded_plans, list) or not all(
            isinstance(p, str) for p in excluded_plans
        ):
            raise BuildProfileError(
                "bluesky.excluded_plans must be a list of plan-name strings "
                f"(got {excluded_plans!r})"
            )
        device_page_size = bluesky_raw.get("device_page_size", BlueskyConfig.device_page_size)
        if not is_positive_int(device_page_size):
            raise BuildProfileError(
                f"bluesky.device_page_size must be an integer >= 1 (got {device_page_size!r})"
            )
        settle_timeout_s = bluesky_raw.get("settle_timeout_s", BlueskyConfig.settle_timeout_s)
        if (
            not isinstance(settle_timeout_s, int | float)
            or isinstance(settle_timeout_s, bool)
            or settle_timeout_s <= 0
        ):
            raise BuildProfileError(
                f"bluesky.settle_timeout_s must be a number > 0 (got {settle_timeout_s!r})"
            )
        live_max_runs = bluesky_raw.get("live_max_runs", BlueskyConfig.live_max_runs)
        if not is_positive_int(live_max_runs):
            raise BuildProfileError(
                f"bluesky.live_max_runs must be an integer >= 1 (got {live_max_runs!r})"
            )
        live_max_bytes_per_run = bluesky_raw.get(
            "live_max_bytes_per_run", BlueskyConfig.live_max_bytes_per_run
        )
        if not is_positive_int(live_max_bytes_per_run):
            raise BuildProfileError(
                "bluesky.live_max_bytes_per_run must be an integer >= 1 "
                f"(got {live_max_bytes_per_run!r})"
            )
        settle_tolerance = bluesky_raw.get("settle_tolerance", BlueskyConfig.settle_tolerance)
        if (
            not isinstance(settle_tolerance, int | float)
            or isinstance(settle_tolerance, bool)
            or settle_tolerance < 0
        ):
            raise BuildProfileError(
                f"bluesky.settle_tolerance must be a number >= 0 (got {settle_tolerance!r})"
            )
        external_raw = bluesky_raw.get("external")
        external = None
        if external_raw is not None:
            if not isinstance(external_raw, dict):
                raise BuildProfileError("bluesky.external must be a mapping")
            _reject_unknown_block_keys(
                external_raw, _KNOWN_BLUESKY_EXTERNAL_KEYS, "bluesky.external"
            )
            parameter_schemas = external_raw.get("parameter_schemas", {})
            if not isinstance(parameter_schemas, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in parameter_schemas.items()
            ):
                raise BuildProfileError(
                    "bluesky.external.parameter_schemas must map "
                    "'<plan>.<parameter>' strings to schema-file path strings "
                    f"(got {parameter_schemas!r})"
                )
            external = BlueskyExternalConfig(
                zmq_control_addr=external_raw.get("zmq_control_addr", ""),
                zmq_public_key_env=external_raw.get("zmq_public_key_env"),
                insecure_plaintext=bool(external_raw.get("insecure_plaintext", False)),
                tiled_uri=external_raw.get("tiled_uri"),
                tiled_api_key_env=external_raw.get("tiled_api_key_env"),
                parameter_schemas=dict(parameter_schemas),
            )
        bluesky = BlueskyConfig(
            port=bluesky_raw.get("port", default_port("bluesky", base=port_base)),
            tiled_enabled=bluesky_raw.get("tiled_enabled", False),
            tiled_port=bluesky_raw.get("tiled_port", default_port("tiled", base=port_base)),
            second_lane=bool(bluesky_raw.get("second_lane", False)),
            plan_dir=bluesky_raw.get("plan_dir"),
            excluded_plans=excluded_plans,
            device_page_size=device_page_size,
            settle_timeout_s=float(settle_timeout_s),
            settle_tolerance=float(settle_tolerance),
            live_max_runs=live_max_runs,
            live_max_bytes_per_run=live_max_bytes_per_run,
            external=external,
        )

    va_raw = raw.get("virtual_accelerator")
    virtual_accelerator = None
    if va_raw is not None:
        if not isinstance(va_raw, dict):
            raise BuildProfileError("Profile 'virtual_accelerator' must be a mapping")
        if "live_standin" in va_raw:
            raise BuildProfileError(
                "virtual_accelerator.live_standin is now virtual_accelerator.standin; "
                "rename the key."
            )
        _reject_unknown_block_keys(va_raw, _KNOWN_VA_KEYS, "virtual_accelerator")
        virtual_accelerator = VAConfig(
            port=va_raw.get("port", VAConfig.port),
            standin=_parse_standin(va_raw.get("standin"), port_base),
            pva_port=va_raw.get("pva_port"),
        )

    bluesky_web_raw = raw.get("bluesky_web")
    bluesky_web = None
    if bluesky_web_raw is not None:
        if not isinstance(bluesky_web_raw, dict):
            raise BuildProfileError("Profile 'bluesky_web' must be a mapping")
        bluesky_web = BlueskyWebConfig(
            port=bluesky_web_raw.get("port", default_port("bluesky_web", base=port_base)),
        )

    optimizer = _parse_optimizer(raw.get("optimizer"), port_base)

    optimizer_web_raw = raw.get("optimizer_web")
    optimizer_web = None
    if optimizer_web_raw is not None:
        if not isinstance(optimizer_web_raw, dict):
            raise BuildProfileError("Profile 'optimizer_web' must be a mapping")
        _reject_unknown_block_keys(optimizer_web_raw, _KNOWN_OPTIMIZER_WEB_KEYS, "optimizer_web")
        optimizer_web = OptimizerWebConfig(
            port=optimizer_web_raw.get("port", default_port("optimizer_web", base=port_base)),
        )

    change_proposals_raw = raw.get("change_proposals")
    change_proposals = None
    if change_proposals_raw is not None:
        if not isinstance(change_proposals_raw, dict):
            raise BuildProfileError("Profile 'change_proposals' must be a mapping")
        _reject_unknown_block_keys(
            change_proposals_raw, _KNOWN_CHANGE_PROPOSALS_KEYS, "change_proposals"
        )
        change_proposals = ChangeProposalsConfig(
            port=change_proposals_raw.get("port", default_port("change_proposals", base=port_base)),
        )

    nextcloud_bridge_raw = raw.get("nextcloud_bridge")
    nextcloud_bridge = None
    if nextcloud_bridge_raw is not None:
        if not isinstance(nextcloud_bridge_raw, dict):
            raise BuildProfileError("Profile 'nextcloud_bridge' must be a mapping")
        mentions = nextcloud_bridge_raw.get("mentions", True)
        if not isinstance(mentions, bool):
            raise BuildProfileError("Profile 'nextcloud_bridge.mentions' must be true or false")
        nextcloud_bridge = NextcloudBridgeProfileConfig(
            trigger=nextcloud_bridge_raw.get("trigger", "nextcloud-question"),
            mentions=mentions,
        )

    gchat_bridge_raw = raw.get("gchat_bridge")
    gchat_bridge = None
    if gchat_bridge_raw is not None:
        if not isinstance(gchat_bridge_raw, dict):
            raise BuildProfileError("Profile 'gchat_bridge' must be a mapping")
        mentions = gchat_bridge_raw.get("mentions", True)
        if not isinstance(mentions, bool):
            raise BuildProfileError("Profile 'gchat_bridge.mentions' must be true or false")
        progress_card = gchat_bridge_raw.get("progress_card", True)
        if not isinstance(progress_card, bool):
            raise BuildProfileError("Profile 'gchat_bridge.progress_card' must be true or false")
        gchat_bridge = GChatBridgeProfileConfig(
            trigger=gchat_bridge_raw.get("trigger", "gchat-question"),
            mentions=mentions,
            progress_card=progress_card,
        )

    teams_bridge_raw = raw.get("teams_bridge")
    teams_bridge = None
    if teams_bridge_raw is not None:
        if not isinstance(teams_bridge_raw, dict):
            raise BuildProfileError("Profile 'teams_bridge' must be a mapping")
        mentions = teams_bridge_raw.get("mentions", True)
        if not isinstance(mentions, bool):
            raise BuildProfileError("Profile 'teams_bridge.mentions' must be true or false")
        teams_bridge = TeamsBridgeProfileConfig(
            trigger=teams_bridge_raw.get("trigger", "teams-question"),
            mentions=mentions,
        )

    slack_bridge_raw = raw.get("slack_bridge")
    slack_bridge = None
    if slack_bridge_raw is not None:
        if not isinstance(slack_bridge_raw, dict):
            raise BuildProfileError("Profile 'slack_bridge' must be a mapping")
        mentions = slack_bridge_raw.get("mentions", True)
        if not isinstance(mentions, bool):
            raise BuildProfileError("Profile 'slack_bridge.mentions' must be true or false")
        slack_bridge = SlackBridgeProfileConfig(
            trigger=slack_bridge_raw.get("trigger", "slack-question"),
            mentions=mentions,
        )

    provenance_raw = raw.get("provenance")
    provenance = None
    if provenance_raw is not None:
        if not isinstance(provenance_raw, dict):
            raise BuildProfileError("Profile 'provenance' must be a mapping")
        missing = [key for key in ("preset", "preset_hash") if not provenance_raw.get(key)]
        if missing:
            raise BuildProfileError(
                f"Profile 'provenance' is missing {', '.join(missing)}. It is written by "
                f"`osprey init` and records what the profile was materialized from; "
                f"drop the block rather than half-filling it."
            )
        _reject_unknown_block_keys(provenance_raw, _KNOWN_PROVENANCE_KEYS, "provenance")
        provenance = ProfileProvenance(
            preset=str(provenance_raw["preset"]),
            preset_hash=str(provenance_raw["preset_hash"]),
            # Not in the required set above: a profile emitted before the
            # provider catalog became a sibling file has no stamp for it, and
            # the reader of an absent stamp simply draws no catalog note.
            providers_hash=str(provenance_raw.get("providers_hash") or ""),
        )

    # A `config:` key present but empty — every entry commented out, say —
    # parses to None, and an empty block means exactly "no config entries".
    # Narrowed to None on purpose: `or {}` would swallow an empty LIST too, and
    # a list is a real mistake that `BuildProfile.validate()` rejects by name.
    config_raw = raw.get("config")
    config = {} if config_raw is None else config_raw
    # Checked on the fully-resolved block, like the bluesky/dispatch shapes
    # above: every layer has been folded in by the time the parser runs, so a
    # spelling a preset or an `extends` parent contributes is visible here.
    # Ambiguity first, then shape — a block spelling `claude_code` both ways has
    # no single permissions list to check the shape of.
    _reject_mixed_claude_code_spellings(config)
    _reject_permission_list_shapes(config)
    refuse_retired_config_keys(config)
    reject_unknown_closed_config_keys(config)
    if isinstance(config, dict):
        try:
            refuse_renamed_timeout_keys(config)
        except ValueError as exc:
            raise BuildProfileError(f"The profile's config: block: {exc}") from exc

    return BuildProfile(
        name=raw.get("name", ""),
        project_name=raw.get("project_name"),
        machine=raw.get("machine"),
        deploy=parse_deploy_block(raw),
        deploy_services=raw.get("deploy_services", True),
        provider=raw.get("provider"),
        model=raw.get("model"),
        channel_finder_mode=raw.get("channel_finder_mode"),
        config=config,
        mcp_servers=mcp_servers,
        services=services,
        lifecycle=lifecycle,
        env=env,
        environment=environment,
        dependencies=dependencies,
        osprey_install=raw.get("osprey_install", "local"),
        python_env=raw.get("python_env", "project"),
        hooks=raw.get("hooks", []),
        skills=raw.get("skills", []),
        agents=raw.get("agents", []),
        output_styles=raw.get("output_styles", []),
        web_panels=raw.get("web_panels", []),
        default_panel=raw.get("default_panel"),
        panel_presets=raw.get("panel_presets", {}),
        artifact_server=_block(raw, "artifact_server"),
        dispatch=dispatch,
        bluesky=bluesky,
        virtual_accelerator=virtual_accelerator,
        bluesky_web=bluesky_web,
        optimizer=optimizer,
        optimizer_web=optimizer_web,
        change_proposals=change_proposals,
        nextcloud_bridge=nextcloud_bridge,
        gchat_bridge=gchat_bridge,
        teams_bridge=teams_bridge,
        slack_bridge=slack_bridge,
        va_archiver=parse_va_archiver_block(raw, base=port_base),
        agent_record=parse_agent_record_block(
            raw, base=port_base, base_registry=config_base_registry(raw.get("config"))
        ),
        watchdogs=_block(raw, "watchdogs"),
        provenance=provenance,
        apps=_parse_apps(raw),
        lists=raw.get("lists") or DEFAULT_LISTS_MODE,
    )
