"""What one person file may lay over that person's access level, judged before any render.

A person file ``users/<p>.yml`` sets per-action approval choices
(``approval.tools.<tool>: always | skip``) and turns on skills the access level
lacks. Nothing else: everything a person file may not set is refused here by
name, with its line and the fix, rather than dropped. The build and ``osprey
validate`` both judge the deployment's person files through
:func:`judge_person_files`, so they print the same refusals.

The rules read the access level's resolved document, never a rendered
directory: "served" asks whether an enabled tool server of that document — the
framework's, the profile's own and the applications' the build merges at render
time — exposes the tool; "shipped" asks whether a skill is in OSPREY's library
or in the deployment's own ``skills/`` directory. A choice equal to the access
level's, or a skill it already carries, is accepted and changes nothing.

No accepted person file can reach the write switch (``control_system.writes``)
or a deployment-editing door: neither is a login-scoped setting.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from osprey.settings_registry import Scope, SettingsRegistry
from osprey_connectors.errors import BuildProfileError

from .build_profile_document import APPROVAL_TOOLS_PATH, governed_policy_tools
from .build_profile_load import LoadedProfile, PersonDocument
from .build_sources import config_leaves

__all__ = [
    "AccessLevelApps",
    "SETTINGS_EDITING_SKILL",
    "access_level_apps",
    "access_level_profile",
    "judge_person_files",
    "person_layer_errors",
    "served_tools",
    "skill_is_shipped",
]

#: The two approval choices a person may make: ask first, or run without asking.
PERSON_CHOICES: tuple[str, ...] = ("always", "skip")

#: The skill that edits the deployment's settings through the setup tool.
SETTINGS_EDITING_SKILL = "setup-mode"

#: Settings refused in a person file whatever the registry says of them: the
#: approval of the settings-editing action, and the access level's approval
#: switch and default.
_SAFETY_REFUSALS: dict[str, str] = {
    "approval.tools.setup_patch": (
        "is the approval of the settings-editing action, which only the access level decides"
    ),
    "approval.enabled": "is the access level's approval switch, which no person file changes",
    "approval.default_policy": (
        "is the access level's default approval, which no person file changes"
    ),
}

#: Leading characters that spell taking a skill away instead of turning it on.
_REMOVAL_MARKS = ("-", "!", "~")

#: The frontmatter key through which a skill grants tools of its own.
_GRANTS_TOOLS_KEY = "allowed-tools"

#: Where the registry's scope puts a refused setting, and the fix that follows.
_SCOPE_HOMES: dict[Scope, str] = {
    Scope.DEPLOYMENT: "is set once for the whole deployment, in profile.yml",
    Scope.TIER: "is set per access level, in the access level's file under tiers/",
}


@dataclass(frozen=True)
class AccessLevelApps:
    """What the deployment's applications add to one access level's render.

    Attributes:
        servers: The tool servers the build merges into the render, as profile
            ``mcp_servers`` specs keyed by server name.
        skills: The skill names the render carries from its applications.
    """

    servers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    skills: frozenset[str] = frozenset()


def access_level_profile(
    repo_root: Path, tier_file: Path, overlays: tuple[Path, ...] = ()
) -> LoadedProfile:
    """The access level's resolved document, without any person laid over it.

    Resolved as the build resolves a login file: the tier file merged over the
    deployment's profile with the same host-variant *overlays*, recording the
    deployment's provenance and preset, and without the CANOPY panel when no
    payload is staged for it.

    Args:
        repo_root: The deployment root.
        tier_file: The access level's ``tiers/<level>.yml``.
        overlays: The host-variant overlays the build applies.

    Returns:
        The same ``LoadedProfile`` the build's login render is made from.
    """
    from .build_profile import resolve_build_document
    from .build_profile_canopy import without_unstaged_panel
    from .profile_root import PROFILE_FILENAME

    host = resolve_build_document(Path(repo_root) / PROFILE_FILENAME, None, overlays).profile
    resolved = resolve_build_document(tier_file, None, overlays, track_provenance=True)
    profile = replace(resolved.profile, provenance=host.provenance)
    # Not a dataclass field, so `replace` does not carry it: set it here.
    profile.inherited_preset = host.inherited_preset
    resolved = replace(resolved, profile=profile)
    kept = without_unstaged_panel(resolved.profile, Path(repo_root))
    if kept is not resolved.profile:
        resolved = replace(resolved, profile=kept)
    return resolved


def access_level_apps(repo_root: Path, level: str) -> AccessLevelApps:
    """The tool servers and skills the deployment's applications give access level *level*.

    Read through the same projection the build merges at render time
    (:func:`osprey.apps.projection.login_skills` and the server projection of
    :func:`osprey.apps.projection.project_login`), over the selection
    :func:`osprey.apps.loader.check_deployment` makes for the login file *level*.

    Args:
        repo_root: The deployment root.
        level: The stem of the access level's ``tiers/`` file.

    Returns:
        Empty when the deployment runs no applications.
    """
    from osprey.apps.loader import check_deployment
    from osprey.apps.projection import _project_server, login_skills

    apps = check_deployment(Path(repo_root))
    selection = apps.logins.get(level)
    if not apps.manifests or selection is None:
        return AccessLevelApps()
    servers: dict[str, Mapping[str, Any]] = {}
    for manifest in apps.manifests:
        shown = selection.apps.get(manifest.name)
        if manifest.tools is not None and shown is not None and shown.shown:
            servers[manifest.name] = _project_server(manifest, manifest.tools)
    skills = frozenset(skill for _app, skill in login_skills(apps.manifests, selection))
    return AccessLevelApps(servers=servers, skills=skills)


def served_tools(tier_render: LoadedProfile, apps: AccessLevelApps | None = None) -> set[str]:
    """The bare tool names an enabled server of the access level exposes.

    A tool is served when an enabled server resolved from the access level's
    document — framework servers as its ``claude_code`` subtree enables them,
    the profile's own ``mcp_servers`` and the applications' servers — names
    ``mcp__<server>__<tool>`` in a pre-tool hook rule or in its permission
    allow or ask lists. A bare name several servers share is served once.
    """
    from osprey.registry.mcp import resolve_servers

    from .build_profile_emit import effective_config_subtree
    from .build_profile_model import _classifiable_server_spec
    from .profile_card import _registry_context, _render_config

    profile = tier_render.profile
    claude_code = effective_config_subtree(profile.config, ("claude_code",))
    spelled = claude_code.get("servers")
    specs: dict[str, Any] = dict(spelled) if isinstance(spelled, dict) else {}
    declared: dict[str, Mapping[str, Any]] = {
        name: {
            "command": name,
            "permissions": server.permissions,
            "hooks": server.hooks,
            "writes": None if server.writes is None else list(server.writes),
            "confirms": server.confirms,
            "condition": server.condition,
        }
        for name, server in (profile.mcp_servers or {}).items()
    }
    if apps is not None:
        declared.update(apps.servers)
    for name, spec in declared.items():
        # The launch command plays no part in what a server exposes; stating one
        # keeps the registry from skipping a server that spells only a url.
        specs[name] = _classifiable_server_spec({"command": name, **dict(spec)})
    ctx = _registry_context(profile, _render_config(profile))
    tools: set[str] = set()
    for server in resolve_servers({**claude_code, "servers": specs}, ctx):
        if not server["enabled"]:
            continue
        prefix = f"mcp__{server['name']}__"
        names = [rule["matcher"] for rule in server.get("hooks_pre", [])]
        names.extend(server.get("permissions_allow", []))
        names.extend(server.get("permissions_ask", []))
        names.extend(server.get("fixed_allow", []))
        for entry in names:
            tool = str(entry).removeprefix(prefix)
            if tool and not tool.startswith("mcp__") and not set("*.|()[]") & set(tool):
                tools.add(tool)
    return tools


def skill_is_shipped(entry: str, profile_dir: Path) -> bool:
    """Whether skill *entry* is one a render can carry.

    A bare name is shipped when OSPREY's skill library has it; a
    ``skills/<name>`` entry when the deployment's own ``agent/skills/<name>/SKILL.md``
    exists.
    """
    from .templates.artifact_library import list_artifacts

    return _skill_definition(entry, profile_dir) is not None or (
        "/" not in entry and entry in list_artifacts("skills")
    )


def person_layer_errors(
    person: PersonDocument,
    *,
    tier_render: LoadedProfile,
    card: Any,
    registry: SettingsRegistry,
    apps: AccessLevelApps | None = None,
) -> list[str]:
    """Every refusal of *person* laid over its access level; empty when it is accepted.

    Args:
        person: The person file, as :func:`~osprey.cli.build_profile_load.load_person_document`
            read it.
        tier_render: The access level's resolved document without the person
            (:func:`access_level_profile`, or the build's own login render entry).
        card: The person's roster card; a ``tier:`` it pins names the access
            level in the messages.
        registry: The settings registry whose scope decides what a person may set.
        apps: What the deployment's applications add to the access level
            (:func:`access_level_apps`); ``None`` when it runs none.

    Returns:
        One complete message per refusal, config settings first in the order
        the file spells them, then skills.
    """
    level = _level_words(card)
    errors = _config_errors(person, tier_render, registry, apps, level)
    errors.extend(_skill_errors(person, tier_render, apps, level))
    return errors


def judge_person_files(
    files: Mapping[str, Path],
    web_terminals: Any,
    *,
    tier_stems: Collection[str],
    level_inputs: Callable[[str], tuple[LoadedProfile, AccessLevelApps]],
    roster_refused: bool = False,
) -> tuple[list[str], list[tuple[str, str, PersonDocument]]]:
    """Bind, read and judge every person file of a deployment.

    Each file is bound to its roster card
    (:func:`~osprey.cli.build_profile_person_binding.person_binding_errors`),
    then read and judged over its access level (:func:`person_layer_errors`)
    with what *level_inputs* returns for that level: its resolved document
    without the person, and what the deployment's applications add to it.
    *level_inputs* is asked once per access level; when it refuses, that
    refusal is reported once, not once per person on the level.

    Args:
        files: ``{name: path}`` of the person files to judge.
        web_terminals: The deployment's ``modules.web_terminals`` subtree.
        tier_stems: The stems of the deployment's ``tiers/`` files.
        level_inputs: ``(tier_render, apps)`` for one access level's stem.
        roster_refused: Whether the deployment's roster lint already refuses
            this config (see
            :func:`~osprey.cli.build_profile_person_binding.person_binding_errors`).

    Returns:
        ``(errors, accepted)``: every refusal, and ``(name, access level,
        person)`` for each file that was read over a resolved access level.
    """
    from osprey.deployment.web_terminals.roster import as_dict
    from osprey.settings_registry import registry

    from .build_profile_load import load_person_document
    from .build_profile_person_binding import app_render_names, bind_person_files, roster_cards

    levels, errors = bind_person_files(
        files,
        web_terminals,
        tier_stems=tier_stems,
        app_renders=app_render_names(web_terminals),
        roster_refused=roster_refused,
    )
    cards = roster_cards(as_dict(web_terminals))
    inputs: dict[str, tuple[LoadedProfile, AccessLevelApps] | str] = {}
    accepted: list[tuple[str, str, PersonDocument]] = []
    for name, level in levels.items():
        try:
            person = load_person_document(files[name])
        except BuildProfileError as e:
            errors.append(str(e))
            continue
        if level not in inputs:
            try:
                inputs[level] = level_inputs(level)
            except BuildProfileError as e:
                inputs[level] = str(e)
        resolved = inputs[level]
        if isinstance(resolved, str):
            # The access level itself does not resolve: its refusal is the one
            # to fix, and it is reported once, not once per person on it.
            if resolved not in errors:
                errors.append(resolved)
            continue
        tier_render, apps = resolved
        errors.extend(
            person_layer_errors(
                person,
                tier_render=tier_render,
                card=cards.get(name),
                registry=registry(),
                apps=apps,
            )
        )
        accepted.append((name, level, person))
    return errors, accepted


def _level_words(card: Any) -> str:
    """How a message names the person's access level."""
    tier = card.get("tier") if isinstance(card, Mapping) else None
    return f"access level `{tier}`" if isinstance(tier, str) and tier else "this access level"


def _config_errors(
    person: PersonDocument,
    tier_render: LoadedProfile,
    registry: SettingsRegistry,
    apps: AccessLevelApps | None,
    level: str,
) -> list[str]:
    from .build_profile_emit import effective_config_subtree

    label = person.label
    leaves = config_leaves(person.config)
    if not leaves:
        return []
    approval = effective_config_subtree(tier_render.profile.config, ("approval",))
    approval_on = approval.get("enabled", True) is not False
    governed = governed_policy_tools(tier_render.document.raw)
    if apps is not None and apps.servers:
        governed = governed | governed_policy_tools({"mcp_servers": dict(apps.servers)})
    served: set[str] | None = None
    depth = len(APPROVAL_TOOLS_PATH)

    errors: list[str] = []
    for dotted, value in leaves.items():
        where = person.source(dotted)
        segments = tuple(dotted.split("."))
        safety = next(
            (
                (key, reason)
                for key, reason in _SAFETY_REFUSALS.items()
                if segments[: len(key.split("."))] == tuple(key.split("."))
            ),
            None,
        )
        if safety is not None:
            key, reason = safety
            errors.append(
                f"{where}: `{key}` {reason}. Remove `{dotted}` from person file `{label}`; "
                f"a person file sets only per-action approval choices "
                f"(approval.tools.<tool>: always | skip) and skills."
            )
            continue
        scope = registry.scope_of_path(segments)
        if scope is not Scope.LOGIN:
            home = _SCOPE_HOMES.get(scope, "is not a setting OSPREY knows")  # type: ignore[arg-type]
            errors.append(
                f"{where}: `{dotted}` {home}, not for one person. Remove it from person "
                f"file `{label}`; a person file sets only per-action approval choices "
                f"(approval.tools.<tool>: always | skip) and skills."
            )
            continue
        if (
            len(segments) != depth + 1
            or segments[:depth] != APPROVAL_TOOLS_PATH
            or not isinstance(value, str)
            or value not in PERSON_CHOICES
        ):
            errors.append(
                f"{where}: `{dotted}` is {value!r}; a person's approval choice is exactly "
                f"`always` (ask first) or `skip` (run without asking), set as "
                f"approval.tools.<tool>. Set one of those in person file `{label}`, or "
                f"remove it."
            )
            continue
        tool = segments[depth]
        if tool in governed:
            errors.append(
                f"{where}: `{tool}` is decided by the write switch (control_system.writes) "
                f"of {level}, not by an approval choice. Remove `{dotted}` from person file "
                f"`{label}`."
            )
            continue
        if not approval_on:
            errors.append(
                f"{where}: {level} runs with approval off (approval.enabled: false), so "
                f"there is no approval for `{tool}` to choose. Remove `{dotted}` from "
                f"person file `{label}`."
            )
            continue
        if served is None:
            served = served_tools(tier_render, apps)
        if tool not in served:
            close = difflib.get_close_matches(tool, sorted(served), n=1)
            hint = f" Did you mean `{close[0]}`?" if close else ""
            errors.append(
                f"{where}: `{tool}` is not an action of {level}: no tool server serves "
                f"it. Remove `{dotted}` from person file `{label}`, or correct the tool "
                f"name.{hint}"
            )
            continue
        # Accepted. A choice equal to the access level's is recorded and changes nothing.
    return errors


def _skill_errors(
    person: PersonDocument,
    tier_render: LoadedProfile,
    apps: AccessLevelApps | None,
    level: str,
) -> list[str]:
    from .profile_conventions import library_selection

    if not person.skills:
        return []
    label = person.label
    where = person.field_source("skills")
    profile = tier_render.profile
    carried = set(profile.skills or ()) | set(library_selection("skills", profile.skills or ()))
    if apps is not None:
        carried |= set(apps.skills)
    profile_dir = tier_render.profile_dir
    setup_door: bool | None = None

    errors: list[str] = []
    for entry in person.skills:
        if entry.startswith(_REMOVAL_MARKS):
            errors.append(
                f"{where}: `{entry}` takes a skill away; a person file only turns skills "
                f"on. Remove it from person file `{label}`; turning a skill off is done for "
                f"every login of {level}, in the access level's file under tiers/."
            )
            continue
        if entry in carried or any(
            name in carried for name in library_selection("skills", [entry])
        ):
            # Already on for the access level: recorded, no effect.
            continue
        if not skill_is_shipped(entry, profile_dir):
            errors.append(
                f"{where}: skill `{entry}` is not shipped: it is neither an OSPREY library "
                f"skill nor one of this deployment's own skills/<name>. Correct the name in "
                f"person file `{label}`, or remove it."
            )
            continue
        if SETTINGS_EDITING_SKILL in library_selection("skills", [entry]):
            if setup_door is None:
                setup_door = _has_setup_door(profile)
            if not setup_door:
                errors.append(
                    f"{where}: skill `{entry}` edits the deployment's settings, and {level} "
                    f"has no setup door (it denies the settings-editing tool). Remove it "
                    f"from person file `{label}`."
                )
                continue
        if _grants_tools(entry, profile_dir):
            errors.append(
                f"{where}: skill `{entry}` grants tools of its own (`{_GRANTS_TOOLS_KEY}` "
                f"in its SKILL.md), which a person file may not add. Remove it from person "
                f"file `{label}`."
            )
    return errors


def _has_setup_door(profile: Any) -> bool:
    """Whether the access level's render keeps the settings-editing tool in the agent's hands."""
    from osprey.deployment.web_terminals.roster import render_capability_document

    from .profile_conventions import is_setup_patch_capable

    config = profile.config if isinstance(profile.config, dict) else {}
    return is_setup_patch_capable(render_capability_document(config))


def _skill_definition(entry: str, profile_dir: Path) -> Path | None:
    """The ``SKILL.md`` (or its template) that defines skill *entry*, if any."""
    from .profile_conventions import convention_source, split_convention_selection
    from .templates.artifact_library import _artifact_dir

    _library, own = split_convention_selection("skills", [entry])
    if own:
        _key, _, name = own[0].partition("/")
        candidate = Path(profile_dir) / convention_source("skills") / name / "SKILL.md"
        return candidate if candidate.is_file() else None
    if "/" in entry:
        return None
    directory = _artifact_dir("skills") / entry
    for name in ("SKILL.md", "SKILL.md.j2"):
        if (directory / name).is_file():
            return directory / name
    return None


def _grants_tools(entry: str, profile_dir: Path) -> bool:
    """Whether skill *entry*'s frontmatter grants tools (``allowed-tools``)."""
    from .validate_claude_artifacts import _parse_frontmatter

    definition = _skill_definition(entry, profile_dir)
    if definition is None:
        return False
    meta = _parse_frontmatter(definition.read_text(encoding="utf-8"))
    return bool(meta and meta.get(_GRANTS_TOOLS_KEY))
