"""What one person file may lay over that person's access level, judged before any render.

A person file ``users/<p>.yml`` sets per-action approval choices
(``approval.tools.<tool>: refuse | always | skip``) and turns on skills the access level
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

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey.settings_changes.judge import (
    Fault,
    Refusal,
    person_choice_registry_fault,
    person_choice_render_fault,
    person_skill_fault,
)
from osprey.settings_registry import Scope, SettingsRegistry
from osprey_connectors.errors import BuildProfileError

from .build_profile_document import governed_policy_tools
from .build_profile_load import LoadedProfile, PersonDocument
from .build_sources import config_leaves

if TYPE_CHECKING:
    from osprey.apps.loader import DeploymentApps

__all__ = [
    "AccessLevelApps",
    "PersonFault",
    "SETTINGS_EDITING_SKILL",
    "access_level_apps",
    "access_level_profile",
    "deployment_apps",
    "judge_person_files",
    "person_context_errors",
    "person_layer_errors",
    "person_layer_faults",
    "served_tools",
    "skill_is_shipped",
]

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
        panels: The id of every application panel the render shows, the panel a
            ``shown_when: panel`` server's ``panel:<id>`` condition names.
    """

    servers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    skills: frozenset[str] = frozenset()
    panels: frozenset[str] = frozenset()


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


def deployment_apps(repo_root: Path) -> DeploymentApps:
    """The applications of the deployment at *repo_root*, as the build reads them.

    Raises:
        BuildProfileError: When the deployment's applications are refused.
    """
    from osprey.apps.loader import check_deployment

    return check_deployment(Path(repo_root))


def access_level_apps(apps: DeploymentApps, render: str) -> AccessLevelApps:
    """The tool servers and skills the deployment's applications give the render *render*.

    Read through the same projection the build merges at render time
    (:func:`osprey.apps.projection.login_skills` and the server projection of
    :func:`osprey.apps.projection.project_login`), over the selection *apps*
    holds for the render group *render*.

    Args:
        apps: The deployment's applications
            (:func:`osprey.apps.loader.check_deployment`).
        render: The render group's name: the stem of an access level's
            ``tiers/`` file for its base group, or the derived group a card
            shown other applications is in
            (:attr:`~osprey.apps.loader.DeploymentApps.card_render`).

    Returns:
        Empty when the deployment runs no applications.
    """
    from osprey.apps.projection import _project_server, login_skills

    selection = apps.selections.get(render)
    if not apps.manifests or selection is None:
        return AccessLevelApps()
    servers: dict[str, Mapping[str, Any]] = {}
    panels: set[str] = set()
    for manifest in apps.manifests:
        shown = selection.apps.get(manifest.name)
        if shown is None or not shown.shown:
            continue
        if manifest.tools is not None:
            servers[manifest.name] = _project_server(manifest, manifest.tools)
        # A shown application's panel block is on in the render even when it is
        # hidden from the sidebar or offered to nobody.
        if manifest.panel is not None:
            panels.add(manifest.panel.id)
    skills = frozenset(skill for _app, skill in login_skills(apps.manifests, selection))
    return AccessLevelApps(servers=servers, skills=skills, panels=frozenset(panels))


def served_tools(tier_render: LoadedProfile, apps: AccessLevelApps | None = None) -> set[str]:
    """The bare tool names an enabled server of the access level exposes.

    A tool is served when an enabled server resolved from the access level's
    document — framework servers as its ``claude_code`` subtree enables them,
    the profile's own ``mcp_servers`` and the applications' servers — names
    ``mcp__<server>__<tool>`` in a pre-tool hook rule or in its permission
    allow or ask lists. A bare name several servers share is served once. A
    ``shown_when: panel`` application server counts only beside its panel: its
    ``panel:<id>`` condition is true for every panel the render shows, the
    access level's own and its applications'.
    """
    from osprey.apps.projection import PANEL_CONDITION_PREFIX
    from osprey.registry.mcp import resolve_servers

    from .build_profile_emit import effective_config_subtree
    from .build_profile_model import _classifiable_server_spec
    from .profile_card import _registry_context, _render_config
    from .templates.claude_code import _shown_panel_keys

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
    rendered = _render_config(profile)
    ctx = {**_registry_context(profile, rendered), **_shown_panel_keys(rendered)}
    if apps is not None:
        ctx.update({f"{PANEL_CONDITION_PREFIX}{panel}": True for panel in apps.panels})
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


@dataclass(frozen=True)
class PersonFault:
    """One refusal of a person file: the fault, where it is spelled, and the build's sentence.

    Attributes:
        refusal: The fault and its parameters, as the settings page's judge
            (:mod:`osprey.settings_changes.judge`) fires it for the same input.
        where: The person file's ``users/<name>.yml:<line>`` that spells it.
        sentence: The build's and ``osprey validate``'s message for it.
    """

    refusal: Refusal
    where: str
    sentence: str


def person_layer_faults(
    person: PersonDocument,
    *,
    tier_render: LoadedProfile,
    card: Any,
    registry: SettingsRegistry,
    apps: AccessLevelApps | None = None,
) -> list[PersonFault]:
    """Every fault of *person* laid over its access level; empty when it is accepted.

    The arguments are :func:`person_layer_errors`'s.

    Returns:
        One fault per refusal, config settings first in the order the file
        spells them, then skills.
    """
    level = _level_words(card)
    faults = _config_faults(person, tier_render, registry, apps, level)
    faults.extend(_skill_faults(person, tier_render, apps, level))
    return faults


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
    faults = person_layer_faults(
        person, tier_render=tier_render, card=card, registry=registry, apps=apps
    )
    return [fault.sentence for fault in faults]


def judge_person_files(
    files: Mapping[str, Path],
    web_terminals: Any,
    *,
    tier_stems: Collection[str],
    level_inputs: Callable[[str, str], tuple[LoadedProfile, AccessLevelApps]],
    card_render: Mapping[str, str] | None = None,
    roster_refused: bool = False,
    repo_root: Path | None = None,
) -> tuple[list[str], list[tuple[str, str, PersonDocument]]]:
    """Bind, read and judge every person file of a deployment.

    Each file is bound to its roster card
    (:func:`~osprey.cli.build_profile_person_binding.person_binding_errors`),
    then read and judged over its access level (:func:`person_layer_errors`)
    with what *level_inputs* returns for that level and the render group the
    person's card is in: the level's resolved document without the person, and
    what the deployment's applications add to that group — so a person shown an
    application by name is judged with it. *level_inputs* is asked once per
    level and group; when it refuses, that refusal is reported once, not once
    per person.

    Args:
        files: ``{name: path}`` of the person files to judge.
        web_terminals: The deployment's ``modules.web_terminals`` subtree.
        tier_stems: The stems of the deployment's ``tiers/`` files.
        level_inputs: ``(tier_render, apps)`` for one access level's stem and
            one of its render groups' names.
        card_render: Each roster card's render group, by card name
            (:attr:`~osprey.apps.loader.DeploymentApps.card_render`). A card
            it does not name is in its access level's base group.
        roster_refused: Whether the deployment's roster lint already refuses
            this config (see
            :func:`~osprey.cli.build_profile_person_binding.person_binding_errors`).
        repo_root: The deployment root, when *files* are all of its person
            files: the per-user text under ``agent/context/`` is judged
            against them too (:func:`person_context_errors`). ``None`` judges
            the person files alone.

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
        group_renders=set((card_render or {}).values()) - set(tier_stems),
    )
    cards = roster_cards(as_dict(web_terminals))
    if repo_root is not None:
        errors.extend(person_context_errors(repo_root, files, web_terminals))
    inputs: dict[tuple[str, str], tuple[LoadedProfile, AccessLevelApps] | str] = {}
    accepted: list[tuple[str, str, PersonDocument]] = []
    for name, level in levels.items():
        try:
            person = load_person_document(files[name])
        except BuildProfileError as e:
            errors.append(str(e))
            continue
        key = (level, (card_render or {}).get(name, level))
        if key not in inputs:
            try:
                inputs[key] = level_inputs(*key)
            except BuildProfileError as e:
                inputs[key] = str(e)
        resolved = inputs[key]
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


def person_context_errors(
    repo_root: Path, files: Mapping[str, Path], web_terminals: Any
) -> list[str]:
    """Every refusal of the per-user text under ``agent/context/``; empty when all of it builds.

    A person's own text, ``agent/context/<user>/extra.md``, is built into that
    person's render only, and a person's render exists only with a person
    file: text for a name without one would reach nobody. A shared login has
    no person file at all — several people open it — so its text belongs in
    the shared base, ``agent/context/base.md``. The retired flat
    ``agent/context/<user>.md`` and a ``<user>/skills/`` directory are refused
    with the place their content goes now.

    Judged by :func:`judge_person_files`, which ``osprey build`` and ``osprey
    validate`` both run over every person file of the deployment, so both
    refuse with these words.

    Args:
        repo_root: The deployment root.
        files: ``{name: path}`` of the deployment's person files.
        web_terminals: The deployment's ``modules.web_terminals`` subtree: it
            says whether a name is a shared login, one person's card, or
            neither.

    Returns:
        One complete message per refusal, each naming the file and the fix.
    """
    from osprey.repo_layout import display_path

    from .profile_conventions import (
        CONTEXT_BASELINE_FILENAME,
        PER_USER_CONTEXT_DIRNAME,
        PERSON_TEXT_FILENAME,
        convention_source,
    )
    from .profile_root import USERS_DIRNAME

    root = repo_root / convention_source(PER_USER_CONTEXT_DIRNAME)
    if not root.is_dir():
        return []

    def shown(*parts: str) -> str:
        return display_path(PER_USER_CONTEXT_DIRNAME, *parts)

    base = shown(CONTEXT_BASELINE_FILENAME)
    errors: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if entry.is_file():
            # The retired flat layout, for a person with a person file. Any
            # other loose file is the convention validator's to refuse: it
            # cannot tell a user's text from baseline text under another name.
            if entry.suffix == ".md" and entry.stem in files:
                errors.append(
                    f"{shown(entry.name)} is {entry.stem!r}'s text in a layout OSPREY no "
                    f"longer reads.\n  Move it to {shown(entry.stem, PERSON_TEXT_FILENAME)}"
                    f" (`osprey init --revalidate` moves it)."
                )
            continue
        if not entry.is_dir():
            continue
        name = entry.name
        person_file = f"{USERS_DIRNAME}/{name}.yml"
        if (entry / "skills").exists():
            errors.append(
                f"{shown(name, 'skills')}/ is not read: a person's skills are turned on in "
                f"their person file.\n  Name each skill under `skills:` in {person_file} "
                f"(a skill of your own goes in the deployment's skills/ directory), then "
                f"delete {shown(name, 'skills')}/."
            )
        text = shown(name, PERSON_TEXT_FILENAME)
        if not (entry / PERSON_TEXT_FILENAME).is_file() or name in files:
            continue
        kind = _login_kind(name, web_terminals)
        if kind == "shared":
            errors.append(
                f"{text} is text for {name!r}, a shared login several people open; a "
                f"shared login has no person file, and per-user text is built only into "
                f"a person's own render.\n  Move the text into {base}, the shared base "
                f"every web-terminal login reads, or into a file under agent/rules/ "
                f"whose frontmatter says `logins: [{name}]` when only this login "
                f"should read it, and delete {text}."
            )
        elif kind == "person":
            errors.append(
                f"{text} is {name!r}'s own text, but there is no person file "
                f"{person_file}, and per-user text is built only into a person's own "
                f"render.\n  Add {person_file} (it may be empty), or delete {text}."
            )
        else:
            errors.append(
                f"{text} is text for {name!r}, who is not on the web-terminal roster and "
                f"has no person file {person_file}; per-user text is built only into a "
                f"person's own render.\n  Add {name!r} to the roster with a person file "
                f"{person_file} (it may be empty), or move the text into {base}, the "
                f"shared base every web-terminal login reads, and delete {text}."
            )
    return errors


def _login_kind(name: str, web_terminals: Any) -> str:
    """``"shared"``, ``"person"`` or ``"unknown"``: what *name* is on the roster."""
    from osprey.deployment.web_terminals.roster import as_dict, entry_is_shared

    from .build_profile_person_binding import app_render_names, roster_cards

    subtree = as_dict(web_terminals)
    if name in app_render_names(web_terminals):
        return "shared"
    card = roster_cards(subtree).get(name)
    if card is None:
        return "unknown"
    if not isinstance(card, Mapping):
        return "person"
    try:
        return "shared" if entry_is_shared(dict(card)) else "person"
    except ValueError:
        return "person"


def _level_words(card: Any) -> str:
    """How a message names the person's access level."""
    tier = card.get("tier") if isinstance(card, Mapping) else None
    return f"access level `{tier}`" if isinstance(tier, str) and tier else "this access level"


#: The close of every refusal of a setting no person file may hold.
_ONLY = (
    "a person file sets only per-action approval choices "
    "(approval.tools.<tool>: refuse | always | skip) and skills."
)


def _sentence(refusal: Refusal, *, where: str, label: str, level: str) -> str:
    """The build's message for one fault of person file *label*.

    Built from the person file's ``where`` and ``label``, the access level's
    ``level`` words and the fault's parameters.
    """
    p = refusal.params
    fault = refusal.fault_id
    if p.get("safety"):
        return (
            f"{where}: `{p['key']}` {_SAFETY_REFUSALS[p['key']]}. Remove `{p['dotted']}` "
            f"from person file `{label}`; {_ONLY}"
        )
    if fault is Fault.NOT_PER_LOGIN:
        scope = None if p["scope"] is None else Scope(p["scope"])
        home = _SCOPE_HOMES.get(scope, "is not a setting OSPREY knows")  # type: ignore[arg-type]
        return (
            f"{where}: `{p['dotted']}` {home}, not for one person. Remove it from person "
            f"file `{label}`; {_ONLY}"
        )
    if fault is Fault.PER_LOGIN_CHOICE:
        return (
            f"{where}: `{p['dotted']}` is {p['value']!r}; a person's approval choice is exactly "
            f"`always` (ask first) or `skip` (run without asking), set as "
            f"approval.tools.<tool>. Set one of those in person file `{label}`, or "
            f"remove it."
        )
    if fault is Fault.FOLLOWS_WRITE_SWITCH:
        return (
            f"{where}: `{p['tool']}` is decided by the write switch (control_system.writes) "
            f"of {level}, not by an approval choice. Remove `{p['dotted']}` from person file "
            f"`{label}`."
        )
    if fault is Fault.APPROVAL_OFF:
        return (
            f"{where}: {level} runs with approval off (approval.enabled: false), so "
            f"there is no approval for `{p['tool']}` to choose. Remove `{p['dotted']}` from "
            f"person file `{label}`."
        )
    if fault is Fault.NOT_AN_ACTION:
        hint = f" Did you mean `{p['close']}`?" if p.get("close") else ""
        return (
            f"{where}: `{p['tool']}` is not an action of {level}: no tool server serves "
            f"it. Remove `{p['dotted']}` from person file `{label}`, or correct the tool "
            f"name.{hint}"
        )
    if fault is Fault.SKILL_TURNED_OFF_PER_LOGIN:
        return (
            f"{where}: `{p['skill']}` takes a skill away; a person file only turns skills "
            f"on. Remove it from person file `{label}`; turning a skill off is done for "
            f"every login of {level}, in the access level's file under tiers/."
        )
    if fault is Fault.SKILL_NOT_SHIPPED:
        return (
            f"{where}: skill `{p['skill']}` is not shipped: it is neither an OSPREY library "
            f"skill nor one of this deployment's own skills/<name>. Correct the name in "
            f"person file `{label}`, or remove it."
        )
    if fault is Fault.SKILL_NO_SETUP_DOOR:
        return (
            f"{where}: skill `{p['skill']}` edits the deployment's settings, and {level} "
            f"has no setup door (it denies the settings-editing tool). Remove it "
            f"from person file `{label}`."
        )
    if fault is Fault.SKILL_GRANTS_TOOLS:
        return (
            f"{where}: skill `{p['skill']}` grants tools of its own (`{_GRANTS_TOOLS_KEY}` "
            f"in its SKILL.md), which a person file may not add. Remove it from person "
            f"file `{label}`."
        )
    raise AssertionError(f"a person file cannot fire {fault!r}")


def _config_faults(
    person: PersonDocument,
    tier_render: LoadedProfile,
    registry: SettingsRegistry,
    apps: AccessLevelApps | None,
    level: str,
) -> list[PersonFault]:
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
    served: list[set[str]] = []

    def actions() -> set[str]:
        if not served:
            served.append(served_tools(tier_render, apps))
        return served[0]

    faults: list[PersonFault] = []
    for dotted, value in leaves.items():
        refusal = person_choice_registry_fault(registry, dotted, value) or (
            person_choice_render_fault(
                dotted, governed=governed, approval_on=approval_on, served=actions
            )
        )
        # Accepted otherwise. A choice equal to the access level's is recorded
        # and changes nothing.
        if refusal is not None:
            where = person.source(dotted)
            sentence = _sentence(refusal, where=where, label=label, level=level)
            faults.append(PersonFault(refusal, where, sentence))
    return faults


def _skill_faults(
    person: PersonDocument,
    tier_render: LoadedProfile,
    apps: AccessLevelApps | None,
    level: str,
) -> list[PersonFault]:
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
    door: list[bool] = []

    def setup_door() -> bool:
        if not door:
            door.append(_has_setup_door(profile))
        return door[0]

    faults: list[PersonFault] = []
    for entry in person.skills:
        refusal = person_skill_fault(
            entry,
            # Already on for the access level: recorded, no effect.
            carried=lambda name: (
                name in carried
                or any(each in carried for each in library_selection("skills", [name]))
            ),
            shipped=lambda name: skill_is_shipped(name, profile_dir),
            edits_settings=lambda name: (
                SETTINGS_EDITING_SKILL in library_selection("skills", [name])
            ),
            setup_door=setup_door,
            grants_tools=lambda name: _grants_tools(name, profile_dir),
        )
        if refusal is not None:
            sentence = _sentence(refusal, where=where, label=label, level=level)
            faults.append(PersonFault(refusal, where, sentence))
    return faults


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
