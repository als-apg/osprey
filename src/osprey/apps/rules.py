"""The rules a deployment's applications obey before anything is rendered.

:func:`validate` checks what holds for every render: each manifest on its own,
the manifests against each other, and against the names the resolved profile
and OSPREY already use. :func:`check_pins` refuses an application package that
would move a version the framework pins, before the joint resolve would fail
without naming who asked; :func:`deployment_packages` lists the packages it
reads; :func:`refuse_shadowed_packages` refuses a requirement an unlisted
directory seems to satisfy. Each collects every violation and raises one
:class:`~osprey.apps.errors.AppManifestError`, so ``osprey app check`` and
``osprey build`` report the same list.
"""

from __future__ import annotations

import dataclasses
import keyword
import posixpath
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

from osprey.apps.errors import AppManifestError, Violation
from osprey.apps.manifest import AppManifest, launch_token_env
from osprey.bluesky_tool_names import QUEUE_CONTROL_TOOLS, QUEUE_TOOLS
from osprey.utils.workspace import PROFILE_FILENAME

if TYPE_CHECKING:
    from osprey.apps.origin import AppOrigin

__all__ = [
    "HOOK_DISPATCHED_TOOLS",
    "QUEUE_TOOL_PREFIX",
    "TAKEN_PACKAGES",
    "AppSelection",
    "LoginSelection",
    "Reserved",
    "builtin_credential_names",
    "check_pins",
    "deployment_packages",
    "fixed_names",
    "framework_pins",
    "refuse_shadowed_packages",
    "reserved_tool_name",
    "shadows_installed",
    "taken_package",
    "validate",
]

#: Built-in tools the approval hook dispatches on their short name alone, whatever
#: server they come from. An application or facility tool spelled the same would
#: be read as the built-in. Restated from ``osprey_approval.py`` (a hook script this package
#: cannot import); ``tests/apps/test_manifest_rules.py`` pins them to the hook.
HOOK_DISPATCHED_TOOLS: tuple[str, ...] = (
    "execute",
    "execute_file",
    "pyaml_measure",
    "channel_write",
)

#: Import names an application's package may not take: a package so named would shadow
#: the module it is named for.
TAKEN_PACKAGES: frozenset[str] = frozenset(sys.stdlib_module_names) | {
    "osprey",
    "osprey_connectors",
}

#: The prefix that makes a tool lane-addressed: the hooks carve such tools out of
#: the posture gates (``_QUEUE_TOOL_PREFIX`` and ``_LANE_ADDRESSED_TOOL`` in
#: ``osprey_approval.py``, ``_is_lane_addressed`` in ``osprey_writes_check.py``,
#: which reads ``hook_config.json``'s ``lane_addressed_tools``). Restated from
#: ``osprey_approval.py``; the test pins the spelling to the hook.
QUEUE_TOOL_PREFIX = "queue_"

#: Every field an approval binds is spelled with this prefix; the approval itself
#: records :data:`APPROVED_TARGET`, so an entry may require it without binding it.
APPROVED_PREFIX = "approved_"
APPROVED_TARGET = "approved_target"


@dataclass(frozen=True)
class AppSelection:
    """One login's choice for one application: whether it is shown, and to whom.

    Attributes:
        shown: Whether the login's card shows the application.
        access: Who on the login sees and opens its panel, as the wire value of
            the set the build resolved (``user:`` and ``domain:`` members only);
            ``None`` when the entry spells no ``access:``, which is every user of
            the login. It never decides a write: the tier does.
        panel_hidden: Whether its panel stays off the sidebar until someone
            adds it.
    """

    shown: bool
    access: str | None = None
    panel_hidden: bool = False


@dataclass(frozen=True)
class LoginSelection:
    """What one login's render selects, built by the caller from its merged config.

    Attributes:
        audience: ``shared`` when ``shared:`` names the login or any roster card
            resolving to it is shared; ``person`` otherwise.
        apps: The login's ``apps:`` block, by application name.
        tier: The login's ``control_system.writes`` tier.
        shared_cards: The roster cards that make the audience ``shared``; empty
            for ``person``.
    """

    audience: Literal["person", "shared"]
    apps: Mapping[str, AppSelection]
    tier: Literal["never", "asked", "allowed"]
    shared_cards: tuple[str, ...]

    def arms(self, app: str) -> bool:
        """Whether this login arms *app*: shows it, under a tier that writes.

        ``asked`` and ``allowed`` both arm; which writes then need a human's
        approval, and which machine they reach, is decided per write at runtime.
        """
        selection = self.apps.get(app)
        return selection is not None and selection.shown and self.tier != "never"


@dataclass(frozen=True)
class Reserved:
    """Names an application may not take, one namespace each.

    Attributes:
        services: The resolved profile's service keys.
        panels: Its ``web.panels`` ids, built-ins included.
        servers: Its ``mcp_servers`` names.
        names: :func:`fixed_names`.
        roster_users: The ``modules.web_terminals`` roster's user names, each
            a per-user spool and state directory an audit identity may not take.
        installed: The applications installed distributions declare, by name
            (:func:`~osprey.apps.origin.installed_apps`): a deployment
            application may not take one of their names.
    """

    services: frozenset[str]
    panels: frozenset[str]
    servers: frozenset[str]
    names: frozenset[str]
    roster_users: frozenset[str] = frozenset()
    installed: Mapping[str, AppOrigin] = dataclasses.field(default_factory=dict)


@lru_cache(maxsize=1)
def fixed_names() -> frozenset[str]:
    """Names OSPREY keeps for itself whether or not a profile enables them.

    The framework's MCP server names, the built-in panel ids and OSPREY's own
    service keys. An application is also its projected server name, so one
    named like a framework server is refused even where that server is off.
    """
    from osprey.cli.build_profile_load import bundled_service_names
    from osprey.profiles.web_panels import BUILTIN_PANELS, UNIVERSAL_PANELS
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    return (
        frozenset(FRAMEWORK_SERVERS) | BUILTIN_PANELS | UNIVERSAL_PANELS | bundled_service_names()
    )


def shadows_installed(
    directories: Iterable[str], installed: Mapping[str, AppOrigin]
) -> list[Violation]:
    """Refuse each ``apps/<name>/`` directory that has an installed application's name.

    Listed or not: a name means one application in a deployment, so listing the
    directory later cannot change what the name means without a word.

    Args:
        directories: The names of the deployment's ``apps/`` directories.
        installed: The installed applications, by name.
    """
    out: list[Violation] = []
    for name in directories:
        origin = installed.get(name)
        if origin is None:
            continue
        out.append(
            Violation(
                name,
                "",
                "shadows_installed",
                f"apps/{name}/ has the name of the application {name} that "
                f"{origin.installer} installs; rename the directory and its app.yml name",
                source=f"apps/{name}/",
            )
        )
    return out


@lru_cache(maxsize=1)
def builtin_credential_names() -> frozenset[str]:
    """The environment variables OSPREY mints for its own services, lane tokens included."""
    from osprey.deployment.container_lifecycle import builtin_token_vars

    return builtin_token_vars()


def validate(
    manifests: Sequence[AppManifest],
    *,
    logins: Mapping[str, LoginSelection],
    reserved: Reserved,
) -> None:
    """Check the rules that hold for every render of the deployment.

    Args:
        manifests: Every application of the deployment.
        logins: Every login's selection, by login name.
        reserved: The names applications may not take.

    Raises:
        AppManifestError: Carrying every violation found.
    """
    found: list[Violation] = []
    seen_names: set[str] = set()
    container_owner: dict[str, str] = {}
    panel_owner: dict[str, str] = {}
    identity_owner: dict[str, str] = {}
    for manifest in manifests:
        found.extend(_check_app(manifest, reserved, container_owner, panel_owner, seen_names))
        if manifest.containers:
            found.extend(_check_audit_identity(manifest, reserved, identity_owner))
    found.extend(_check_screens_sections(manifests))
    found.extend(_check_arming(manifests, logins))
    if found:
        raise AppManifestError.from_violations(found)


def _check_arming(
    manifests: Sequence[AppManifest], logins: Mapping[str, LoginSelection]
) -> list[Violation]:
    """The rules for each application a login arms.

    An armed application with write tools needs a container that drives the
    target, or its writes reach nothing; a shared login arms no application.
    """
    out: list[Violation] = []
    for login, selection in logins.items():
        for m in manifests:
            if not selection.arms(m.name):
                continue
            writes = m.tools is not None and bool(m.tools.approval)
            if writes and not any(c.drives_target for c in m.containers.values()):
                out.append(
                    _violation(
                        m,
                        "containers",
                        "armed_drives_target",
                        f"login {login} arms {m.name}, whose write tools need a container "
                        "that sets drives_target: true",
                    )
                )
            if selection.audience == "shared":
                cards = ", ".join(selection.shared_cards) or "shared:"
                out.append(
                    Violation(
                        "",
                        f"logins.{login}",
                        "shared_login_tier",
                        f"login {login} is shared (by {cards}) and arms application {m.name}; "
                        "a shared login renders control_system.writes: never",
                    )
                )
    return out


def _check_audit_identity(
    m: AppManifest, reserved: Reserved, identity_owner: dict[str, str]
) -> list[Violation]:
    """An application's audit identity names its containers' spool and state directories.

    So it may not be a service's own identity, another application's, or a
    roster user's: each of those already writes there. An application with no
    container writes under no identity and is not checked.
    """
    from osprey.deployment.web_terminals.render import _RESERVED_AUDIT_IDENTITY_RE

    identity = m.audit_identity
    if _RESERVED_AUDIT_IDENTITY_RE.fullmatch(identity):
        rule, message = "audit_identity_reserved", f"{identity!r} is a service's own identity"
    elif identity in identity_owner:
        rule = "audit_identity_unique"
        message = f"{identity!r} is already the audit identity of {identity_owner[identity]!r}"
    elif identity in reserved.roster_users:
        rule = "audit_identity_roster"
        message = f"{identity!r} is a user of the web-terminal roster"
    else:
        identity_owner[identity] = m.name
        return []
    return [_violation(m, "audit_identity", rule, message)]


def _violation(m: AppManifest, field: str, rule: str, message: str) -> Violation:
    """A violation of *m*'s manifest, naming the file it was read from."""
    origin = m.origin
    return Violation(
        m.name, field, rule, message, source=origin.manifest_source if origin else None
    )


def _check_screens_sections(manifests: Iterable[AppManifest]) -> list[Violation]:
    """A Screens sidebar section id belongs to one application.

    The viewer keys its sidebar by the id, and one login may show every
    application of the deployment.
    """
    found: list[Violation] = []
    owner: dict[str, str] = {}
    for m in manifests:
        for index, section in enumerate(m.panel.screens_sections if m.panel else ()):
            if owner.setdefault(section.id, m.name) != m.name:
                found.append(
                    _violation(
                        m,
                        f"panel.screens_sections.{index}.id",
                        "screens_section_id_unique",
                        f"{section.id!r} is already a Screens section of application "
                        f"{owner[section.id]!r}",
                    )
                )
    return found


def _check_app(
    m: AppManifest,
    reserved: Reserved,
    container_owner: dict[str, str],
    panel_owner: dict[str, str],
    seen_names: set[str],
) -> list[Violation]:
    out: list[Violation] = []
    installed = m.origin is not None and m.origin.installed

    def refuse(field: str, rule: str, message: str) -> None:
        out.append(_violation(m, field, rule, message))

    if m.name in seen_names:
        refuse("name", "name_unique", f"another application is also named {m.name!r}")
    seen_names.add(m.name)
    if m.name in reserved.names:
        refuse("name", "reserved_name", f"{m.name!r} is a name OSPREY keeps for itself")
    if not installed:
        out.extend(shadows_installed([m.name], reserved.installed))
    elif m.origin is not None and m.origin.module is not None:
        package = m.origin.module.split(".")[0]
        if taken_package(package):
            refuse(
                "",
                "taken_package",
                f"the entry point's package {package!r} would be a keyword or shadow a "
                "standard-library or OSPREY module",
            )

    if not m.containers and m.audit_identity_spelled:
        refuse(
            "audit_identity",
            "audit_identity_container",
            "audit_identity names a container's spool; this application has none",
        )
    for key, container in m.containers.items():
        at = f"containers.{key}"
        if installed and container.image is not None:
            refuse(
                f"{at}.image",
                "installed_image_container",
                "an installed application's containers run runtime: osprey; carry an image "
                "container as a service of the deployment's profile",
            )
        if container.drives_target and container.runtime != "osprey":
            refuse(
                f"{at}.drives_target",
                "drives_target_runtime",
                "a container that drives the target runs runtime: osprey",
            )
        if container.reads_target and container.runtime != "osprey":
            refuse(
                f"{at}.reads_target",
                "reads_target_runtime",
                "a container that reads the target runs runtime: osprey",
            )
        if container.reads_target and container.drives_target:
            refuse(
                f"{at}.reads_target",
                "reads_target_drives_target",
                "a container sets one of drives_target: true or reads_target: true; "
                "one that drives the target reads it too",
            )
        if container.control_identity and not container.drives_target:
            refuse(
                f"{at}.control_identity",
                "control_identity_drives_target",
                "control_identity is for a container that sets drives_target: true",
            )
        if key in reserved.services:
            refuse(at, "container_key_unique", f"{key!r} is already a service of the profile")
        elif key in container_owner:
            refuse(
                at,
                "container_key_unique",
                f"{key!r} is already a container of application {container_owner[key]!r}",
            )
        else:
            container_owner[key] = m.name

    panel = m.panel
    if panel is not None:
        if panel.container not in m.containers:
            declared = ", ".join(m.containers) or "it declares no container"
            refuse(
                "panel.container",
                "panel_container",
                f"the panel is served by {panel.container!r}, which is not a container "
                f"of this application ({declared})",
            )
        if panel.id in reserved.panels:
            refuse("panel.id", "panel_id_unique", f"{panel.id!r} is already a web panel")
        elif panel.id in panel_owner:
            refuse(
                "panel.id",
                "panel_id_unique",
                f"{panel.id!r} is already the panel of application {panel_owner[panel.id]!r}",
            )
        else:
            panel_owner[panel.id] = m.name
        if panel.launch_token:
            env = launch_token_env(m.name)
            if env in builtin_credential_names():
                refuse(
                    "panel.launch_token",
                    "launch_token_env",
                    f"the launch token's variable {env} is already one of OSPREY's own "
                    "credentials; rename the application",
                )

    for index, entry in enumerate(m.vendor):
        if not _inside(entry.into):
            refuse(
                f"vendor.{index}.into",
                "vendor_into",
                f"{entry.into!r} is not a path inside apps/{m.name}/",
            )

    if m.tools is not None:
        out.extend(_check_tools(m, reserved))
    return out


def taken_package(package: str) -> bool:
    """Whether an application's Python package may not be named *package*."""
    return keyword.iskeyword(package) or package in TAKEN_PACKAGES


def reserved_tool_name(name: str) -> tuple[str, str] | None:
    """Why no application or facility tool may be named *name*, as ``(rule, reason)``.

    The write hooks recognise these names on the bare tool name, whatever
    server serves the tool, so a tool spelled the same would be handled as the
    framework's own. ``None`` when the name is free.
    """
    if name in HOOK_DISPATCHED_TOOLS:
        return "builtin_tool_name", f"{name!r} is a built-in tool the approval hook handles by name"
    if name in QUEUE_CONTROL_TOOLS or name in QUEUE_TOOLS or name.startswith(QUEUE_TOOL_PREFIX):
        return (
            "queue_tool_name",
            f"{name!r} is a queue tool name ({QUEUE_TOOL_PREFIX}*), which the write "
            "gates address by lane",
        )
    return None


def _check_tools(m: AppManifest, reserved: Reserved) -> list[Violation]:
    tools = m.tools
    assert tools is not None
    out: list[Violation] = []

    def refuse(field: str, rule: str, message: str) -> None:
        out.append(_violation(m, field, rule, message))

    if m.name in reserved.servers:
        refuse(
            "tools",
            "server_name_unique",
            f"the tool server is named for the application, and {m.name!r} is already "
            "an MCP server of the profile",
        )
    if tools.shown_when == "panel" and m.panel is None:
        refuse("tools.shown_when", "shown_when_panel", "shown_when: panel needs a panel")
    package = tools.module.split(".")[0]
    origin = m.origin
    if origin is not None and origin.installed:
        own = origin.module or ""
        if tools.module != own and not tools.module.startswith(f"{own}."):
            refuse(
                "tools.module",
                "tools_module_outside_package",
                f"an installed application's tool server is a module of its own package {own!r}",
            )
    elif taken_package(package):
        refuse(
            "tools.module",
            "taken_package",
            f"the package {package!r} would be a keyword or shadow a standard-library or "
            "OSPREY module",
        )

    named = [(f"tools.read.{i}", name) for i, name in enumerate(tools.read)]
    named += [(f"tools.approval.{i}.tool", e.tool) for i, e in enumerate(tools.approval)]
    named += [(f"tools.confirm.{i}.tool", e.tool) for i, e in enumerate(tools.confirm)]
    for field, name in named:
        if (taken := reserved_tool_name(name)) is not None:
            refuse(field, *taken)
    _check_confirm(m, refuse)

    get_routes = {r.path for r in m.panel.agent_routes if r.method == "GET"} if m.panel else set()
    for index, entry in enumerate(tools.approval):
        at = f"tools.approval.{index}"
        if entry.state_path is not None:
            if m.panel is None:
                refuse(
                    f"{at}.state_path",
                    "state_path_panel",
                    f"{entry.tool} fetches state from the panel, and the application has none",
                )
            elif entry.state_path not in get_routes:
                refuse(
                    f"{at}.state_path",
                    "state_path_route",
                    f"{entry.state_path} must be a GET agent route of the panel",
                )
            if "deny_in_jobs" in tools.model_fields_set and not tools.deny_in_jobs:
                refuse(
                    "tools.deny_in_jobs",
                    "state_path_in_jobs",
                    f"{entry.tool} binds fetched state, which a job cannot fetch; it is "
                    "denied in jobs, so do not set deny_in_jobs: false",
                )
        bound = [
            (f"{at}.bind.state_fields.{i}.field", s.field)
            for i, s in enumerate(entry.bind.state_fields)
        ]
        bound += [
            (f"{at}.bind.input_digests.{i}.field", d.field)
            for i, d in enumerate(entry.bind.input_digests)
        ]
        produced = {APPROVED_TARGET}
        for field, name in bound:
            if not name.startswith(APPROVED_PREFIX):
                refuse(
                    field,
                    "bound_field_name",
                    f"{entry.tool} binds {name!r}; a bound field is named {APPROVED_PREFIX}*",
                )
            elif name in produced:
                refuse(
                    field,
                    "bound_twice",
                    f"{entry.tool} binds {name!r} more than once"
                    if name != APPROVED_TARGET
                    else f"{entry.tool} binds {name!r}, which the approval records itself",
                )
            produced.add(name)
        required = [(f"{at}.require.all_of.{i}", f) for i, f in enumerate(entry.require.all_of)]
        required += [
            (f"{at}.require.one_of.{i}", f)
            for i, group in enumerate(entry.require.one_of)
            for f in group
        ]
        for i, digest in enumerate(entry.bind.input_digests):
            if digest.field not in entry.require.all_of:
                refuse(
                    f"{at}.bind.input_digests.{i}.field",
                    "digest_required",
                    f"{entry.tool} binds the input digest {digest.field!r}, which "
                    "require.all_of must name: every bound digest is required",
                )
        readbacks = {s.field for s in entry.bind.state_fields}
        digests = {d.field for d in entry.bind.input_digests}
        for i, group in enumerate(entry.require.one_of):
            for name in group:
                if name in readbacks or name not in produced:
                    continue
                what = (
                    f"the input digest {name!r}, which require.all_of must name"
                    if name in digests
                    else f"{name!r}, which every approval records"
                )
                refuse(
                    f"{at}.require.one_of.{i}",
                    "one_of_readbacks",
                    f"{entry.tool} puts {what} in a one_of group; a one_of group holds "
                    "readback (bind.state_fields) names only, never a digest",
                )
        for field, name in required:
            if name not in produced:
                refuse(
                    field,
                    "approved_fields",
                    f"{entry.tool} requires {name!r}, which is neither {APPROVED_TARGET} "
                    "nor a field its bind produces",
                )
    return out


def _check_confirm(m: AppManifest, refuse: Callable[[str, str, str], None]) -> None:
    """The rules of ``tools.confirm``: one class per tool, a write route of its own, bound digests."""
    tools = m.tools
    assert tools is not None
    elsewhere = {*tools.read, *(entry.tool for entry in tools.approval)}
    agent_routes = {(r.method, r.path) for r in m.panel.agent_routes} if m.panel else set()
    seen: set[str] = set()
    for index, entry in enumerate(tools.confirm):
        at = f"tools.confirm.{index}"
        if entry.tool in elsewhere or entry.tool in seen:
            refuse(
                f"{at}.tool",
                "confirm_tool_once",
                f"{entry.tool} is listed more than once; a confirm tool is named in "
                "tools.confirm alone, and once",
            )
        seen.add(entry.tool)
        route = entry.route
        if route is not None:
            if m.panel is None:
                refuse(
                    f"{at}.route",
                    "confirm_route_panel",
                    f"{entry.tool} calls a route of the panel's backend, and the application "
                    "has no panel",
                )
            if not route.is_write:
                refuse(
                    f"{at}.route",
                    "confirm_route_method",
                    f"{entry.tool} names the {route.method} route {route.path}; a confirm "
                    "route is a write route, and a read route belongs in panel.agent_routes",
                )
            if (route.method, route.path) in agent_routes:
                refuse(
                    f"{at}.route",
                    "confirm_route_once",
                    f"{route.method} {route.path} is also in panel.agent_routes; a route is "
                    "either a confirm tool's or opened by the login's write tier, never both",
                )
        bound: set[str] = set()
        for i, digest in enumerate(entry.bind.input_digests):
            field = f"{at}.bind.input_digests.{i}.field"
            name = digest.field
            if not name.startswith(APPROVED_PREFIX) or name == APPROVED_TARGET:
                refuse(
                    field,
                    "bound_field_name",
                    f"{entry.tool} binds {name!r}; a confirm tool's bound field is named "
                    f"{APPROVED_PREFIX}* and is not {APPROVED_TARGET}, which names a control "
                    "target the call does not act on",
                )
            elif name in bound:
                refuse(field, "bound_twice", f"{entry.tool} binds {name!r} more than once")
            bound.add(name)


def _inside(into: str) -> bool:
    """Whether the relative path *into* stays inside the directory it is joined to."""
    if not into or "\\" in into or into.startswith("/"):
        return False
    normal = posixpath.normpath(into)
    return normal not in (".", "..") and not normal.startswith("../")


# --- pins ---------------------------------------------------------------------


def framework_pins() -> dict[str, str]:
    """The installed ``osprey-framework``'s exact (``==``) requirements, base and every extra.

    Keyed by canonical distribution name.
    """
    import importlib.metadata

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pins: dict[str, str] = {}
    for raw in importlib.metadata.requires("osprey-framework") or ():
        req = Requirement(raw)
        specifiers = list(req.specifier)
        if len(specifiers) == 1 and specifiers[0].operator == "==":
            pins[canonicalize_name(req.name)] = specifiers[0].version
    return pins


def check_pins(packages: Sequence[Path], pins: Mapping[str, str]) -> None:
    """Refuse a package whose requirements would move a pinned version.

    Reads each ``pyproject.toml``'s ``[project] dependencies`` as written; no
    resolver runs and nothing is fetched.

    Args:
        packages: ``pyproject.toml`` paths, from :func:`deployment_packages`.
        pins: Version by distribution name, from :func:`framework_pins`.

    Raises:
        AppManifestError: Naming, for each moved pin, the package, the
            requirement and the pinned version.
    """
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    pinned = {canonicalize_name(name): version for name, version in pins.items()}
    found: list[Violation] = []
    for path in packages:
        owner = path.parent.name
        source = str(path)
        try:
            project = tomllib.loads(path.read_text(encoding="utf-8")).get("project", {})
            dependencies = list(project.get("dependencies", []))
        except (OSError, tomllib.TOMLDecodeError, AttributeError, TypeError) as exc:
            found.append(Violation(owner, "", "pyproject", f"cannot be read: {exc}", source=source))
            continue
        for index, raw in enumerate(dependencies):
            field = f"project.dependencies.{index}"
            try:
                req = Requirement(str(raw))
            except InvalidRequirement as exc:
                found.append(Violation(owner, field, "pyproject", str(exc), source=source))
                continue
            name = canonicalize_name(req.name)
            if name not in pinned:
                continue
            version = pinned[name]
            wanted = req.url or str(req.specifier)
            if req.url or not req.specifier.contains(version, prereleases=True):
                found.append(
                    Violation(
                        owner,
                        field,
                        "pin_moved",
                        f"{owner} requires {req.name} {wanted}, which moves it from "
                        f"{version}, the version OSPREY pins",
                        source=source,
                    )
                )
    if found:
        raise AppManifestError.from_violations(found)


def deployment_packages(
    root: Path, dependencies: Sequence[str], *, apps: Iterable[str]
) -> list[Path]:
    """The ``pyproject.toml`` of every Python package the deployment builds.

    Each listed ``apps/<name>/`` holding one, sorted by name, then each
    local-path entry of the profile's ``dependencies`` (``./x``, ``~/x``, ``/x``,
    ``-e`` forms, or ``name @ file://...``) that holds one, in order, once each.
    ``apps/`` holds applications only: a directory the profile does not list is
    neither built nor installed, its ``[project]`` name is all that is read of it
    (:func:`refuse_shadowed_packages`), and a package that is no application is a
    ``dependencies`` entry.

    Args:
        root: The deployment root.
        dependencies: The profile's ``dependencies`` entries.
        apps: The applications the profile's ``apps:`` block lists.
    """
    found: list[Path] = []
    for name in sorted(apps):
        candidate = root / "apps" / name / "pyproject.toml"
        if candidate.is_file():
            found.append(candidate.resolve())
    for raw in dependencies:
        directory = local_path(raw, root)
        if directory is None:
            continue
        candidate = (directory / "pyproject.toml").resolve()
        if candidate.is_file() and candidate not in found:
            found.append(candidate)
    return found


def refuse_shadowed_packages(
    root: Path,
    dependencies: Sequence[str],
    *,
    apps: Iterable[str],
    environment_packages: Sequence[str] = (),
) -> None:
    """Refuse a requirement that names a package only an unlisted directory holds.

    The directory is not built, so the requirement would install whatever an index
    serves under that name instead of the source beside the profile. Only the
    ``[project]`` name of each unlisted ``apps/<dir>/pyproject.toml`` is read; one
    that is broken or nameless names nothing, so it never refuses.

    Every requirement list is read: the profile's ``dependencies`` and
    ``environment.packages``, and each built package's ``[project]`` dependencies,
    optional dependencies and ``[build-system]`` requires.

    Args:
        root: The deployment root.
        dependencies: The profile's ``dependencies`` entries.
        apps: The applications the profile's ``apps:`` block lists.
        environment_packages: The profile's ``environment.packages`` entries.

    Raises:
        AppManifestError: Naming, for each such requirement, where it is written
            and the local-path entry that builds the directory.
    """
    built = deployment_packages(root, dependencies, apps=apps)
    shadowing: dict[str, str] = {}
    for path in sorted((root / "apps").glob("*/pyproject.toml")):
        name = _project_name(path)
        if name and path.resolve() not in built and not path.parent.name.startswith("."):
            shadowing.setdefault(name, path.parent.name)
    for path in built:
        shadowing.pop(_project_name(path) or "", None)
    if not shadowing:
        return

    def refused(raw: str, app: str, field: str, source: str) -> Violation | None:
        directory = None if local_path(raw, root) else shadowing.get(_requirement_name(raw) or "")
        if directory is None:
            return None
        return Violation(
            app or directory,
            field,
            "shadowed_package",
            f"{raw!r} names the package apps/{directory}/ declares, and the apps: block does "
            "not list that directory, so it is not what would be installed; add a local-path "
            f"entry such as ./apps/{directory} to dependencies",
            source=source,
        )

    lists: list[tuple[str, str, str, object]] = [
        ("", "dependencies", PROFILE_FILENAME, list(dependencies)),
        ("", "environment.packages", PROFILE_FILENAME, list(environment_packages)),
    ]
    for path in built:
        document = _pyproject_document(path)
        project = _table(document, "project")
        lists.append(
            (path.parent.name, "project.dependencies", str(path), project.get("dependencies"))
        )
        optional = _table(project, "optional-dependencies")
        lists += [
            (path.parent.name, f"project.optional-dependencies.{extra}", str(path), requirements)
            for extra, requirements in optional.items()
        ]
        requires = _table(document, "build-system").get("requires")
        lists.append((path.parent.name, "build-system.requires", str(path), requires))
    found = [
        refused(str(raw), app, f"{field}.{index}", source)
        for app, field, source, requirements in lists
        for index, raw in enumerate(requirements if isinstance(requirements, list) else ())
    ]
    violations = [violation for violation in found if violation is not None]
    if violations:
        raise AppManifestError.from_violations(violations)


def _pyproject_document(pyproject: Path) -> dict[str, object]:
    """A ``pyproject.toml``, parsed; empty when it cannot be read."""
    try:
        return tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _table(document: dict[str, object], key: str) -> dict[str, object]:
    """The table *document* holds at *key*, empty when it holds none."""
    table = document.get(key)
    return table if isinstance(table, dict) else {}


def _project_table(pyproject: Path) -> dict[str, object]:
    """The ``[project]`` table of a ``pyproject.toml``, empty when it cannot be read."""
    return _table(_pyproject_document(pyproject), "project")


def _project_name(pyproject: Path) -> str | None:
    """The canonical ``[project]`` name of a ``pyproject.toml``, ``None`` without a usable one."""
    from packaging.utils import canonicalize_name

    name = _project_table(pyproject).get("name")
    return canonicalize_name(name) if isinstance(name, str) and name else None


def _requirement_name(raw: str) -> str | None:
    """The canonical distribution a requirement names, ``None`` for an unparsable one."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    try:
        return canonicalize_name(Requirement(raw).name)
    except InvalidRequirement:
        return None


def local_path(raw: str, root: Path) -> Path | None:
    """The path a ``dependencies`` entry names on this host, or ``None`` for an index one."""
    spec = raw.strip()
    if spec.startswith("-e "):
        spec = spec[3:].strip()
    if spec.startswith((".", "~", "/")):
        path = Path(spec).expanduser()
        return path if path.is_absolute() else root / path
    if " @ " in spec:
        url = urlparse(spec.split(" @ ", 1)[1].strip())
        if url.scheme == "file":
            return Path(unquote(url.path))
    return None
