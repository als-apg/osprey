"""Who is a person and who receives requests, per terminal login: ``deployment.request_standing``.

The record service answers both questions for every terminal login, but it
mounts no build tree and so cannot read the tier renders that say what each
login may do. The build therefore works both answers out while the renders are
staged and writes them into the deployment config the record service loads::

    deployment:
      request_standing:
        alice: {person: true, request_receiver: false}
        carol: {person: true, request_receiver: true}
        logbook: {person: false, request_receiver: false}

This module is the one producer of that map; the reader is
:func:`osprey.agent_record.identities.request_standing`, which mints the flags
onto each terminal's :class:`~osprey.agent_record.identities.CredentialGrant`.

The rules, per card of the roster:

* **person** — a person card (not an app card), not shared
  (:func:`~osprey.deployment.web_terminals.roster.entry_is_shared`), in a
  deployment that puts a login wall in front of its terminals
  (:func:`~osprey.deployment.web_terminals.roster.auth_is_enforced`). Without a
  wall nobody signs in, so nobody is behind any terminal.
* **request_receiver** — a person whose tier opens at least one
  deployment-editing door
  (:data:`~osprey.deployment.web_terminals.roster.DEPLOYMENT_EDIT_DOORS`). A
  person whose tier is decided at sign-in has no build-time tier and is never
  a receiver. A person with no tier at all runs the deployment's own render
  and receives where that render opens a door. A person whose named render
  cannot be read is a receiver only where the deployment restricts no door at
  all: with no restriction on who may edit, every person is a receiver.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from osprey.agent_record.identities import (
    REQUEST_PERSON_FIELD,
    REQUEST_RECEIVER_FIELD,
    REQUEST_STANDING_KEY,
)
from osprey.deployment.web_terminals.roster import (
    ALL_PRIVILEGES,
    UnresolvedRoleError,
    _render_configs,
    as_dict,
    auth_is_enforced,
    authored_people,
    effective_tier,
    entry_is_shared,
    is_app_entry,
    resolve_authorization_roles,
    resolve_cards,
    sign_in_decides_tier,
    tier_privileges,
)

Standing = dict[str, bool]


def _standing(person: bool, receiver: bool) -> Standing:
    return {REQUEST_PERSON_FIELD: person, REQUEST_RECEIVER_FIELD: person and receiver}


def _authored_by_name(web_terminals: Mapping[str, Any]) -> dict[str, Any]:
    """Each person's raw roster entry by login; the first card of a name decides."""
    found: dict[str, Any] = {}
    for raw in authored_people(web_terminals):
        if isinstance(raw, str) and raw:
            found.setdefault(raw, {"name": raw})
        elif isinstance(raw, Mapping) and isinstance(raw.get("name"), str) and raw["name"]:
            found.setdefault(raw["name"], raw)
    return found


def _is_shared(entry: Mapping[str, Any]) -> bool:
    try:
        return entry_is_shared(dict(entry))
    except ValueError:
        # An access value nobody understands is lint's finding; read here as
        # shared, so nobody is made a person on it.
        return True


def request_standing_from_privileges(
    config: Any, privileges_by_render: Mapping[str, tuple[str, ...]]
) -> dict[str, Standing]:
    """The ``deployment.request_standing`` map, given what each readable render holds.

    The pure half of :func:`build_request_standing`: it reads *config* and the
    privileges passed in, and nothing on disk.

    Args:
        config: The resolved root config (the deployment's render).
        privileges_by_render: Render name →
            :func:`~osprey.deployment.web_terminals.roster.tier_privileges` of
            that render. A render absent from it could not be read.

    Returns:
        ``{login: {"person": bool, "request_receiver": bool}}`` for every card
        of the roster, in roster order; empty without web terminals.
    """
    root = as_dict(config)
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    if not web_terminals.get("enabled"):
        return {}
    walled = auth_is_enforced(web_terminals)
    # The doors the deployment's own render opens. All of them: nothing is
    # floored, so nobody's editing has been restricted.
    root_privileges = tier_privileges(root)
    unrestricted = set(root_privileges) >= set(ALL_PRIVILEGES)
    try:
        roles: dict[str, str] | None = resolve_authorization_roles(web_terminals)
    except ValueError:
        roles = None
    authored = _authored_by_name(web_terminals)
    default_tier = web_terminals.get("default_tier")

    standing: dict[str, Standing] = {}
    for card in resolve_cards(web_terminals, as_dict(root.get("registry")), strict=False):
        login = card.get("name")
        if not isinstance(login, str) or not login or login in standing:
            continue
        raw = authored.get(login)
        person = walled and raw is not None and not is_app_entry(card) and not _is_shared(card)
        receiver = person and _receives(
            raw,
            web_terminals,
            roles,
            default_tier,
            privileges_by_render,
            root_privileges=root_privileges,
            unrestricted=unrestricted,
        )
        standing[login] = _standing(person, receiver)
    return standing


def _receives(
    raw: Any,
    web_terminals: Mapping[str, Any],
    roles: dict[str, str] | None,
    default_tier: Any,
    privileges_by_render: Mapping[str, tuple[str, ...]],
    *,
    root_privileges: tuple[str, ...],
    unrestricted: bool,
) -> bool:
    """Whether the person behind roster entry *raw* receives requests.

    A person with no tier runs the deployment's own render, so its doors
    (*root_privileges*) decide. A named render that could not be read falls
    back to *unrestricted*: only where nothing is floored can nobody's
    editing have been taken away.
    """
    if sign_in_decides_tier(raw, web_terminals):
        return False
    if roles is None and isinstance(raw, Mapping) and raw.get("role"):
        # An authorization stanza that does not parse binds no role.
        return False
    try:
        render = effective_tier(raw, roles or {}, default_tier, strict=True)
    except UnresolvedRoleError:
        return False
    if render is None:
        return bool(root_privileges)
    if render in privileges_by_render:
        return bool(privileges_by_render[render])
    return unrestricted


def build_request_standing(config: Any, repo_root: Any, *, layer_root: Any) -> dict[str, Standing]:
    """The ``deployment.request_standing`` map for *config*, read from the staged renders.

    A pure read of *config* and of the renders staged under *layer_root*
    (:func:`~osprey.deployment.web_terminals.roster._render_configs`); it
    writes nothing.

    Args:
        config: The resolved root config.
        repo_root: The repo root the renders' ``project_path`` values are
            spelled against.
        layer_root: The staging tree a build in flight renders into, or
            ``None`` for the published build zone.

    Returns:
        See :func:`request_standing_from_privileges`.
    """
    privileges = {
        render: tier_privileges(document)
        for render, document in _render_configs(as_dict(config), repo_root, layer_root)
        if isinstance(document, Mapping)
    }
    return request_standing_from_privileges(config, privileges)


def stage_request_standing(
    config: Any, repo_root: Any, *, layer_root: Any, config_files: Iterable[Any]
) -> dict[str, Standing]:
    """Work out ``deployment.request_standing`` and write it into each of *config_files*.

    The build's one call (:func:`osprey.cli.build_cmd._stage_request_standing`),
    made once the tier renders are staged under *layer_root*. Each file is
    edited in place, comments kept
    (:func:`~osprey.utils.config_writer.config_update_fields`); a file that does
    not exist is skipped. An empty map (no web terminals) is written nowhere,
    so a deployment without terminals renders exactly as before.

    Args:
        config: The resolved root config.
        repo_root: See :func:`build_request_standing`.
        layer_root: See :func:`build_request_standing`.
        config_files: The ``config.yml`` files the record service may load:
            the deployment's render and its image copy.

    Returns:
        The map written.
    """
    from pathlib import Path

    from osprey.utils.config_writer import config_update_fields

    standing = build_request_standing(config, repo_root, layer_root=layer_root)
    if not standing:
        return standing
    key = f"deployment.{REQUEST_STANDING_KEY}"
    for path in config_files:
        path = Path(path)
        if path.is_file():
            config_update_fields(path, {key: {login: dict(f) for login, f in standing.items()}})
    return standing
