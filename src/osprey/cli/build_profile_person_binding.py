"""Which roster card a person file belongs to, and the access level it is laid over.

A person file ``users/<p>.yml`` is laid over exactly one person's access level,
so before anything reads it the build and ``osprey validate`` ask the same
question here: is ``<p>`` one person on this deployment's roster, whose card
nobody else opens and whose access level a file on this host decides? A file
that cannot answer yes is refused by name, with the fix; one that can binds
through :func:`~osprey.deployment.web_terminals.roster.effective_tier`, the one
answer every roster reader uses for "which render does this card run as".

A person's render is ``build/<project>-<p>``, so ``<p>`` must also be a name a
render can carry and one no tier file, shared login or app render already
renders under.
"""

from __future__ import annotations

import difflib
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from osprey.deployment.compose_generator import _normalize_compose_name
from osprey.deployment.web_terminals.roster import (
    USERNAME_CHARSET_RE,
    UnresolvedRoleError,
    as_dict,
    authored_people,
    effective_tier,
    entry_is_shared,
    resolve_authorization_roles,
    shared_app_name,
    sign_in_decides_tier,
)
from osprey.utils.workspace import USERS_DIRNAME

__all__ = [
    "app_render_names",
    "bind_person_files",
    "person_access_levels",
    "person_binding_errors",
    "roster_cards",
]

_ROSTER = "modules.web_terminals.users"


def app_render_names(web_terminals: Any) -> frozenset[str]:
    """The names of the renders the deployment's shared apps add.

    Every item under ``modules.web_terminals.shared`` renders to
    ``build/<project>-<app>``, whether it is spelled as the app's name or as a
    mapping carrying it under ``name``.
    """
    shared = as_dict(web_terminals).get("shared")
    if not isinstance(shared, list):
        return frozenset()
    return frozenset(name for item in shared if (name := shared_app_name(item)) is not None)


def person_binding_errors(
    person_files: Mapping[str, Path],
    web_terminals: Any,
    *,
    tier_stems: Collection[str],
    app_renders: Collection[str],
    rendered_roster: Collection[str] = (),
    roster_refused: bool = False,
) -> list[str]:
    """Every refusal of the deployment's person files; empty when all of them bind.

    Args:
        person_files: ``{name: path}``, as :func:`~osprey.cli.profile_root.person_files`
            lists them.
        web_terminals: The deployment's ``modules.web_terminals`` subtree.
        tier_stems: The stems of the deployment's ``tiers/`` files.
        app_renders: The names of the renders the deployment's apps add.
        rendered_roster: The roster names of the last build's rendered catalog. A
            name still there is one ``osprey users remove`` can clear.
        roster_refused: Whether the deployment's roster lint already refuses this
            config. A card that does not resolve to an access level is then that
            lint's refusal, the one the build stops on, and is not said a second
            time here in other words.

    Returns:
        One message per refused person file, in name order.
    """
    return bind_person_files(
        person_files,
        web_terminals,
        tier_stems=tier_stems,
        app_renders=app_renders,
        rendered_roster=rendered_roster,
        roster_refused=roster_refused,
    )[1]


def person_access_levels(
    person_files: Mapping[str, Path],
    web_terminals: Any,
    *,
    tier_stems: Collection[str],
    app_renders: Collection[str],
) -> dict[str, str]:
    """``{name: access level}`` for every person file :func:`person_binding_errors` accepts.

    The access level is the stem of the ``tiers/`` file the person's card runs as.
    A refused person is absent.
    """
    return bind_person_files(
        person_files, web_terminals, tier_stems=tier_stems, app_renders=app_renders
    )[0]


def bind_person_files(
    person_files: Mapping[str, Path],
    web_terminals: Any,
    *,
    tier_stems: Collection[str],
    app_renders: Collection[str],
    rendered_roster: Collection[str] = (),
    roster_refused: bool = False,
    group_renders: Collection[str] = (),
) -> tuple[dict[str, str], list[str]]:
    """Both answers at once: :func:`person_access_levels` and :func:`person_binding_errors`.

    *group_renders* are the names of the deployment's derived render groups; a
    person named like one is refused, since both would render to one directory.

    Returns:
        ``({name: access level}, refusals)``, each in name order.
    """
    subtree = as_dict(web_terminals)
    levels: dict[str, str] = {}
    errors: list[str] = []
    for name in sorted(person_files):
        level, refusal = _bind_one(
            name, subtree, tier_stems, app_renders, rendered_roster, group_renders
        )
        if isinstance(refusal, _Unresolved):
            if not roster_refused:
                errors.append(str(refusal))
        elif refusal is not None:
            errors.append(refusal)
        elif level is not None:
            levels[name] = level
    return levels, errors


class _Unresolved(str):
    """A refusal of a card that does not resolve to an access level.

    The roster lint refuses the same cards; a caller that already holds that
    refusal leaves this one unsaid.
    """


def roster_cards(subtree: Mapping[str, Any]) -> dict[str, Any]:
    """``{name: raw entry}`` for every named card on the roster."""
    cards: dict[str, Any] = {}
    for entry in authored_people(subtree):
        name = entry if isinstance(entry, str) else as_dict(entry).get("name")
        if isinstance(name, str) and name and name not in cards:
            cards[name] = entry
    return cards


def _bind_one(
    name: str,
    subtree: Mapping[str, Any],
    tier_stems: Collection[str],
    app_renders: Collection[str],
    rendered_roster: Collection[str],
    group_renders: Collection[str] = (),
) -> tuple[str | None, str | None]:
    """``(access level, None)`` when *name* binds, else ``(None, refusal)``."""
    where = f"{USERS_DIRNAME}/{name}.yml"

    if not subtree.get("enabled"):
        return None, (
            f"{where} is a person file, but this deployment serves no web terminals "
            f"(modules.web_terminals.enabled is not true), so there is no person to lay it "
            f"over. Delete it, or enable web terminals."
        )

    if not (USERNAME_CHARSET_RE.fullmatch(name) and _normalize_compose_name(name) == name):
        return None, (
            f"{where}: {name!r} is not a valid render name; a person's render is "
            f"build/<project>-{name}, so the name uses lowercase letters, digits, '_' and "
            f"'-', starting and ending with a letter or digit. Rename it to the person's "
            f"roster name."
        )

    shared = subtree.get("shared")
    shared_names = {s for s in shared if isinstance(s, str)} if isinstance(shared, list) else set()
    if name in shared_names:
        return None, (
            f"{where}: {name!r} is a shared login in modules.web_terminals.shared, a card "
            f"everyone on the roster opens; a person file is laid over one person's own "
            f"card only. Delete {where}."
        )
    # An app renders from its own login file, tiers/<app>.yml, so an app's name
    # is a tier stem as well: the app is named first, as the render it adds.
    clash = (
        f"the app render {name!r}"
        if name in app_renders
        else f"tiers/{name}.yml"
        if name in tier_stems
        else f"the render group {name!r}"
        if name in group_renders
        else None
    )
    if clash is not None:
        return None, (
            f"{where}: {name!r} would render to build/<project>-{name}, which {clash} "
            f"already renders to (same render and image name). Rename one of the two."
        )

    cards = roster_cards(subtree)
    if name not in cards:
        nearest = difflib.get_close_matches(name, list(cards), n=1)
        fix = (
            f"rename it to `{USERS_DIRNAME}/{nearest[0]}.yml` or delete it"
            if nearest
            else "delete it"
        )
        if name in rendered_roster:
            fix += f", or run `osprey users remove {name}`"
        return None, (f"{where}: {name!r} is not on the roster ({_ROSTER}); {fix}.")

    entry = cards[name]
    if isinstance(entry, Mapping):
        try:
            shared_card = entry_is_shared(dict(entry))
        except ValueError as exc:
            return None, f"{where}: the roster card {name!r} cannot be read: {exc}"
        if shared_card:
            return None, (
                f"{where}: the roster card {name!r} is one others may open "
                f"(access: {entry.get('access')!r}); a person file is laid over one "
                f"person's own card only. Make the card owner-only or delete {where}."
            )

    if sign_in_decides_tier(entry, subtree):
        return None, (
            f"{where}: single sign-on decides {name!r}'s access level at sign-in, so no "
            f"build can say which access level the file is laid over. Pin `role:` on "
            f"{name!r}'s card in {_ROSTER}, or delete {where}."
        )

    try:
        roles = resolve_authorization_roles(subtree)
        level = effective_tier(entry, roles, subtree.get("default_tier"), strict=True)
    except UnresolvedRoleError as exc:
        return None, _Unresolved(f"{where}: {exc}")
    except ValueError as exc:
        return None, _Unresolved(
            f"{where}: modules.web_terminals.authorization cannot be read: {exc}"
        )

    if level is None:
        return None, _Unresolved(
            f"{where}: {name!r}'s card binds no access level (no role, no tier pin and no "
            f"modules.web_terminals.default_tier). Bind the card to a tier."
        )
    if level not in tier_stems:
        return None, _Unresolved(
            f"{where}: {name!r}'s card runs as {level!r}, which is not a login file "
            f"(tiers/{level}.yml); a person file is laid over a tier. Bind the card to a "
            f"file in tiers/."
        )
    return level, None
