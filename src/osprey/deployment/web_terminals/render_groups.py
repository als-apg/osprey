"""Which apps each render of a deployment shows, resolved from the root app lines.

The root ``profile.yml`` writes one line per application: ``apps.<n>.shown``
(the members it is shown to), ``panel_hidden`` and ``access`` (per member). This
module reads those lines against the roster and the tier files and answers, for
the host render, for each tier file as a whole, and for each roster card, the
one :class:`AppChoice` per application that render carries. A card's whole
answer is its :class:`EffectiveResult`; cards with equal results can share a
render.

Members select as follows. ``host`` selects the host render and nothing else.
``roster`` selects every person card, ``tier:<t>`` every person card whose
tier is ``t``, a bare card name that card, ``user:<id>`` the person card whose
identity is ``id``. For ``panel_hidden`` and ``access`` the most specific
member selecting a card wins (card name or ``user:``, then ``tier:``, then
``roster``); two members of equal rank selecting one card with different
values are refused. An app with no ``shown`` line keeps the default: shown on
the host and on each tier whose ``lists:`` is ``add``.

With web terminals disabled there is no roster: card-name and ``user:``
members select nothing and are not checked, and only the host and one base
result per tier file are resolved.

Pure but for :func:`deployment_profiles`, which reads the deployment's
profiles. Every ``osprey.cli`` and ``osprey.apps`` import is function-local, as
in :mod:`osprey.apps.loader`, which imports this module.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from osprey.apps.rules import LoginSelection
    from osprey.cli.build_profile_model import BuildProfile

__all__ = [
    "AppChoice",
    "CardSelection",
    "EffectiveResult",
    "RenderGroup",
    "deployment_profiles",
    "derive_render_groups",
    "host_result",
    "render_selections",
    "resolve_card_selection",
    "selection_for",
]

#: Rank of a member selecting a card: the higher wins a ``panel_hidden`` or
#: ``access`` key.
_RANK_CARD = 3
_RANK_TIER = 2
_RANK_ROSTER = 1

AccessValue = tuple[str, ...] | str | None


class AppChoice(NamedTuple):
    """What one render carries of one application, before access expansion.

    ``access`` is the access set as authored (a list as a sorted tuple, a
    keyword such as ``any`` as written), never the expanded identities, so a
    login joining the roster changes no choice. An unshown app is always
    ``(False, False, None)``.
    """

    shown: bool
    panel_hidden: bool
    access: AccessValue


#: The one spelling of an application a render does not show.
UNSHOWN = AppChoice(False, False, None)


@dataclass(frozen=True)
class EffectiveResult:
    """Everything that decides a render's application material for one card.

    Frozen and hashable: cards with equal results can share one render.

    Attributes:
        tier_file: The tier file stem the card renders from.
        writes: The tier's writes word (``LoginSelection.tier``).
        audience: ``shared`` when any card of the tier admits others, as the
            loader computes it per tier.
        shared_cards: Those cards, for the tier.
        apps: One ``(app, AppChoice)`` per root application, sorted by app.
    """

    tier_file: str
    writes: str
    audience: Literal["person", "shared"]
    shared_cards: tuple[str, ...]
    apps: tuple[tuple[str, AppChoice], ...]


@dataclass(frozen=True)
class CardSelection:
    """The resolved app lines of one deployment.

    Attributes:
        host: The host render's choice per application, sorted by app.
        tiers: Per tier file, the result of a card the lines name only through
            its tier (``tier:``, ``roster``, an absent line): the tier's base.
        cards: Per roster card name, its result. Empty with web terminals
            disabled. A card whose tier has no tier file is left out (lint
            reports that reference).
        roster: The roster the lines were resolved against; ``None`` with web
            terminals disabled.
    """

    host: tuple[tuple[str, AppChoice], ...]
    tiers: Mapping[str, EffectiveResult]
    cards: Mapping[str, EffectiveResult]
    roster: _Roster | None = field(default=None, compare=False, repr=False)


def deployment_profiles(root: Path) -> tuple[BuildProfile, dict[str, BuildProfile]]:
    """The deployment's resolved root profile and tier profiles, as the build reads them.

    The root is ``profile.yml`` with ``extends:`` and this host's variant overlay
    applied; each tier file is resolved with the same overlay.

    Args:
        root: The deployment root.

    Returns:
        ``(host, tiers)``: the root profile and the tier profiles by file stem.

    Raises:
        BuildProfileError: The profile or a tier file does not resolve.
    """
    from osprey.cli.build_profile import resolve_build_document
    from osprey.cli.profile_root import layer_files
    from osprey.cli.variant_selection import resolve_variant_selection
    from osprey.utils.workspace import PROFILE_FILENAME
    from osprey_connectors.errors import BuildProfileError

    variant = resolve_variant_selection(root)
    overlays = (variant.path,) if variant.path is not None else ()
    host = resolve_build_document(root / PROFILE_FILENAME, None, overlays).profile
    tiers: dict[str, BuildProfile] = {}
    for _kind, layer in layer_files(root):
        try:
            tiers[layer.stem] = resolve_build_document(layer, None, overlays).profile
        except BuildProfileError as exc:
            # A tier's own refusal reads like the root's; name the file it is
            # about. A refusal subclass carries structured findings and passes
            # through as raised.
            if type(exc) is not BuildProfileError:
                raise
            relative = layer.relative_to(root) if layer.is_relative_to(root) else layer
            # A refusal that already opens with the file (and its line) stands.
            if str(exc).startswith(relative.as_posix()):
                raise
            raise BuildProfileError(f"{relative}: {exc}") from exc
    return host, tiers


# ---------------------------------------------------------------------------
# One app line, parsed
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Line:
    app: str
    shown: frozenset[str] | None
    panel_hidden: Mapping[str, bool]
    access: Mapping[str, AccessValue]


def _authored_access(value: Any) -> AccessValue:
    if value is None or isinstance(value, str):
        return value
    return tuple(sorted({str(member) for member in value}))


def _parse_line(app: str, entry: Any) -> _Line:
    from osprey.deployment.web_terminals.roster import parse_shown_member, resolve_shown_members

    label = f"apps.{app}"
    shown = None
    if entry.shown is not None:
        shown = resolve_shown_members(list(entry.shown), f"{label}.shown")
    hidden = {
        parse_shown_member(member, f"{label}.panel_hidden"): bool(value)
        for member, value in (entry.panel_hidden or {}).items()
    }
    access = {
        parse_shown_member(member, f"{label}.access"): _authored_access(value)
        for member, value in (entry.access or {}).items()
    }
    return _Line(app=app, shown=shown, panel_hidden=hidden, access=access)


def _members(line: _Line) -> set[str]:
    return set(line.shown or ()) | set(line.panel_hidden) | set(line.access)


# ---------------------------------------------------------------------------
# The roster, as members see it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Roster:
    """The cards of an enabled roster and how members select them."""

    cards: tuple[Mapping[str, Any], ...]
    method: str | None
    claim: str | None

    @property
    def names(self) -> set[str]:
        return {str(card["name"]) for card in self.cards if isinstance(card.get("name"), str)}

    @property
    def shared(self) -> set[str]:
        from osprey.deployment.web_terminals.roster import is_app_entry

        return {str(card["name"]) for card in self.cards if is_app_entry(card)}

    def user_matches(self, ident: str) -> list[Mapping[str, Any]]:
        """Person cards whose identity is *ident*: the name under ``password``,
        the canonical ``oidc_subject`` under ``oidc``, either otherwise."""
        from osprey.deployment.web_terminals.roster import is_app_entry
        from osprey.services.auth_sidecar.identity_headers import canonical_identity

        out = []
        for card in self.cards:
            if is_app_entry(card):
                continue
            name = card.get("name")
            subject = card.get("oidc_subject")
            if self.method == "password":
                hit = name == ident
            elif self.method == "oidc":
                hit = (
                    isinstance(subject, str)
                    and bool(subject)
                    and (
                        canonical_identity(subject, claim=self.claim)
                        == canonical_identity(ident, claim=self.claim)
                    )
                )
            else:
                hit = ident in (name, subject)
            if hit:
                out.append(card)
        return out


def _load_roster(host: BuildProfile) -> _Roster | None:
    from osprey.cli.build_profile_emit import effective_web_terminals
    from osprey.deployment.web_terminals.render import _auth_tls_context
    from osprey.deployment.web_terminals.roster import resolve_cards

    web_terminals = effective_web_terminals(host.config)
    if not web_terminals.get("enabled"):
        return None
    cards = resolve_cards(web_terminals, {}, strict=False)
    try:
        context = _auth_tls_context(web_terminals)
    except ValueError:
        context = None
    method = context["auth_method"] if context is not None else None
    claim = context["auth_oidc_claim"] if context is not None else None
    return _Roster(cards=tuple(cards), method=method, claim=claim)


def _card_tier(card: Mapping[str, Any]) -> str | None:
    tier = card.get("tier") or card.get("render")
    return tier if isinstance(tier, str) and tier else None


def _check_line_members(line: _Line, roster: _Roster) -> None:
    """Refuse the first problem :func:`_member_problems` finds in *line*."""
    from osprey_connectors.errors import BuildProfileError

    problems = _member_problems(f"apps.{line.app}", _members(line), roster)
    if problems:
        raise BuildProfileError(problems[0][1])


def _member_problems(
    label: str, members: Iterable[str], roster: _Roster, *, tiers: Collection[str] | None = None
) -> list[tuple[str, str]]:
    """Every member of an app line that the roster cannot select, as ``(code, message)``.

    A bare card name that names no card (Decision 8) and a ``user:`` that
    matches no card are ``unknown_app_member``; a ``user:`` that matches only a
    shared card (Decision 7) and ``tier:<shared>`` are
    ``app_member_shared_card``. With *tiers* given, a ``tier:`` naming none of
    them is ``unknown_app_member`` too. The build refuses the first; lint
    reports them all.
    """
    from osprey.deployment.web_terminals.render_images import _canonical_delta_reference
    from osprey.deployment.web_terminals.roster import (
        TIER_PRINCIPAL_PREFIX,
        check_card_members,
    )

    members = set(members)
    problems: list[tuple[str, str]] = []
    try:
        check_card_members(members, roster.names, where=label)
    except ValueError as exc:
        problems.append(("unknown_app_member", str(exc)))
    shared = roster.shared
    for member in sorted(members):
        if member.startswith(TIER_PRINCIPAL_PREFIX):
            tier = member[len(TIER_PRINCIPAL_PREFIX) :]
            if tier in shared:
                problems.append(
                    (
                        "app_member_shared_card",
                        f"{label} names {member!r}, but {tier!r} is a shared login, not a "
                        f"tier. Name the shared card itself: {tier!r}",
                    )
                )
            elif tiers is not None and tier not in tiers:
                problems.append(
                    (
                        "unknown_app_member",
                        f"{label} names {member!r}, but there is no "
                        f"{_canonical_delta_reference(tier)}. Name a tier file beside the "
                        "profile",
                    )
                )
        elif member.startswith("user:"):
            ident = member[len("user:") :]
            if roster.user_matches(ident):
                continue
            if ident in shared:
                problems.append(
                    (
                        "app_member_shared_card",
                        f"{label} names {member!r}, which matches only the shared card "
                        f"{ident!r}. A user: member names a person; name the shared card by "
                        f"its card name: {ident!r}",
                    )
                )
            else:
                problems.append(
                    (
                        "unknown_app_member",
                        f"{label} names {member!r}, which matches no card in the roster. A "
                        "user: member on an app line names a person in "
                        "modules.web_terminals.users",
                    )
                )
    return problems


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _selects(member: str, card: Mapping[str, Any], roster: _Roster) -> int:
    """The rank with which *member* selects *card*; 0 when it does not."""
    from osprey.deployment.web_terminals.roster import (
        HOST_MEMBER,
        TIER_PRINCIPAL_PREFIX,
        is_app_entry,
        is_card_member,
    )

    person = not is_app_entry(card)
    if member == HOST_MEMBER:
        return 0
    if member == "roster":
        return _RANK_ROSTER if person else 0
    if member.startswith(TIER_PRINCIPAL_PREFIX):
        hit = person and _card_tier(card) == member[len(TIER_PRINCIPAL_PREFIX) :]
        return _RANK_TIER if hit else 0
    if member.startswith("user:"):
        hit = person and any(c is card for c in roster.user_matches(member[len("user:") :]))
        return _RANK_CARD if hit else 0
    if is_card_member(member):
        return _RANK_CARD if card.get("name") == member else 0
    return 0


def _tier_selects(member: str, tier: str, shared: set[str]) -> int:
    """The rank with which *member* selects tier file *tier* as a whole."""
    from osprey.deployment.web_terminals.roster import TIER_PRINCIPAL_PREFIX

    if member == f"{TIER_PRINCIPAL_PREFIX}{tier}":
        return _RANK_TIER
    if member == "roster" and tier not in shared:
        return _RANK_ROSTER
    return 0


def _winner(
    line: _Line,
    mapping: Mapping[str, Any],
    ranks: Mapping[str, int],
    *,
    key: str,
    subject: str,
    default: Any,
) -> Any:
    """The value of the most specific member of *mapping* selecting a render.

    *ranks* gives each member's rank for the render (0: does not select it).

    Raises:
        BuildProfileError: Two members of the top rank carry different values
            (``app_access_conflict``).
    """
    from osprey_connectors.errors import BuildProfileError

    _hits, tops = _ranked(mapping, ranks)
    if not tops:
        return default
    problem = _conflict_problem(line.app, key, subject, mapping, tops)
    if problem is not None:
        raise BuildProfileError(problem)
    return mapping[tops[0]]


def _ranked(
    mapping: Mapping[str, Any], ranks: Mapping[str, int]
) -> tuple[list[tuple[int, str]], list[str]]:
    """The members of *mapping* selecting a render as ``(rank, member)``,
    highest first, and the members of the top rank, sorted."""
    hits = sorted(((ranks.get(m, 0), m) for m in mapping if ranks.get(m, 0)), reverse=True)
    tops = sorted(m for rank, m in hits if rank == hits[0][0]) if hits else []
    return hits, tops


def _conflict_problem(
    app: str, key: str, subject: str, mapping: Mapping[str, Any], tops: Iterable[str]
) -> str | None:
    """The ``app_access_conflict`` refusal when the top-rank members *tops*
    give *subject* different values; ``None`` when they agree."""
    tops = list(tops)
    if len({repr(mapping[member]) for member in tops}) <= 1:
        return None
    names = ", ".join(repr(member) for member in tops)
    return (
        f"apps.{app}.{key} gives {subject} different values through {names}, "
        "which are equally specific (app_access_conflict). Keep one, or name the card "
        "itself to override"
    )


def _choice(line: _Line, reach: _Reach) -> AppChoice:
    if not reach.shown:
        return UNSHOWN
    subject, ranks = reach.subject, reach.ranks
    hidden = _winner(
        line, line.panel_hidden, ranks, key="panel_hidden", subject=subject, default=False
    )
    access = _winner(line, line.access, ranks, key="access", subject=subject, default=None)
    return AppChoice(True, bool(hidden), access)


class _Reach(NamedTuple):
    """One render an app line can reach: whether it shows the app there, and
    the rank with which each member of the line selects it (0: not at all)."""

    subject: str
    shown: bool
    ranks: Mapping[str, int]


def _line_reach(
    members: Iterable[str],
    shown: frozenset[str] | None,
    *,
    lists_shows: Mapping[str, bool],
    people: Iterable[Mapping[str, Any]],
    roster: _Roster | None,
    shared: set[str],
) -> tuple[_Reach, list[tuple[str, _Reach]], list[tuple[str, _Reach]]]:
    """Every render one app line can reach: the host, each tier file as a
    whole, each person card.

    Args:
        members: Every member the line names.
        shown: The line's ``shown`` members; ``None`` keeps the default.
        lists_shows: Per tier file, in order, whether its ``lists:`` shows an
            application its line leaves unsaid.
        people: The person cards, each on a tier of *lists_shows*.
        roster: The roster, ``None`` with web terminals disabled (no people).
        shared: The shared login names.

    Returns:
        ``(host, tiers, cards)``: tiers and cards as ``(name, reach)`` in order.
    """
    from osprey.deployment.web_terminals.roster import HOST_MEMBER

    members = set(members)
    host = _Reach(
        "the host render", shown is None or HOST_MEMBER in shown, {HOST_MEMBER: _RANK_CARD}
    )
    tiers: list[tuple[str, _Reach]] = []
    for tier, lists in lists_shows.items():
        ranks = {m: _tier_selects(m, tier, shared) for m in members}
        on = lists if shown is None else any(ranks[m] for m in shown)
        tiers.append((tier, _Reach(f"tier {tier!r}", on, ranks)))
    cards: list[tuple[str, _Reach]] = []
    for card in people:
        name = str(card["name"])
        ranks = {m: _selects(m, card, roster) for m in members}  # type: ignore[arg-type]
        on = lists_shows[_card_tier(card)] if shown is None else any(ranks[m] for m in shown)  # type: ignore[index]
        cards.append((name, _Reach(f"card {name!r}", on, ranks)))
    return host, tiers, cards


def _unshown_key_problems(
    app: str,
    key: str,
    mapping: Mapping[str, Any],
    reaches: Iterable[_Reach],
    *,
    judge_cards: bool = True,
) -> list[str]:
    """Each ``panel_hidden``/``access`` key of *mapping* that selects no render
    the line shows (``app_key_unshown``), sorted by member. Without
    *judge_cards* (no roster) a card or ``user:`` key selects nothing and is
    not judged."""
    from osprey.deployment.web_terminals.roster import is_card_member

    reaches = list(reaches)
    problems: list[str] = []
    for member in sorted(mapping):
        if not judge_cards and (member.startswith("user:") or is_card_member(member)):
            continue
        if not any(r.shown and r.ranks.get(member) for r in reaches):
            problems.append(
                f"apps.{app}.{key} names {member!r}, but apps.{app}.shown "
                f"shows the app to no render {member!r} selects (app_key_unshown). Add "
                f"{member!r} to the shown line, or drop the key"
            )
    return problems


def _lists_shows(profile: BuildProfile | None) -> bool:
    from osprey.cli.build_profile_schema import DEFAULT_LISTS_MODE

    lists = getattr(profile, "lists", None) or DEFAULT_LISTS_MODE
    return lists == "add"


def _writes(profile: BuildProfile) -> str:
    from osprey.cli.build_profile_merge import _rendered_control_system
    from osprey_connectors.types import tier_writes

    return tier_writes(_rendered_control_system(profile.config))


def _shared_cards(host: BuildProfile) -> dict[str, list[str]]:
    """The roster cards that make each login's audience shared, by login.

    A login named by ``shared:`` is its own card; a person card counts for the
    login it resolves to when it admits anyone beyond its owner, however it got
    there. A card whose login is decided at sign-in, or that resolves to none, is
    no build fact.
    """
    from osprey.cli.build_profile_emit import effective_web_terminals
    from osprey.cli.build_profile_merge import shared_login_names
    from osprey.deployment.web_terminals.roster import (
        UnresolvedRoleError,
        authored_people,
        effective_tier,
        entry_is_shared,
        resolve_authorization_roles,
        sign_in_decides_tier,
    )

    web_terminals = effective_web_terminals(host.config)
    if not web_terminals.get("enabled"):
        return {}
    cards: dict[str, list[str]] = {
        name: [name] for name in sorted(shared_login_names({"config": host.config}))
    }
    try:
        roles = resolve_authorization_roles(web_terminals)
    except ValueError:
        roles = {}
    for entry in authored_people(web_terminals):
        if not isinstance(entry, Mapping) or not entry_is_shared(dict(entry)):
            continue
        if sign_in_decides_tier(entry, web_terminals):
            continue
        try:
            login = effective_tier(entry, roles, web_terminals.get("default_tier"), strict=True)
        except UnresolvedRoleError:
            continue
        if login:
            cards.setdefault(login, []).append(str(entry.get("name")))
    return cards


def resolve_card_selection(host: BuildProfile, tiers: Mapping[str, BuildProfile]) -> CardSelection:
    """Resolve the root app lines for the host, each tier file and each roster card.

    Args:
        host: The resolved root profile (:func:`deployment_profiles`).
        tiers: The resolved tier profiles by file stem.

    Returns:
        The host's choices, each tier's base result and each card's result.

    Raises:
        BuildProfileError: An app line names an unknown card or ``user:``, a
            ``user:`` matching only a shared card, ``tier:`` of a shared login,
            two equally specific members with different values for one render
            (``app_access_conflict``), or a ``panel_hidden``/``access`` key
            selecting no render the line shows (``app_key_unshown``).
    """
    from osprey_connectors.errors import BuildProfileError

    roster = _load_roster(host)
    shared = roster.shared if roster is not None else set()
    lines = [_parse_line(app, entry) for app, entry in sorted(host.apps.items())]
    if roster is not None:
        for line in lines:
            _check_line_members(line, roster)
    audience = _shared_cards(host)

    def result(tier: str, apps: list[tuple[str, AppChoice]]) -> EffectiveResult:
        cards = tuple(audience.get(tier, ()))
        return EffectiveResult(
            tier_file=tier,
            writes=_writes(tiers[tier]),
            audience="shared" if cards else "person",
            shared_cards=cards,
            apps=tuple(apps),
        )

    host_apps: list[tuple[str, AppChoice]] = []
    tier_apps: dict[str, list[tuple[str, AppChoice]]] = {tier: [] for tier in tiers}
    people = [] if roster is None else [c for c in roster.cards if _card_tier(c) in tiers]
    card_apps: dict[str, list[tuple[str, AppChoice]]] = {str(c["name"]): [] for c in people}

    lists_shows = {tier: _lists_shows(profile) for tier, profile in tiers.items()}
    for line in lines:
        host_reach, tier_reach, card_reach = _line_reach(
            _members(line),
            line.shown,
            lists_shows=lists_shows,
            people=people,
            roster=roster,
            shared=shared,
        )
        host_apps.append((line.app, _choice(line, host_reach)))
        for tier, reach in tier_reach:
            tier_apps[tier].append((line.app, _choice(line, reach)))
        for name, reach in card_reach:
            card_apps[name].append((line.app, _choice(line, reach)))
        reaches = [host_reach, *(r for _t, r in tier_reach), *(r for _c, r in card_reach)]
        for key, mapping in (("panel_hidden", line.panel_hidden), ("access", line.access)):
            problems = _unshown_key_problems(
                line.app, key, mapping, reaches, judge_cards=roster is not None
            )
            if problems:
                raise BuildProfileError(problems[0])

    return CardSelection(
        host=tuple(host_apps),
        tiers={tier: result(tier, apps) for tier, apps in tier_apps.items()},
        cards={
            str(card["name"]): result(_card_tier(card), card_apps[str(card["name"])])  # type: ignore[arg-type]
            for card in people
        },
        roster=roster,
    )


# ---------------------------------------------------------------------------
# Render groups
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderGroup:
    """One render of a tier file: the cards whose results are equal.

    Every tier file has exactly one base group, named after the tier and
    carrying the tier's base result, whether or not a card uses it. A card
    whose result differs from its tier's base joins a derived group named by
    :func:`~osprey.deployment.web_terminals.render_naming.group_render_name`.
    A shared login is always one base group, named after it. The host render
    is not a group.

    Attributes:
        name: The render name.
        tier_file: The tier file stem the group renders from.
        base: Whether this is the tier file's base group.
        result: The result every card of the group shares.
        cards: The group's roster card names, sorted.
    """

    name: str
    tier_file: str
    base: bool
    result: EffectiveResult
    cards: tuple[str, ...]


def derive_render_groups(
    host: BuildProfile,
    tiers: Mapping[str, BuildProfile],
    *,
    selection: CardSelection | None = None,
) -> tuple[RenderGroup, ...]:
    """Group the deployment's cards into renders by their effective result.

    One base group per tier file, always (a cardless tier and the dispatch
    tier included), plus one derived group per distinct result that differs
    from its tier's base. A shared login is exactly one group named after it,
    whatever its line names (Decision 1a).

    Args:
        host: The resolved root profile (:func:`deployment_profiles`).
        tiers: The resolved tier profiles by file stem.
        selection: The resolved lines, when the caller already holds them;
            ``None`` resolves them here.

    Returns:
        The groups, by tier file, the base group first, then derived groups
        sorted by name.

    Raises:
        BuildProfileError: :func:`resolve_card_selection` refuses a line, or a
            derived group's name is already a tier's, a shared login's or
            another group's.
    """
    from osprey.deployment.web_terminals.render_naming import (
        RENDER_KIND_GROUP,
        group_render_name,
        render_kind_conflict,
    )
    from osprey_connectors.errors import BuildProfileError

    if selection is None:
        selection = resolve_card_selection(host, tiers)
    roster = selection.roster
    shared = roster.shared if roster is not None else set()
    groups: list[RenderGroup] = []
    for tier in sorted(tiers):
        base = selection.tiers[tier]
        members = sorted(c for c, r in selection.cards.items() if r.tier_file == tier)
        if tier in shared:
            result = selection.cards.get(tier, base)
            groups.append(RenderGroup(tier, tier, True, result, tuple(members)))
            continue
        by_result: dict[EffectiveResult, list[str]] = {}
        for card in members:
            by_result.setdefault(selection.cards[card], []).append(card)
        groups.append(RenderGroup(tier, tier, True, base, tuple(by_result.pop(base, ()))))
        derived = [
            RenderGroup(group_render_name(tier, base, result), tier, False, result, tuple(cards))
            for result, cards in by_result.items()
        ]
        groups.extend(sorted(derived, key=lambda g: g.name))
    seen: set[str] = set()
    for group in groups:
        if group.base:
            continue
        problem = render_kind_conflict(
            group.name, RENDER_KIND_GROUP, tiers=tuple(tiers), shared=shared, groups=seen
        )
        if problem is not None:
            raise BuildProfileError(problem)
        seen.add(group.name)
    return tuple(groups)


def host_result(host: BuildProfile, selection: CardSelection) -> EffectiveResult:
    """The host render's result: its apps, the root's writes, a person audience.

    Args:
        host: The resolved root profile.
        selection: The resolved lines (:func:`resolve_card_selection`).

    Returns:
        The result :func:`selection_for` builds the host's selection from;
        ``tier_file`` is the root file's name.
    """
    from osprey.utils.workspace import PROFILE_FILENAME

    return EffectiveResult(
        tier_file=PROFILE_FILENAME,
        writes=_writes(host),
        audience="person",
        shared_cards=(),
        apps=selection.host,
    )


def render_selections(
    host: BuildProfile, tiers: Mapping[str, BuildProfile]
) -> tuple[tuple[RenderGroup, ...], dict[str, LoginSelection]]:
    """Every render of the deployment and the selection each carries.

    The lines are resolved once (:func:`resolve_card_selection`), grouped
    (:func:`derive_render_groups`) and each render's access sets expanded
    against the roster (:func:`selection_for`), exactly as a shared card's set
    is expanded at render. With web terminals disabled there are no cards and
    no method, so any ``access`` set is refused as admitting no browser caller.

    Args:
        host: The resolved root profile (:func:`deployment_profiles`).
        tiers: The resolved tier profiles by file stem.

    Returns:
        ``(groups, selections)``: the groups as :func:`derive_render_groups`
        orders them, and each render's selection, the host's under the root
        file's name and each group's under its name.

    Raises:
        BuildProfileError: A line or group is refused, or an access set admits
            no browser caller.
    """
    from osprey.utils.workspace import PROFILE_FILENAME

    selection = resolve_card_selection(host, tiers)
    groups = derive_render_groups(host, tiers, selection=selection)
    roster = selection.roster
    cards = roster.cards if roster is not None else ()
    auth = (roster.method, roster.claim) if roster is not None else (None, None)
    selections = {
        PROFILE_FILENAME: selection_for(
            host_result(host, selection), login=PROFILE_FILENAME, cards=cards, auth=auth
        ),
        **{
            g.name: selection_for(g.result, login=g.tier_file, cards=cards, auth=auth)
            for g in groups
        },
    }
    return groups, selections


def selection_for(
    result: EffectiveResult,
    *,
    login: str,
    cards: Iterable[Mapping[str, Any]],
    auth: tuple[str | None, str | None],
) -> LoginSelection:
    """The selection one render carries, its access sets expanded.

    Each authored access set is spelled out with
    :func:`~osprey.deployment.web_terminals.roster.expand_login_principals`
    for *login*: a group passes its tier file, so ``self`` keeps meaning every
    card of that tier, not only the group's; the host passes ``ROOT_LOGIN``.

    Args:
        result: The render's result.
        login: The login the access sets expand for.
        cards: :func:`~osprey.deployment.web_terminals.roster.resolve_cards`'
            output (empty with web terminals disabled).
        auth: ``(method, claim)``: the deployment's parsed ``auth.method`` and
            ID-token claim, ``None`` when unset.

    Returns:
        The render's :class:`~osprey.apps.rules.LoginSelection`.

    Raises:
        BuildProfileError: An access set admits no browser caller.
    """
    from osprey.apps.rules import AppSelection, LoginSelection
    from osprey.deployment.web_terminals.roster import (
        APP_ENTRY_KIND,
        access_wire_value,
        app_access_refusal,
        expand_login_principals,
        resolve_access_principals,
    )
    from osprey_connectors.errors import BuildProfileError

    method, claim = auth
    cards = list(cards)

    def wire(app: str, authored: AccessValue) -> str | None:
        if authored is None:
            return None
        value = list(authored) if isinstance(authored, tuple) else authored
        principals = resolve_access_principals(
            {"kind": APP_ENTRY_KIND, "name": app, "login": login, "access": value}
        )
        resolved = expand_login_principals(
            principals, cards, login=login, method=method, claim=claim
        )
        refusal = app_access_refusal(resolved, login=login, app=app, method=method)
        if refusal is not None:
            raise BuildProfileError(refusal[1])
        return access_wire_value(resolved)

    return LoginSelection(
        audience=result.audience,
        apps={
            app: AppSelection(
                shown=choice.shown,
                access=wire(app, choice.access),
                panel_hidden=choice.panel_hidden,
            )
            for app, choice in result.apps
        },
        tier=result.writes,  # type: ignore[arg-type]
        shared_cards=result.shared_cards,
    )
