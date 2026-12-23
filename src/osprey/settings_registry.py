"""The settings registry — what each rendered-config setting is, read from one manifest.

Every key the framework renders into ``config.yml`` has a row in the packaged
config-key manifest (``osprey/profiles/config_key_manifest.yml``). This module is
the one runtime parser of that file: it turns the rows into typed records and
groups them into *setting families*, so a reader that needs to know what a
setting is — its label, its type, whether the agent may change it, which page
section shows it — asks the registry instead of keeping a table of its own.

The manifest carries three things this module reads:

* ``keys:`` — one row per dotted key. Beside the fields the config-key guard
  reads, a row may carry ``type``, ``values``, ``item`` (the type of a map's
  children), ``label``, ``group`` (the heading the page lists it under),
  ``secret`` (a credential the page never serves), ``runtime_write`` and
  ``derived_from``, and the change fields: ``proposable`` (a person may ask
  for a change to it on the settings page), ``direction`` (which way a change
  loosens it), ``acts_outside`` (the action it governs reaches beyond OSPREY)
  and ``strict`` (accepting a loosening change needs the name typed). A
  ``proposable`` row must state a ``direction``. A map's ``item`` may carry the
  change fields too: they answer for a child that has no row of its own. Every
  other field is kept verbatim in :attr:`KeyRow.raw`.
* ``page_sections:`` — the ordered ``{id, label, copy, provisional}`` list of
  settings-page sections; the one place a section name and its page copy live.
* ``setting_families:`` — ``id -> {label, meaning, scope, change_by,
  agent_may_change, safety, takes_effect, page, keys, protects_unlisted,
  exempts_unlisted}``.
* ``change_rules:`` — ``{accept_all_skips}``: the marks whose lines "accept
  all" leaves for the admin to decide one by one. Absent, every mark is
  skipped. A line's reason is always optional; no rule asks for one.
* ``change_copy:`` — every word of the settings-changes flow that is not a
  page section's own, as page copy (text, or lists and maps of text), plus an
  optional ``provisional`` flag.
* ``admin_shows:`` — which requests row the admin login's first screen shows
  (:class:`AdminShows`). Absent, ``incoming``.

Direction grammar. ``direction`` takes one of four forms: ``strict-first`` (an
enum whose ``values`` run from strictest to loosest), ``{safe: <value>}`` (the
one value that is safe; leaving it loosens), ``{range: low-safe}`` or
``{range: high-safe}`` (a number whose lower, or higher, values are safer) and
``{members: [...]}`` (a list whose listed members are the safe set; dropping
one loosens).

Family grammar. A family's ``keys`` are globs in manifest key syntax: a ``<name>``
segment stands for one segment, and a trailing ``.*`` stands for the key and its
whole subtree. A key belongs to the family whose matching glob is the most
specific — more literal segments first, then fewer wildcards. Two families
matching a key equally well, a key no family matches, and a glob matching no key
are all load errors, so every key belongs to exactly one family.

Protection. A family with ``agent_may_change: false`` protects its globs; each is
emitted as a pattern with every placeholder turned into ``*`` and a trailing
``.*`` added unless it already has one. The single exception is an exact glob
claiming a ``runtime_write`` key, which is emitted bare: the runtime writes
beneath that path, so its subtree must stay open. A key of an
``agent_may_change: true`` family that a protected glob covers *directly* — the
glob is the key itself, or the key lies strictly below it — is an exemption,
and must be claimed by an exact glob so the exemption names one key. Coverage
through an ancestor never counts: a block that merely contains a protected key
is not exempted. ``protects_unlisted`` and ``exempts_unlisted`` cover paths no
manifest key declares, each entry a ``{path, reason}``.

Malformed data is refused at load with one :class:`SettingsRegistryError` that
lists every problem, each naming the key or family it concerns. The loader
imports only the standard library and PyYAML, so every process that reads a
setting — the build, the web server, the containers — can load it.
"""

from __future__ import annotations

import functools
import importlib.resources
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

#: Filename of the manifest shipped inside the ``osprey.profiles`` package.
PACKAGED_MANIFEST_FILENAME = "config_key_manifest.yml"

#: Top-level manifest sections this module reads. Every other section belongs
#: to the config-key guard and is ignored here.
_KEYS_SECTION = "keys"
_SECTIONS_SECTION = "page_sections"
_FAMILIES_SECTION = "setting_families"
_CHANGE_RULES_SECTION = "change_rules"
_CHANGE_COPY_SECTION = "change_copy"
_ADMIN_SHOWS_SECTION = "admin_shows"

#: The ``change_copy`` entry that flags its words as not yet settled.
_PROVISIONAL = "provisional"

#: The marks a change line can carry: a computed loosening or tightening, and an
#: action that reaches beyond OSPREY.
CHANGE_MARKS = ("loosens", "tightens", "acts_outside")


class SettingsRegistryError(ValueError):
    """The manifest's registry data is malformed; the message names each key or family."""


class Scope(StrEnum):
    """Where a family's value is decided — a ladder from widest to narrowest.

    Each rung may set what the rungs below it name, never what a wider rung
    names: the deployment profile sets every value, an access level's tier file
    sets ``tier`` and ``login`` values, and one person's file only ``login``
    values. :meth:`SettingsRegistry.scope_of_path` gives any config path its rung.
    """

    #: One value for the whole deployment.
    DEPLOYMENT = "deployment"
    #: A value a tier may set differently.
    TIER = "tier"
    #: A value the access level or one person may set: this login only.
    LOGIN = "login"


class ChangeBy(StrEnum):
    """Who changes a family's value."""

    #: An edit to the deployment profile.
    PROFILE = "profile"
    #: The build, from other inputs; the profile does not set it directly.
    BUILD = "build"
    #: The settings page itself, for the login that uses it; no file names it.
    PAGE = "page"


class TakesEffect(StrEnum):
    """When a change reaches the running deployment."""

    #: Build, then recreate the containers.
    REBUILD = "rebuild"
    #: At once, in the running terminal; nothing is built or restarted.
    LIVE = "live"


class AdminShows(StrEnum):
    """Which requests row the admin login's first screen shows."""

    #: The requests waiting for the admin, in place of the admin's own.
    INCOMING = "incoming"
    #: Both the admin's own requests and the requests waiting for it.
    BOTH = "both"


class ValueType(StrEnum):
    """The type of a setting's value, as the settings page renders it."""

    BOOL = "bool"
    #: One of a fixed list of ``values``.
    ENUM = "enum"
    INT = "int"
    NUMBER = "number"
    TEXT = "text"
    LIST = "list"
    #: A mapping; ``item`` gives the type of its children.
    MAP = "map"


#: Per-key fields this module reads; a row's other fields belong to the
#: config-key guard and pass through in :attr:`KeyRow.raw` unchecked.
_KEY_FIELDS = frozenset(
    {
        "type",
        "values",
        "item",
        "label",
        "group",
        "secret",
        "runtime_write",
        "derived_from",
        "proposable",
        "direction",
        "acts_outside",
        "strict",
    }
)

#: The change fields, on a key row or on a map's ``item``.
_CHANGE_FLAGS = ("proposable", "acts_outside", "strict")

#: Fields of an ``item`` spec (the type of a map's children, and the change
#: fields of a child with no row of its own).
_ITEM_FIELDS = frozenset({"type", "values", "direction", *_CHANGE_FLAGS})

#: Fields of the ``change_rules`` block.
_CHANGE_RULES_FIELDS = ("accept_all_skips",)

#: Fields of one ``page_sections`` entry.
_SECTION_FIELDS = frozenset({"id", "label", "copy", "provisional"})

#: Fields every family must carry.
_FAMILY_REQUIRED = (
    "label",
    "meaning",
    "scope",
    "change_by",
    "agent_may_change",
    "safety",
    "takes_effect",
    "keys",
)

#: Fields a family may carry.
_FAMILY_FIELDS = frozenset(_FAMILY_REQUIRED) | {"page", "protects_unlisted", "exempts_unlisted"}

#: Fields of one ``protects_unlisted`` / ``exempts_unlisted`` entry.
_UNLISTED_FIELDS = frozenset({"path", "reason"})


class DirectionKind(StrEnum):
    """How a setting's values order from safe to loose (see the module's direction grammar)."""

    #: An enum whose ``values`` run from strictest to loosest.
    STRICT_FIRST = "strict-first"
    #: One value is safe; any other loosens.
    SAFE = "safe"
    #: A number; :attr:`Direction.value` is ``low-safe`` or ``high-safe``.
    RANGE = "range"
    #: A list; :attr:`Direction.value` is the safe set of members.
    MEMBERS = "members"


#: The two ends a ``range`` direction may name as safe.
RANGE_ENDS = ("low-safe", "high-safe")


@dataclass(frozen=True, slots=True)
class Direction:
    """Which way a change to a setting loosens it.

    Attributes:
        kind: The direction's form.
        value: The safe value (``safe``), the safe end (``range``), the safe
            set as a tuple (``members``), or ``None`` (``strict-first``).
    """

    kind: DirectionKind
    value: Any = None


@dataclass(frozen=True, slots=True)
class ChangeFields:
    """What the change workflow needs to know of one setting.

    Attributes:
        proposable: Whether a person may ask for a change to it on the page.
        direction: Which way a change loosens it, or ``None``.
        acts_outside: Whether the action it governs reaches beyond OSPREY.
        strict: Whether accepting a loosening change needs the name typed.
    """

    proposable: bool = False
    direction: Direction | None = None
    acts_outside: bool = False
    strict: bool = False


@dataclass(frozen=True, slots=True)
class ChangeRules:
    """The manifest's ``change_rules``: which marked lines "accept all" skips.

    Attributes:
        accept_all_skips: The marks whose lines "accept all" leaves undecided.
    """

    accept_all_skips: frozenset[str] = frozenset(CHANGE_MARKS)


@dataclass(frozen=True, slots=True)
class PageSection:
    """One settings-page section.

    Attributes:
        id: Stable identity a family's ``page`` names.
        label: The section heading.
        copy: Read-only view of the section's page copy: sentences, value
            words and empty states, as text or as lists and maps of text. The
            page writes these words; it never composes its own.
        provisional: Whether the owner has yet to settle the label and copy.
    """

    id: str
    label: str
    copy: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    provisional: bool = False


@dataclass(frozen=True, slots=True)
class UnlistedPath:
    """A path no manifest key declares, protected or exempted by a family.

    Attributes:
        path: Dotted path in manifest key syntax.
        reason: Why the path needs the entry.
    """

    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class KeyRow:
    """One manifest key, with the registry fields typed.

    Attributes:
        dotted: The key in manifest syntax, e.g. ``approval.tools.<tool>``.
        type: The value type, or ``None`` when the row declares none.
        values: The allowed values of an ``enum``; empty otherwise.
        item: The type of a map's children (``type`` and optional ``values``),
            or ``None``.
        label: The settings-page label, or ``None``.
        group: The heading the settings page lists the key under, or ``None``.
        secret: Whether the value is a credential: the settings page never
            serves it.
        runtime_write: Whether the running deployment writes beneath this path.
        derived_from: The phrase naming what the build derives the key from,
            or ``None`` for a key the profile sets.
        change: The key's own change fields.
        item_change: The change fields of a child of this map with no row of
            its own, from the ``item`` spec, or ``None``.
        raw: Read-only view of the whole manifest row.
    """

    dotted: str
    type: ValueType | None = None
    values: tuple[Any, ...] = ()
    item: Mapping[str, Any] | None = None
    label: str | None = None
    group: str | None = None
    secret: bool = False
    runtime_write: bool = False
    derived_from: str | None = None
    change: ChangeFields = ChangeFields()
    item_change: ChangeFields | None = None
    raw: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def proposable(self) -> bool:
        """Whether a person may ask for a change to this key on the page."""
        return self.change.proposable

    @property
    def direction(self) -> Direction | None:
        """Which way a change to this key loosens it, or ``None``."""
        return self.change.direction

    @property
    def acts_outside(self) -> bool:
        """Whether the action this key governs reaches beyond OSPREY."""
        return self.change.acts_outside

    @property
    def strict(self) -> bool:
        """Whether accepting a loosening change to this key needs its name typed."""
        return self.change.strict


@dataclass(frozen=True, slots=True)
class Family:
    """One setting family — keys that share their meaning and their rules.

    Attributes:
        id: Stable identity, the key under ``setting_families``.
        label: The family's name in OSPREY words.
        meaning: What the family's settings decide.
        scope: Where its value is decided.
        change_by: Who changes it.
        agent_may_change: Whether the agent may write the family's own keys.
        safety: Whether the family bears on operational safety.
        takes_effect: When a change reaches the deployment.
        page: The page section showing the family, or ``None``.
        keys: Globs in manifest key syntax claiming the family's keys.
        protects_unlisted: Protection-only globs for paths no key declares.
        exempts_unlisted: Exact exemption paths no key declares.
    """

    id: str
    label: str
    meaning: str
    scope: Scope
    change_by: ChangeBy
    agent_may_change: bool
    safety: bool
    takes_effect: TakesEffect
    page: str | None
    keys: tuple[str, ...]
    protects_unlisted: tuple[UnlistedPath, ...] = ()
    exempts_unlisted: tuple[UnlistedPath, ...] = ()


@dataclass(frozen=True, slots=True)
class _Glob:
    """A parsed glob: its literal-or-wildcard segments and whether it claims a subtree."""

    #: Segments before any trailing ``*``; ``None`` marks a one-segment wildcard.
    parts: tuple[str | None, ...]
    #: Whether a trailing ``.*`` extends the glob to the subtree.
    subtree: bool

    @property
    def exact(self) -> bool:
        """Whether the glob names exactly one key."""
        return not self.subtree and None not in self.parts

    def specificity(self) -> tuple[int, int]:
        """Ordering key: more literal segments, then fewer wildcards."""
        literal = sum(part is not None for part in self.parts)
        wildcards = len(self.parts) - literal + int(self.subtree)
        return (literal, -wildcards)

    def prefix_matches(self, key: tuple[str, ...]) -> bool:
        """Whether the glob's segments match the first segments of ``key``."""
        return len(key) >= len(self.parts) and all(
            part is None or part == segment for part, segment in zip(self.parts, key, strict=False)
        )

    def matches(self, key: tuple[str, ...]) -> bool:
        """Whether the glob claims ``key`` under the family grammar."""
        if not self.prefix_matches(key):
            return False
        return self.subtree or len(key) == len(self.parts)

    def covers_directly(self, key: tuple[str, ...], *, emitted_subtree: bool) -> bool:
        """Whether the pattern this glob emits covers ``key`` without the ancestor rule.

        The glob itself counts, and so does a key strictly below it when the
        emitted pattern reaches the subtree; the prefix of a written ``.*``
        glob does not, so a block is never exempted by being a glob's root.
        """
        if not self.prefix_matches(key):
            return False
        if len(key) == len(self.parts):
            return not self.subtree
        return emitted_subtree

    def pattern(self, *, subtree: bool) -> str:
        """The glob as a protection pattern, placeholders written as ``*``."""
        segments = ["*" if part is None else part for part in self.parts]
        if subtree:
            segments.append("*")
        return ".".join(segments)


def _path_segments(path: str | Sequence[str]) -> tuple[str, ...]:
    """A config path's segments, every dotted segment expanded."""
    if isinstance(path, str):
        path = (path,)
    return tuple(part for dotted in path for part in dotted.split("."))


def _parse_glob(text: str) -> _Glob:
    """Parse ``text`` in manifest key syntax; ``<name>`` and ``*`` stand for one segment."""
    segments = text.split(".")
    subtree = segments[-1] == "*"
    if subtree:
        segments = segments[:-1]
    parts = tuple(
        None if segment == "*" or (segment.startswith("<") and segment.endswith(">")) else segment
        for segment in segments
    )
    return _Glob(parts=parts, subtree=subtree)


def _split(dotted: str) -> tuple[str, ...]:
    return tuple(dotted.split("."))


def _protected_globs(
    keys: Mapping[str, KeyRow], families: Iterable[Family]
) -> Iterator[tuple[_Glob, bool]]:
    """Each protected glob with whether its emitted pattern reaches the subtree."""
    for family in families:
        if family.agent_may_change:
            continue
        for text in family.keys:
            glob = _parse_glob(text)
            row = keys.get(text)
            bare = glob.exact and row is not None and row.runtime_write
            yield glob, not bare
        for entry in family.protects_unlisted:
            glob = _parse_glob(entry.path)
            yield glob, glob.subtree


def _directly_protected(key: tuple[str, ...], protected: Iterable[tuple[_Glob, bool]]) -> bool:
    """Whether some protected glob covers ``key`` directly (see :meth:`_Glob.covers_directly`)."""
    return any(glob.covers_directly(key, emitted_subtree=subtree) for glob, subtree in protected)


def key_path_matches(pattern: str, key_path: Sequence[str]) -> bool:
    """Whether ``key_path`` is covered by one protection pattern.

    ``key_path`` is one entry per key *segment*, never a dotted string: a raw
    key may legitimately contain a ``.`` (an MCP server named ``evil.srv``) and
    splitting it again would turn one segment into two. The *pattern* is still
    split on ``.``, which is sound because patterns are authored in code or
    emitted from manifest globs, and no segment of one contains a dot.

    Segment-wise:

    * a literal segment must match exactly, and a ``*`` segment matches any one
      segment (``mcpServers.*.command`` covers every server's command line);
    * a *trailing* ``*`` matches the rest of the key, including nothing at all,
      so ``control_system.*`` covers ``control_system`` itself as well as
      everything below it — a writer that replaced the whole block with a scalar
      would otherwise slip past a rule that only guarded its children;
    * a key that is a strict *ancestor* of a pattern is covered too, because
      writing the ancestor rewrites the protected descendant. Only prefixes of
      the pattern qualify, never unrelated siblings under the same root:
      ``services`` is protected because a protected path lives beneath it,
      while ``services.orbit.enabled`` is not.
    """
    pattern_parts = pattern.split(".")
    wildcard_tail = pattern_parts[-1] == "*"
    if wildcard_tail:
        pattern_parts = pattern_parts[:-1]
    key_parts = tuple(key_path)

    shared = min(len(pattern_parts), len(key_parts))
    for index in range(shared):
        if pattern_parts[index] != "*" and pattern_parts[index] != key_parts[index]:
            return False
    if len(key_parts) <= len(pattern_parts):
        return True  # the pattern itself, or an ancestor of it
    return wildcard_tail


@dataclass(frozen=True, slots=True)
class SettingsRegistry:
    """The registry: every key, its family, and the page sections.

    Attributes:
        keys: Every manifest key by dotted name, in manifest order.
        families: The setting families, in manifest order.
        sections: The page sections, in page order.
        change_rules: Which marked change lines "accept all" skips.
        change_copy: Read-only view of the settings-changes flow's words (the
            manifest's ``change_copy`` block without its ``provisional`` flag).
        change_copy_provisional: Whether the owner has yet to settle those words.
        admin_shows: Which requests row the admin's first screen shows.
    """

    keys: Mapping[str, KeyRow]
    families: tuple[Family, ...]
    sections: tuple[PageSection, ...]
    #: Each key's family id, resolved once at load.
    _family_ids: Mapping[str, str] = field(repr=False, compare=False)
    change_rules: ChangeRules = ChangeRules()
    change_copy: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    change_copy_provisional: bool = False
    admin_shows: AdminShows = AdminShows.INCOMING
    #: The protection table, filled on first use by :meth:`_protection`.
    _protection_memo: dict[str, tuple[tuple[str, ...], frozenset[tuple[str, ...]]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: Each key as a parsed glob, by depth, filled on first use by :meth:`scope_of_path`.
    _key_globs_memo: dict[int, tuple[tuple[str, _Glob], ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def family_of(self, dotted: str) -> Family:
        """The family a manifest key belongs to.

        Raises:
            KeyError: ``dotted`` is not a manifest key.
        """
        return self._family(self._family_ids[dotted])

    def scope_of_path(self, path: str | Sequence[str]) -> Scope | None:
        """The rung of the ladder that decides the config value at ``path``.

        ``path`` is a dotted string or a sequence of segments; a segment written
        dotted is expanded first, so ``("approval.tools", "x")`` reads as three
        segments. A path that is, or lies below, a manifest key takes the scope
        of that nearest key's family — a ``<name>`` segment of a key standing for
        any one segment — unless a family glob deeper than that key claims the
        path, which then decides: a tool no key names under a map key is still
        classified by the glob for one tool. A path under no key is classified
        by the most specific family glob claiming it, and ``None`` is returned
        when nothing does. A glob claims every path at or below what it names.
        """
        segments = _path_segments(path)
        depth, family_id = self._nearest_key_family(segments)
        best: tuple[tuple[int, int], str] | None = None
        for family in self.families:
            for text in family.keys:
                glob = _parse_glob(text)
                if len(glob.parts) <= depth or not glob.prefix_matches(segments):
                    continue
                score = glob.specificity()
                if best is None or score > best[0]:
                    best = (score, family.id)
        if best is not None:
            family_id = best[1]
        return None if family_id is None else self._family(family_id).scope

    def key_row(self, dotted: str | Sequence[str]) -> KeyRow | None:
        """The row that answers for the setting at ``dotted``, or ``None``.

        ``dotted`` is spelled as for :meth:`scope_of_path`. A manifest key
        answers with its own row; otherwise the most specific placeholder key of
        the same depth does. A path no row answers for may still be a child of
        a map key, whose ``item`` spec stands for it.
        """
        segments = _path_segments(dotted)
        exact = self.keys.get(".".join(segments))
        if exact is not None:
            return exact
        matches = [
            (glob.specificity(), key)
            for key, glob in self._key_globs().get(len(segments), ())
            if glob.matches(segments)
        ]
        return self.keys[max(matches)[1]] if matches else None

    def change_fields(self, dotted: str | Sequence[str]) -> ChangeFields | None:
        """The change fields of the setting at ``dotted``, or ``None`` when no row answers.

        ``dotted`` is spelled as for :meth:`scope_of_path`. The row
        :meth:`key_row` resolves answers; otherwise the ``item`` of the map key
        directly above, so a tool with no row of its own under
        ``approval.tools`` answers with that map's item spec.
        """
        row = self.key_row(dotted)
        if row is not None:
            return row.change
        parent = self.keys.get(".".join(_path_segments(dotted)[:-1]))
        if parent is not None and parent.item_change is not None:
            return parent.item_change
        return None

    def is_keyed(self, path: str | Sequence[str]) -> bool:
        """Whether ``path`` is, or lies below, a manifest key.

        ``path`` is spelled as for :meth:`scope_of_path`; a ``<name>`` segment
        of a key stands for any one segment.
        """
        return self._nearest_key_family(_path_segments(path))[0] > 0

    def is_secret(self, path: str | Sequence[str]) -> bool:
        """Whether ``path`` is, or lies below, a key the manifest marks secret.

        ``path`` is spelled as for :meth:`scope_of_path`; a ``<name>`` or ``*``
        segment of a key stands for any one segment.
        """
        segments = _path_segments(path)
        return any(
            row.secret and _parse_glob(dotted).prefix_matches(segments)
            for dotted, row in self.keys.items()
        )

    def _nearest_key_family(self, segments: tuple[str, ...]) -> tuple[int, str | None]:
        """The depth and family id of the deepest key at or above ``segments``.

        A key spelled exactly as the prefix wins; otherwise the most specific
        placeholder key matching it. ``(0, None)`` when no key lies above.
        """
        by_depth = self._key_globs()
        for depth in range(len(segments), 0, -1):
            prefix = segments[:depth]
            dotted = ".".join(prefix)
            if dotted in self._family_ids:
                return depth, self._family_ids[dotted]
            matches = [
                (glob.specificity(), key)
                for key, glob in by_depth.get(depth, ())
                if glob.matches(prefix)
            ]
            if matches:
                return depth, self._family_ids[max(matches)[1]]
        return 0, None

    def _key_globs(self) -> dict[int, tuple[tuple[str, _Glob], ...]]:
        """Every key holding a placeholder as a glob, grouped by depth, computed once."""
        memo = self._key_globs_memo
        if not memo:
            grouped: dict[int, list[tuple[str, _Glob]]] = {}
            for dotted in self._family_ids:
                glob = _parse_glob(dotted)
                if None in glob.parts:
                    grouped.setdefault(len(glob.parts), []).append((dotted, glob))
            memo.update({depth: tuple(rows) for depth, rows in grouped.items()})
            memo.setdefault(0, ())
        return memo

    def agent_protected_patterns(self) -> tuple[str, ...]:
        """The rendered-config patterns an agent-side writer may not set, in manifest order."""
        patterns = dict.fromkeys(
            glob.pattern(subtree=subtree)
            for glob, subtree in _protected_globs(self.keys, self.families)
        )
        return tuple(patterns)

    def agent_exemptions(self) -> frozenset[tuple[str, ...]]:
        """Exact key paths a protected pattern covers but the agent may change."""
        protected = tuple(_protected_globs(self.keys, self.families))
        exemptions: set[tuple[str, ...]] = set()
        for dotted, family_id in self._family_ids.items():
            key = _split(dotted)
            if self._family(family_id).agent_may_change and _directly_protected(key, protected):
                exemptions.add(key)
        for family in self.families:
            exemptions.update(_split(entry.path) for entry in family.exempts_unlisted)
        return frozenset(exemptions)

    def agent_may_change(self, path: Sequence[str]) -> bool:
        """Whether an agent-side writer may set the rendered-config key at ``path``.

        ``path`` is the key as segments (see :func:`key_path_matches`). A key is
        closed to the agent when some pattern of :meth:`agent_protected_patterns`
        covers it and :meth:`agent_exemptions` does not name it exactly.
        Exemptions are consulted last and only subtract, and their membership is
        exact: exempting ``hooks.debug`` does not open the ``hooks`` block.
        """
        key = tuple(path)
        patterns, exemptions = self._protection()
        if not any(key_path_matches(pattern, key) for pattern in patterns):
            return True
        return key in exemptions

    def _protection(self) -> tuple[tuple[str, ...], frozenset[tuple[str, ...]]]:
        """The protected patterns and exemptions, computed once per registry."""
        memo = self._protection_memo
        if "table" not in memo:
            memo["table"] = (self.agent_protected_patterns(), self.agent_exemptions())
        return memo["table"]

    def runtime_write_path_keys(self) -> tuple[str, ...]:
        """The keys whose paths the running deployment writes beneath, in manifest order."""
        return tuple(dotted for dotted, row in self.keys.items() if row.runtime_write)

    def derived_key_phrases(self) -> Mapping[str, str]:
        """Each build-derived key with the phrase naming what it is derived from."""
        return MappingProxyType(
            {
                dotted: row.derived_from
                for dotted, row in self.keys.items()
                if row.derived_from is not None
            }
        )

    def _family(self, family_id: str) -> Family:
        return next(family for family in self.families if family.id == family_id)


class _Problems:
    """Collects validation problems so one error can report them all."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, message: str) -> None:
        self.items.append(message)

    def raise_if_any(self, path: Path) -> None:
        if self.items:
            listing = "\n".join(f"  - {item}" for item in self.items)
            raise SettingsRegistryError(f"{path}: malformed settings registry:\n{listing}")


def _check_type_spec(where: str, spec: Mapping[str, Any], problems: _Problems) -> None:
    """Validate a ``type``/``values`` pair (a key row or an ``item``)."""
    kind = spec.get("type")
    if kind is not None and kind not in ValueType.__members__.values():
        problems.add(f"{where}: unknown type {kind!r}")
    values = spec.get("values")
    if values is not None and not isinstance(values, list):
        problems.add(f"{where}: values must be a list")
    if kind == ValueType.ENUM and not values:
        problems.add(f"{where}: type enum needs values")


def _parse_direction(where: str, spec: Mapping[str, Any], problems: _Problems) -> Direction | None:
    """Validate the ``direction`` of a key row or an ``item`` against its type."""
    raw = spec.get("direction")
    if raw is None:
        return None
    kind, values = spec.get("type"), spec.get("values")
    if raw == DirectionKind.STRICT_FIRST:
        if not (isinstance(values, list) and len(values) > 1):
            problems.add(f"{where}: direction strict-first needs at least two values")
            return None
        return Direction(DirectionKind.STRICT_FIRST)
    if not (isinstance(raw, Mapping) and len(raw) == 1):
        problems.add(
            f"{where}: direction must be strict-first or one of {{safe: <value>}}, "
            "{range: low-safe|high-safe}, {members: [...]}"
        )
        return None
    [(form, value)] = raw.items()
    if form == DirectionKind.SAFE:
        if isinstance(values, list) and value not in values:
            problems.add(f"{where}: direction safe value {value!r} is not one of its values")
            return None
        if kind == ValueType.BOOL and not isinstance(value, bool):
            problems.add(f"{where}: direction safe value of a bool must be true or false")
            return None
        return Direction(DirectionKind.SAFE, value)
    if form == DirectionKind.RANGE:
        if kind not in (ValueType.INT, ValueType.NUMBER):
            problems.add(f"{where}: direction range needs type int or number")
            return None
        if value not in RANGE_ENDS:
            problems.add(f"{where}: direction range must be low-safe or high-safe")
            return None
        return Direction(DirectionKind.RANGE, value)
    if form == DirectionKind.MEMBERS:
        if kind != ValueType.LIST:
            problems.add(f"{where}: direction members needs type list")
            return None
        if not (isinstance(value, list) and value):
            problems.add(f"{where}: direction members must be a non-empty list")
            return None
        return Direction(DirectionKind.MEMBERS, tuple(value))
    problems.add(f"{where}: unknown direction form {form!r}")
    return None


def _parse_change(where: str, spec: Mapping[str, Any], problems: _Problems) -> ChangeFields:
    """Validate the change fields of a key row or an ``item``."""
    for flag in _CHANGE_FLAGS:
        if flag in spec and not isinstance(spec[flag], bool):
            problems.add(f"{where}: {flag} must be true or false")
    direction = _parse_direction(where, spec, problems)
    proposable = spec.get("proposable") is True
    if proposable and spec.get("direction") is None:
        problems.add(f"{where}: a proposable setting needs a direction")
    return ChangeFields(
        proposable=proposable,
        direction=direction,
        acts_outside=spec.get("acts_outside") is True,
        strict=spec.get("strict") is True,
    )


def _parse_change_rules(raw: Any, problems: _Problems) -> ChangeRules:
    """Validate the ``change_rules`` block; absent, the strictest rules."""
    if raw is None:
        return ChangeRules()
    if not isinstance(raw, Mapping):
        problems.add(f"{_CHANGE_RULES_SECTION} must be a mapping")
        return ChangeRules()
    for name in sorted(set(raw) - set(_CHANGE_RULES_FIELDS)):
        problems.add(f"{_CHANGE_RULES_SECTION}: unknown field {name!r}")
    parsed: dict[str, frozenset[str]] = {}
    for name in _CHANGE_RULES_FIELDS:
        where = f"{_CHANGE_RULES_SECTION} {name}"
        entries = raw.get(name)
        if not isinstance(entries, list) or not all(
            isinstance(entry, str) and entry.strip() for entry in entries
        ):
            problems.add(f"{where}: must be a list of names")
            continue
        for entry in entries:
            if entry not in CHANGE_MARKS:
                problems.add(f"{where}: {entry!r} is not a mark, one of {list(CHANGE_MARKS)}")
        parsed[name] = frozenset(entries)
    if len(parsed) != len(_CHANGE_RULES_FIELDS):
        return ChangeRules()
    return ChangeRules(**parsed)


def _parse_key(dotted: str, row: Any, problems: _Problems) -> KeyRow:
    where = f"key {dotted!r}"
    if not isinstance(row, Mapping):
        problems.add(f"{where}: row must be a mapping")
        return KeyRow(dotted=dotted)
    _check_type_spec(where, row, problems)
    item = row.get("item")
    item_view: Mapping[str, Any] | None = None
    item_change: ChangeFields | None = None
    if item is not None:
        if not isinstance(item, Mapping):
            problems.add(f"{where}: item must be a mapping")
        else:
            for name in sorted(set(item) - _ITEM_FIELDS):
                problems.add(f"{where}: item has unknown field {name!r}")
            if "type" not in item:
                problems.add(f"{where}: item needs a type")
            _check_type_spec(f"{where} item", item, problems)
            if any(name in item for name in ("direction", *_CHANGE_FLAGS)):
                item_change = _parse_change(f"{where} item", item, problems)
            item_view = MappingProxyType(
                {
                    name: tuple(value) if isinstance(value, list) else value
                    for name, value in item.items()
                }
            )
    for flag in ("runtime_write", "secret"):
        if flag in row and not isinstance(row[flag], bool):
            problems.add(f"{where}: {flag} must be true or false")
    for text in ("label", "group", "derived_from"):
        if text in row and not (isinstance(row[text], str) and row[text].strip()):
            problems.add(f"{where}: {text} must be a non-empty string")
    if "group" in row and "label" not in row:
        problems.add(f"{where}: group needs a label")
    change = _parse_change(where, row, problems)
    kind = row.get("type")
    values = row.get("values")
    return KeyRow(
        dotted=dotted,
        type=(
            ValueType(kind)
            if isinstance(kind, str) and kind in ValueType.__members__.values()
            else None
        ),
        values=tuple(values) if isinstance(values, list) else (),
        item=item_view,
        label=row.get("label"),
        group=row.get("group"),
        secret=row.get("secret") is True,
        runtime_write=row.get("runtime_write") is True,
        derived_from=row.get("derived_from"),
        change=change,
        item_change=item_change,
        raw=MappingProxyType(dict(row)),
    )


def _parse_sections(raw: Any, problems: _Problems) -> tuple[PageSection, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        problems.add(f"{_SECTIONS_SECTION} must be a list")
        return ()
    sections: list[PageSection] = []
    for index, entry in enumerate(raw):
        where = f"page section #{index}"
        if not isinstance(entry, Mapping):
            problems.add(f"{where}: must be a mapping")
            continue
        for name in sorted(set(entry) - _SECTION_FIELDS):
            problems.add(f"{where}: unknown field {name!r}")
        section_id, label = entry.get("id"), entry.get("label")
        if not isinstance(section_id, str) or not isinstance(label, str):
            problems.add(f"{where}: needs a string id and label")
            continue
        if any(section.id == section_id for section in sections):
            problems.add(f"page section {section_id!r}: duplicate id")
        provisional = entry.get("provisional", False)
        if not isinstance(provisional, bool):
            problems.add(f"page section {section_id!r}: provisional must be true or false")
        copy: Mapping[str, Any] = MappingProxyType({})
        raw_copy = entry.get("copy", {})
        if isinstance(raw_copy, Mapping):
            copy = _freeze_copy(f"page section {section_id!r} copy", raw_copy, problems)
        else:
            problems.add(f"page section {section_id!r}: copy must be a map")
        sections.append(
            PageSection(id=section_id, label=label, copy=copy, provisional=provisional is True)
        )
    return tuple(sections)


def _freeze_copy(where: str, value: Any, problems: _Problems) -> Any:
    """Return *value* as read-only page copy: text, or lists and maps of text.

    A map's keys are names the page looks the words up by; every leaf is a
    non-empty string.
    """
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for name, child in value.items():
            if not isinstance(name, str):
                problems.add(f"{where}: every name must be a string, not {name!r}")
                continue
            frozen[name] = _freeze_copy(f"{where}.{name}", child, problems)
        return MappingProxyType(frozen)
    if isinstance(value, list):
        return tuple(
            _freeze_copy(f"{where}[{index}]", child, problems) for index, child in enumerate(value)
        )
    if not (isinstance(value, str) and value.strip()):
        problems.add(f"{where}: must be non-empty text, not {value!r}")
    return value


def _parse_change_copy(raw: Any, problems: _Problems) -> tuple[Mapping[str, Any], bool]:
    """The ``change_copy`` block as read-only page copy, and its provisional flag."""
    if raw is None:
        return MappingProxyType({}), False
    if not isinstance(raw, Mapping):
        problems.add(f"{_CHANGE_COPY_SECTION} must be a map")
        return MappingProxyType({}), False
    provisional = raw.get(_PROVISIONAL, False)
    if not isinstance(provisional, bool):
        problems.add(f"{_CHANGE_COPY_SECTION}.{_PROVISIONAL} must be true or false")
    words = {name: part for name, part in raw.items() if name != _PROVISIONAL}
    return _freeze_copy(_CHANGE_COPY_SECTION, words, problems), provisional is True


def _parse_admin_shows(raw: Any, problems: _Problems) -> AdminShows:
    if raw is None:
        return AdminShows.INCOMING
    shows = _vocabulary(_ADMIN_SHOWS_SECTION, "value", raw, AdminShows, problems)
    return shows if shows is not None else AdminShows.INCOMING


def _parse_unlisted(where: str, raw: Any, problems: _Problems) -> tuple[UnlistedPath, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        problems.add(f"{where} must be a list")
        return ()
    entries: list[UnlistedPath] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            problems.add(f"{where}: each entry must be a mapping")
            continue
        for name in sorted(set(entry) - _UNLISTED_FIELDS):
            problems.add(f"{where}: unknown field {name!r}")
        path, reason = entry.get("path"), entry.get("reason")
        if not isinstance(path, str) or not (isinstance(reason, str) and reason.strip()):
            problems.add(f"{where}: each entry needs a path and a reason")
            continue
        entries.append(UnlistedPath(path=path, reason=reason))
    return tuple(entries)


def _vocabulary(where: str, name: str, value: Any, enum: type[StrEnum], problems: _Problems):
    if value in enum.__members__.values():
        return enum(value)
    allowed = ", ".join(member.value for member in enum)
    problems.add(f"{where}: unknown {name} {value!r} (one of {allowed})")
    return None


def _parse_family(family_id: str, raw: Any, problems: _Problems) -> Family | None:
    where = f"family {family_id!r}"
    if not isinstance(raw, Mapping):
        problems.add(f"{where}: must be a mapping")
        return None
    for name in sorted(set(raw) - _FAMILY_FIELDS):
        problems.add(f"{where}: unknown field {name!r}")
    missing = [name for name in _FAMILY_REQUIRED if name not in raw]
    if missing:
        problems.add(f"{where}: missing {', '.join(missing)}")
        return None
    for name in ("label", "meaning"):
        if not (isinstance(raw[name], str) and raw[name].strip()):
            problems.add(f"{where}: {name} must be a non-empty string")
    for name in ("agent_may_change", "safety"):
        if not isinstance(raw[name], bool):
            problems.add(f"{where}: {name} must be true or false")
    keys = raw["keys"]
    if not isinstance(keys, list) or not all(isinstance(glob, str) for glob in keys):
        problems.add(f"{where}: keys must be a list of globs")
        keys = []
    page = raw.get("page")
    if page is not None and not isinstance(page, str):
        problems.add(f"{where}: page must be a section id")
        page = None
    scope = _vocabulary(where, "scope", raw["scope"], Scope, problems)
    change_by = _vocabulary(where, "change_by", raw["change_by"], ChangeBy, problems)
    takes_effect = _vocabulary(where, "takes_effect", raw["takes_effect"], TakesEffect, problems)
    if scope is None or change_by is None or takes_effect is None:
        return None
    return Family(
        id=family_id,
        label=raw["label"],
        meaning=raw["meaning"],
        scope=scope,
        change_by=change_by,
        agent_may_change=raw["agent_may_change"] is True,
        safety=raw["safety"] is True,
        takes_effect=takes_effect,
        page=page,
        keys=tuple(keys),
        protects_unlisted=_parse_unlisted(
            f"{where} protects_unlisted", raw.get("protects_unlisted"), problems
        ),
        exempts_unlisted=_parse_unlisted(
            f"{where} exempts_unlisted", raw.get("exempts_unlisted"), problems
        ),
    )


def _resolve_families(
    keys: Mapping[str, KeyRow], families: tuple[Family, ...], problems: _Problems
) -> dict[str, str]:
    """Assign each key its family by the most specific matching glob."""
    globs = [(family.id, text, _parse_glob(text)) for family in families for text in family.keys]
    used: set[tuple[str, str]] = set()
    resolved: dict[str, str] = {}
    for dotted in keys:
        key = _split(dotted)
        matches = [
            (glob.specificity(), fid, text) for fid, text, glob in globs if glob.matches(key)
        ]
        if not matches:
            problems.add(f"key {dotted!r}: belongs to no family")
            continue
        best = max(score for score, _, _ in matches)
        winners = sorted({(fid, text) for score, fid, text in matches if score == best})
        used.update((fid, text) for score, fid, text in matches)
        if len({fid for fid, _ in winners}) > 1:
            claims = ", ".join(f"{fid} ({text})" for fid, text in winners)
            problems.add(f"key {dotted!r}: tie between families {claims}")
            continue
        resolved[dotted] = winners[0][0]
    for fid, text, _ in globs:
        if (fid, text) not in used:
            problems.add(f"family {fid!r}: glob {text!r} matches no key")
    return resolved


def _check_families(
    keys: Mapping[str, KeyRow],
    families: tuple[Family, ...],
    sections: tuple[PageSection, ...],
    resolved: Mapping[str, str],
    problems: _Problems,
) -> None:
    """The cross checks: pages, shown keys, runtime writes and exemptions."""
    by_id = {family.id: family for family in families}
    section_ids = {section.id for section in sections}
    for family in families:
        if family.page is not None and family.page not in section_ids:
            problems.add(f"family {family.id!r}: unknown page section {family.page!r}")
        if family.agent_may_change and family.protects_unlisted:
            problems.add(
                f"family {family.id!r}: protects_unlisted in a family the agent may change"
            )
        if not family.agent_may_change and family.exempts_unlisted:
            problems.add(
                f"family {family.id!r}: exempts_unlisted in a family the agent may not change"
            )

    claiming_glob: dict[str, str] = {}
    for dotted, family_id in resolved.items():
        family = by_id[family_id]
        key = _split(dotted)
        scored = [
            (glob.specificity(), text)
            for text in family.keys
            if (glob := _parse_glob(text)).matches(key)
        ]
        claiming_glob[dotted] = max(scored)[1]
        row = keys[dotted]
        if family.page is not None and (row.type is None or row.label is None):
            problems.add(
                f"key {dotted!r}: family {family.id!r} is shown on the page, "
                "so the key needs a type and a label"
            )
        if row.runtime_write and (
            family.agent_may_change or not _parse_glob(claiming_glob[dotted]).exact
        ):
            problems.add(
                f"key {dotted!r}: a runtime_write key must be claimed by an exact glob "
                f"in a family the agent may not change (claimed by {family.id!r} "
                f"via {claiming_glob[dotted]!r})"
            )

    protected = tuple(_protected_globs(keys, families))
    for dotted, family_id in resolved.items():
        family = by_id[family_id]
        if not family.agent_may_change or not _directly_protected(_split(dotted), protected):
            continue
        if claiming_glob[dotted] != dotted or not _parse_glob(dotted).exact:
            problems.add(
                f"key {dotted!r}: exempted from protection by family {family.id!r}, "
                f"which must claim it by an exact glob, not {claiming_glob[dotted]!r}"
            )

    for family in families:
        for entry in family.exempts_unlisted:
            where = f"family {family.id!r} exempts_unlisted {entry.path!r}"
            glob = _parse_glob(entry.path)
            if not glob.exact:
                problems.add(f"{where}: an exemption must be an exact path")
                continue
            if entry.path in keys:
                problems.add(f"{where}: names a manifest key; exempt it through its family")
                continue
            if not _directly_protected(_split(entry.path), protected):
                problems.add(f"{where}: no protected glob covers it")


def load_registry(path: Path) -> SettingsRegistry:
    """Load and validate the registry from a manifest file.

    Args:
        path: The config-key manifest.

    Returns:
        The validated registry.

    Raises:
        SettingsRegistryError: The file is not a manifest, or its registry data
            is malformed; the message lists every problem.
    """
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)
    except (OSError, yaml.YAMLError) as exc:
        raise SettingsRegistryError(f"{path}: cannot read the manifest: {exc}") from exc
    if not isinstance(document, Mapping) or not isinstance(document.get(_KEYS_SECTION), Mapping):
        raise SettingsRegistryError(f"{path}: the manifest needs a {_KEYS_SECTION}: mapping")

    problems = _Problems()
    keys = {
        str(dotted): _parse_key(str(dotted), row, problems)
        for dotted, row in document[_KEYS_SECTION].items()
    }
    sections = _parse_sections(document.get(_SECTIONS_SECTION), problems)
    raw_families = document.get(_FAMILIES_SECTION) or {}
    if not isinstance(raw_families, Mapping):
        problems.add(f"{_FAMILIES_SECTION} must be a mapping")
        raw_families = {}
    parsed = (_parse_family(str(fid), raw, problems) for fid, raw in raw_families.items())
    families = tuple(family for family in parsed if family is not None)
    change_rules = _parse_change_rules(document.get(_CHANGE_RULES_SECTION), problems)
    change_copy, change_copy_provisional = _parse_change_copy(
        document.get(_CHANGE_COPY_SECTION), problems
    )
    admin_shows = _parse_admin_shows(document.get(_ADMIN_SHOWS_SECTION), problems)
    problems.raise_if_any(path)

    resolved = _resolve_families(keys, families, problems)
    problems.raise_if_any(path)
    _check_families(keys, families, sections, resolved, problems)
    problems.raise_if_any(path)

    return SettingsRegistry(
        keys=MappingProxyType(keys),
        families=families,
        sections=sections,
        _family_ids=MappingProxyType(resolved),
        change_rules=change_rules,
        change_copy=change_copy,
        change_copy_provisional=change_copy_provisional,
        admin_shows=admin_shows,
    )


def packaged_manifest_path() -> Path:
    """The manifest shipped inside the ``osprey.profiles`` package."""
    return Path(str(importlib.resources.files("osprey.profiles"))) / PACKAGED_MANIFEST_FILENAME


@functools.lru_cache(maxsize=1)
def registry() -> SettingsRegistry:
    """The registry of the packaged manifest, loaded once per process."""
    return load_registry(packaged_manifest_path())
