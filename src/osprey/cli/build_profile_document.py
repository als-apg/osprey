"""Raw profile-YAML document reads — the single parse point.

Every layer of the profile pipeline reads its YAML through
:func:`_read_profile_document`: the bundled preset, each host-variant overlay,
the ``extends:`` parent inside :func:`~osprey.cli.build_profile_merge._resolve_extends`,
the positional profile file, and the hashing path. One read point is what lets
the empty-collection flattening and the retired-spelling refusals below apply
to every layer identically, so an emptied selection list means the same thing
in the merge as in the parser, and a retired spelling is refused whichever
layer carries it.

Kept a leaf — it imports nothing else from the profile pipeline — so
:mod:`osprey.cli.build_profile_presets` can use it without gaining a dependency
on the parser.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from osprey import repo_layout
from osprey_connectors import yaml_loader
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import (
    TIER_WORDS,
)

_LOGGER = logging.getLogger(__name__)

# Top-level collection keys whose value is a plain selection — a list of names,
# or the panel-layout mapping — and whose empty spelling therefore has exactly
# one reading: "none of these". YAML parses a key written with nothing under it
# (every entry commented out, or a delta stub whose list was cleared) to
# ``None``, which is neither the collection the field's type promises nor the
# value the author wrote, so it is flattened to the empty collection here.
#
# Confined to these fields on purpose. The block-shaped keys (``config:``,
# ``lifecycle:``, ``env:``, the connector blocks) are read by parsers that
# already narrow their own empty spelling, and an empty block there is a
# question about inheritance rather than a selection — so they keep the reading
# their own parser gives them.
_EMPTY_COLLECTION_KEYS: dict[str, type] = {
    "hooks": list,
    "skills": list,
    "agents": list,
    "output_styles": list,
    "web_panels": list,
    "dependencies": list,
    "panel_presets": dict,
}


def _normalize_empty_collections(raw: dict[str, Any]) -> dict[str, Any]:
    """Rewrite present-but-empty selection keys to the empty collection, in place.

    Run on every document as it is parsed, and so *before* the ``extends`` and
    tier-delta merges. That placement is the point: it makes an empty
    ``web_panels:`` mean precisely what ``web_panels: []`` means, in the merge
    as well as in the parser. Normalizing only at parse time would leave
    ``None`` to win the merge key-by-key, and a tier delta whose list the
    author had emptied would silently *subtract* the root profile's whole
    selection — a power no list spelling has (that is what ``exclude:`` is
    for).

    A value of the wrong shape is left exactly as written: the schema
    validation downstream names it far better than a silent rewrite would.

    Args:
        raw: One raw profile mapping, mutated in place.

    Returns:
        ``raw``.
    """
    for key, empty in _EMPTY_COLLECTION_KEYS.items():
        if key in raw and raw[key] is None:
            raw[key] = empty()
    return raw


# ── Retired roster spellings ─────────────────────────────────────────────────
#
# The roster's access level is a *tier*: ``users[].tier``, ``default_tier`` and
# ``authorization.roles.<r>.tier`` name a file in ``tiers/``, and the build
# derives every render from the files themselves. The ``persona`` spellings and
# the ``personas:`` catalog that preceded them are refused here, at the single
# parse point; ``osprey init --revalidate`` rewrites them, reading them with the
# scanners below.

#: Where the roster lives under ``config:``, as path segments.
_WEB_TERMINALS = ("modules", "web_terminals")
_WT_LABEL = ".".join(_WEB_TERMINALS)

#: The retired tier pin: ``users[].<key>`` and ``authorization.roles.<r>.<key>``.
RETIRED_TIER_KEY = "persona"

#: The retired spelling of ``modules.web_terminals.default_tier``.
RETIRED_DEFAULT_TIER_KEY = "default_persona"

#: The retired render catalog under ``modules.web_terminals``.
RETIRED_CATALOG_KEY = "personas"

#: Per-render keys a login file may spell and a root profile never does:
#: what the card running that render mounts, seeds from, and runs as. They are
#: also the retired catalog's fields that moved to the top of those files. Read
#: from the file by the render projection
#: (:func:`~osprey.deployment.web_terminals.render_naming.render_projection`);
#: no profile field holds them, so a resolved render document does not carry
#: them either.
RENDER_KEYS = frozenset({"extra_mounts", "seed_base", "image"})

#: The rules directory a deployment's own instruction texts sit in.
_RULES_DIR = repo_layout.display_path("rules")

#: Each retired instruction-selection key, and the refusal naming its fix.
#: OSPREY places its bundled instruction texts by what a login enables, so no
#: profile selects, swaps or subtracts them; ``osprey init --revalidate``
#: deletes every one of these keys.
RETIRED_INSTRUCTION_KEYS: Mapping[str, str] = {
    "rules": (
        "`rules:` is a retired profile key: OSPREY places its own instruction texts by "
        "what the login enables (its tool servers and helpers), and every file in "
        f"`{_RULES_DIR}/` is placed without being listed. Delete the `rules:` list, or "
        "run `osprey init --revalidate`, which deletes it."
    ),
    "claude_md_template": (
        "`claude_md_template:` is a retired profile key: a login's CLAUDE.md follows from "
        "the tool servers and helpers it enables. Delete the `claude_md_template:` line, "
        "or run `osprey init --revalidate`, which deletes it."
    ),
}

#: The refusal of ``exclude: {rules: …}``.
RETIRED_EXCLUDE_RULES_REFUSAL = (
    "`exclude.rules` is retired: OSPREY's own instruction texts cannot be excluded "
    "(each is placed by what the login enables), and a file in "
    f"`{_RULES_DIR}/` is taken out by deleting it. Delete the `rules:` entry under "
    "`exclude:`, or run `osprey init --revalidate`, which deletes it."
)

#: ``(source, key)`` pairs already warned about. A document is parsed several
#: times per command (load, hash, lint), and one line per key is the contract.
_WARNED_RETIRED_KEYS: set[tuple[str, str]] = set()


@dataclass
class _RosterSpellings:
    """Every place one document spells a roster key, old way and new way.

    Each rename entry is ``(container, key)``: the mapping holding the key and
    the key exactly as written there (possibly dotted); a role entry adds the
    role's name. A user entry is the user's mapping, so its ``tier`` is
    beside its ``persona`` when both are spelled. Catalog entries are
    ``(container, key, path)`` with *path* the key's segments below
    ``personas``.
    """

    default_old: list[tuple[dict, str]] = field(default_factory=list)
    default_new: list[Any] = field(default_factory=list)
    users_old: list[tuple[dict, str]] = field(default_factory=list)
    roles_old: list[tuple[dict, str, str]] = field(default_factory=list)
    #: ``tier`` per role, as spelled.
    roles_new: dict[str, Any] = field(default_factory=dict)
    catalog: list[tuple[dict, str, tuple[str, ...], Any]] = field(default_factory=list)
    renders: bool = False


def _scan_roster(mapping: dict, prefix: tuple[str, ...], found: _RosterSpellings) -> None:
    """Record every roster key under *mapping*, whose path from ``config`` is *prefix*.

    Handles every spelling a config block accepts — fully dotted, partly
    nested, fully nested — by splitting each key on dots and matching the
    accumulated path. A value of the wrong shape is skipped, never coerced: the
    schema names it better.
    """
    depth = len(_WEB_TERMINALS)
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if path[:depth] != _WEB_TERMINALS:
            if _WEB_TERMINALS[: len(path)] == path and isinstance(value, dict):
                _scan_roster(value, path, found)
            continue
        rel = path[depth:]
        if not rel:
            if isinstance(value, dict):
                _scan_roster(value, path, found)
            continue
        head = rel[0]
        if rel == ("default_persona",):
            found.default_old.append((mapping, key))
        elif rel == ("default_tier",):
            found.default_new.append(value)
        elif rel == ("users",):
            for entry in value if isinstance(value, list) else ():
                if isinstance(entry, dict) and "persona" in entry:
                    found.users_old.append((entry, "persona"))
        elif head == "personas":
            found.catalog.append((mapping, key, rel[1:], value))
        elif head == "renders":
            found.renders = True
        elif head == "authorization":
            if len(rel) > 1 and rel[1] != "roles":
                continue
            if len(rel) == 4 and rel[3] == "persona":
                found.roles_old.append((mapping, key, rel[2]))
            elif len(rel) == 4 and rel[3] == "tier":
                found.roles_new[rel[2]] = value
            elif len(rel) < 4 and isinstance(value, dict):
                _scan_roster(value, path, found)


def _catalog_knobs(path: tuple[str, ...], value: Any) -> Iterator[tuple[str, str, Any]]:
    """``(name, knob, value)`` for every field one catalog key carried, any spelling."""
    if len(path) >= 2:
        yield path[0], path[1], value
    elif isinstance(value, dict):
        for key, inner in value.items():
            if isinstance(key, str):
                yield from _catalog_knobs(path + tuple(key.split(".")), inner)


class RetiredSpellingError(BuildProfileError):
    """A retired spelling, carrying the fix for each place it can be written.

    The message names ``osprey init --revalidate`` when *revalidate* is given:
    the rewrite reaches every profile file inside the deployment repo, and a
    file outside it is refused as such. A ``--set`` pair is told the pair to
    pass instead (:meth:`on_the_command_line`).

    Attributes:
        source: How the document is named.
        problem: What is wrong, as a clause.
        revalidate: What ``osprey init --revalidate`` does to the key, or
            ``None`` when it does not settle it.
        hand_fix: The edit that settles it, as a clause.
        command_line: The pair to pass instead, as a clause, or ``None`` when
            the hand edit says it.
    """

    def __init__(
        self,
        source: str,
        problem: str,
        *,
        hand_fix: str,
        revalidate: str | None = None,
        command_line: str | None = None,
    ) -> None:
        self.source = source
        self.problem = problem
        self.revalidate = revalidate
        self.hand_fix = hand_fix
        self.command_line = command_line
        fix = (
            f". Run `osprey init --revalidate` to {revalidate}." if revalidate else f"; {hand_fix}."
        )
        super().__init__(f"{source}: {problem}{fix}")

    def on_the_command_line(self) -> RetiredSpellingError:
        """The same refusal for a ``--set`` pair: the pair to pass instead."""
        return RetiredSpellingError(
            self.source, self.problem, hand_fix=self.command_line or self.hand_fix
        )


def _refuse_retired(
    source: str,
    old: str,
    now: str,
    *,
    hand_fix: str,
    command_line: str | None = None,
    fix: str = "rewrite it",
) -> RetiredSpellingError:
    """The refusal of one retired spelling: the key, what took its place, and the fix.

    Args:
        source: How to name the document.
        old: The retired key, as a dotted path.
        now: What takes its place, as a clause.
        hand_fix: The edit that settles it by hand, as a clause.
        command_line: The ``--set`` pair to pass instead, as a clause.
        fix: What ``osprey init --revalidate`` does to the key.
    """
    return RetiredSpellingError(
        source,
        f"`{old}` is retired; {now}",
        hand_fix=hand_fix,
        revalidate=fix,
        command_line=command_line,
    )


def _refuse_conflict(source: str, old: str, new: str, values: str) -> RetiredSpellingError:
    """Two spellings of one key that disagree: only the operator knows which is meant."""
    return RetiredSpellingError(
        source,
        f"`{old}` and `{new}` spell one key twice and disagree ({values})",
        hand_fix=f"delete `{old}` and keep `{new}` set to the value you mean",
    )


def _set_pair(key: str, value: Any = "<value>") -> str:
    """The ``--set`` pair that spells *key* (a dotted path under ``config``)."""
    return f"pass `--set config.{key}={value}` instead"


def _refuse_mixed_roster(found: _RosterSpellings, source: str) -> None:
    """Refuse a roster key spelled both the retired and the tier way with two values.

    Two spellings that agree are a retired spelling like any other, which
    ``osprey init --revalidate`` settles by dropping the retired one. Two that
    disagree are the operator's to settle: the refusal names the line to delete.
    """
    for container, key in found.default_old:
        for value in found.default_new:
            if container[key] != value:
                raise _refuse_conflict(
                    source,
                    f"{_WT_LABEL}.{RETIRED_DEFAULT_TIER_KEY}",
                    f"{_WT_LABEL}.default_tier",
                    f"{container[key]!r} and {value!r}",
                )
    for entry, key in found.users_old:
        if "tier" in entry and entry["tier"] != entry[key]:
            raise _refuse_conflict(
                source,
                f"{_WT_LABEL}.users[name={entry.get('name')!r}].{RETIRED_TIER_KEY}",
                f"{_WT_LABEL}.users[name={entry.get('name')!r}].tier",
                f"{entry[key]!r} and {entry['tier']!r}",
            )
    for container, key, role in found.roles_old:
        if role in found.roles_new and found.roles_new[role] != container[key]:
            raise _refuse_conflict(
                source,
                f"{_WT_LABEL}.authorization.roles.{role}.{RETIRED_TIER_KEY}",
                f"{_WT_LABEL}.authorization.roles.{role}.tier",
                f"{container[key]!r} and {found.roles_new[role]!r}",
            )


def refuse_retired_roster_keys(raw: dict[str, Any], source: str) -> None:
    """Refuse a document whose ``config:`` spells a retired roster key.

    ``default_persona``, ``users[].persona``, ``authorization.roles.<r>.persona``
    and the ``personas:`` catalog, in every config spelling (dotted, partly
    nested, nested). A document spelling one key both ways is refused as such.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first retired key, naming its successor and
            ``osprey init --revalidate``.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    found = _RosterSpellings()
    _scan_roster(config, (), found)
    _refuse_mixed_roster(found, source)
    if found.default_old:
        container, key = found.default_old[0]
        new = f"{_WT_LABEL}.default_tier"
        raise _refuse_retired(
            source,
            f"{_WT_LABEL}.{RETIRED_DEFAULT_TIER_KEY}",
            f"it is spelled `{new}`",
            hand_fix=(
                f"delete `{_WT_LABEL}.{RETIRED_DEFAULT_TIER_KEY}`"
                if found.default_new
                else f"rename it to `{new}`"
            ),
            command_line=_set_pair(f"{_WT_LABEL}.default_tier", container[key]),
        )
    for spelled, old, new in (
        (found.users_old, f"users[].{RETIRED_TIER_KEY}", "users[].tier"),
        (
            found.roles_old,
            f"authorization.roles.<role>.{RETIRED_TIER_KEY}",
            "authorization.roles.<role>.tier",
        ),
    ):
        if spelled:
            raise _refuse_retired(
                source,
                f"{_WT_LABEL}.{old}",
                f"it is spelled `{_WT_LABEL}.{new}`",
                hand_fix=f"rename each `{RETIRED_TIER_KEY}:` to `tier:`",
                command_line=f"spell `tier` in the pair instead of `{RETIRED_TIER_KEY}`",
            )
    if found.catalog:
        fields = ", ".join(f"`{key}`" for key in sorted(RENDER_KEYS))
        raise _refuse_retired(
            source,
            f"{_WT_LABEL}.{RETIRED_CATALOG_KEY}",
            "each render is a login file, `tiers/<name>.yml`, or an application in `apps/`",
            hand_fix=(
                f"move each entry's {fields} to the top of `tiers/<name>.yml` and delete "
                f"`{_WT_LABEL}.{RETIRED_CATALOG_KEY}`"
            ),
            command_line=f"set {fields} at the top of `tiers/<name>.yml` instead",
        )


# ── Retired write-posture spellings ──────────────────────────────────────────
#
# A login tier's write ceiling is one key, ``control_system.writes: never |
# asked | allowed``. The posture it replaced — the flat ``control_system.writes_enabled``
# and every ``control_system.connector.<type>.writes_enabled`` — is refused
# here, at the single parse point. ``osprey init --revalidate`` rewrites it,
# reading it with :func:`retired_write_answer`.

#: The control-system section under ``config:``.
_CONTROL_SYSTEM = "control_system"

#: The connector table inside it, as path segments from ``config``. Each direct
#: child of this mapping is ONE connector type, dots and all
#: (``mypkg.Mod``), exactly as :func:`_retired_tier` reads it.
_CONNECTOR_PATH = (_CONTROL_SYSTEM, "connector")

#: The tier key and the retired posture leaf it replaces.
WRITES_KEY_LEAF = "writes"
RETIRED_WRITES_LEAF = "writes_enabled"

_WRITES_LABEL = f"{_CONTROL_SYSTEM}.{WRITES_KEY_LEAF}"
_FLAT_RETIRED_LABEL = f"{_CONTROL_SYSTEM}.{RETIRED_WRITES_LEAF}"

_NEVER, _ASKED, _ALLOWED = TIER_WORDS

#: The tier key's words that arm anything; an app may spell neither.
_ARMING_WORDS = (_ASKED, _ALLOWED)


@dataclass
class _WriteSpellings:
    """Every place one ``config:`` mapping spells a write-posture key.

    ``flat`` and ``per_type`` entries are ``(container, key, top)``: the
    mapping holding the leaf, the key exactly as written there (possibly
    dotted) and the ``config:`` key the leaf was reached through. ``per_type``
    entries also carry the connector type.
    """

    flat: list[tuple[dict, str, str]] = field(default_factory=list)
    per_type: list[tuple[dict, str, str, str]] = field(default_factory=list)
    new: bool = False
    #: ``config["control_system"]`` when the document spells it nested.
    block: dict | None = None


def _scan_writes(
    mapping: dict, prefix: tuple[str, ...], top: str | None, found: _WriteSpellings
) -> None:
    """Record every write-posture key under *mapping*, whose path from ``config`` is *prefix*.

    Every spelling a config block accepts is matched by splitting keys on dots,
    except a direct child of the connector table, which is one connector type
    whole. A dotted key that runs through the connector table is split all the
    way, as the render splits it, so ``control_system.connector.a.b.writes_enabled``
    is no type's leaf.
    """
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR_PATH else tuple(key.split("."))
        path = prefix + parts
        entry = key if top is None else top
        if path[0] != _CONTROL_SYSTEM:
            continue
        if path == (_CONTROL_SYSTEM,):
            if isinstance(value, dict):
                if top is None and found.block is None:
                    found.block = value
                _scan_writes(value, path, entry, found)
        elif path == (_CONTROL_SYSTEM, RETIRED_WRITES_LEAF):
            found.flat.append((mapping, key, entry))
        elif path == (_CONTROL_SYSTEM, WRITES_KEY_LEAF):
            found.new = True
        elif path[:2] == _CONNECTOR_PATH and len(path) == 4 and path[3] == RETIRED_WRITES_LEAF:
            found.per_type.append((mapping, key, entry, path[2]))
        elif path[:2] == _CONNECTOR_PATH and len(path) < 4 and isinstance(value, dict):
            _scan_writes(value, path, entry, found)


def _expand_config(mapping: dict, prefix: tuple[str, ...] = ()) -> dict[str, Any]:
    """The nested tree a ``config:`` mapping addresses, dotted keys folded in.

    A leaf spelled more than once holds the value written last in key order,
    and a mapping merges into what earlier keys addressed. A direct child of the
    connector table stays one key (a dotted connector type is one block).
    """
    tree: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR_PATH else tuple(key.split("."))
        node = tree
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        leaf = parts[-1]
        if isinstance(value, dict):
            existing = node.get(leaf)
            expanded = _expand_config(value, prefix + parts)
            node[leaf] = {**existing, **expanded} if isinstance(existing, dict) else expanded
        else:
            node[leaf] = value
    return tree


def _retired_leaves(config: dict) -> dict[str, Any]:
    """The retired posture leaves *config* addresses, as a ``control_system`` fragment.

    ``{"writes_enabled": v, "connector": {<type>: {"writes_enabled": v}}}``,
    holding only the leaves present, each with the value the render would
    read. Empty when the document spells none.
    """
    section = _expand_config(config).get(_CONTROL_SYSTEM)
    if not isinstance(section, dict):
        return {}
    leaves: dict[str, Any] = {}
    if RETIRED_WRITES_LEAF in section:
        leaves[RETIRED_WRITES_LEAF] = section[RETIRED_WRITES_LEAF]
    connector = section.get("connector")
    if isinstance(connector, dict):
        per_type = {
            name: {RETIRED_WRITES_LEAF: block[RETIRED_WRITES_LEAF]}
            for name, block in connector.items()
            if isinstance(block, dict) and RETIRED_WRITES_LEAF in block
        }
        if per_type:
            leaves["connector"] = per_type
    return leaves


def _retired_flat_armed(section: Any) -> bool:
    """Whether the flat ``control_system.writes_enabled`` is a literal ``True``."""
    return isinstance(section, dict) and section.get(RETIRED_WRITES_LEAF) is True


def _retired_tier(section: Any) -> str:
    """The tier the retired leaves amount to: ``allowed`` or ``never``.

    ``allowed`` when the flat leaf or any connector block's leaf is a literal
    ``True``. Target-blind, as the tier is: one armed machine allows writes for
    every machine. The tier key itself is not consulted.
    """
    if _retired_flat_armed(section):
        return _ALLOWED
    connector = section.get("connector") if isinstance(section, dict) else None
    if isinstance(connector, dict) and any(
        isinstance(block, dict) and block.get(RETIRED_WRITES_LEAF) is True
        for block in connector.values()
    ):
        return _ALLOWED
    return _NEVER


def retired_write_answer(config_mapping: Any) -> str | None:
    """The tier a document's retired write-posture leaves amount to.

    ``"allowed"`` when any retired leaf — the flat
    ``control_system.writes_enabled`` or any connector type's
    ``writes_enabled`` — is a literal ``True``, else ``"never"``
    (:func:`_retired_tier`). ``None`` when the mapping spells no
    retired leaf. Every spelling is read (dotted, nested, mixed); a connector
    type is one key, never split on its dots. Pure: *config_mapping* is not
    changed, and the tier key itself is not consulted.

    Args:
        config_mapping: A document's ``config:`` mapping.

    Returns:
        ``"allowed"``, ``"never"`` or ``None``.
    """
    if not isinstance(config_mapping, dict):
        return None
    leaves = _retired_leaves(config_mapping)
    if not leaves:
        return None
    return _retired_tier(leaves)


def _kept_flat_leaf(found: _WriteSpellings) -> tuple[dict, str] | None:
    """The retired flat leaf the tier key takes the place of, as ``(container, key)``.

    With a nested ``control_system:`` block, the last flat leaf written inside
    it; else the last dotted flat leaf (the one the render reads); ``None``
    when neither exists. ``osprey init --revalidate`` puts the tier key there.
    """
    if found.block is not None:
        inside = [(c, k) for c, k, top in found.flat if top == _CONTROL_SYSTEM]
        return inside[-1] if inside else None
    if found.flat:
        container, key, _top = found.flat[-1]
        return (container, key)
    return None


def _retired_write_label(found: _WriteSpellings) -> str:
    """The first retired write leaf *found* records, as a dotted path."""
    if found.flat:
        return _FLAT_RETIRED_LABEL
    return f"{_CONTROL_SYSTEM}.connector.{found.per_type[0][3]}.{RETIRED_WRITES_LEAF}"


def write_spellings_conflict(
    config: dict, found: _WriteSpellings, source: str
) -> RetiredSpellingError | None:
    """The refusal of a retired write leaf beside a ``control_system.writes`` it contradicts.

    ``None`` when the document spells no tier key, or every tier key it spells
    is the tier the retired leaves amount to (:func:`retired_write_answer`):
    then the retired leaves are only a second spelling, which
    ``osprey init --revalidate`` drops.
    """
    if not found.new:
        return None
    answer = retired_write_answer(config)
    values = list(_tier_key_values(config))
    if all(value == answer for value in values):
        return None
    shown = ", ".join(repr(value) for value in values)
    return _refuse_conflict(
        source,
        _retired_write_label(found),
        _WRITES_LABEL,
        f"the retired leaves amount to {answer!r}, `{_WRITES_LABEL}` is {shown}",
    )


def _tier_key_values(mapping: dict, prefix: tuple[str, ...] = ()) -> Iterator[Any]:
    """Every value *mapping* (a ``config:`` block, path *prefix*) gives ``control_system.writes``.

    Every spelling — dotted, nested, mixed — is visited, not only the one the
    render would keep, so a value a later key shadows is still checked.
    """
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if path[0] != _CONTROL_SYSTEM:
            continue
        if path == (_CONTROL_SYSTEM, WRITES_KEY_LEAF):
            yield value
        elif path == (_CONTROL_SYSTEM,) and isinstance(value, dict):
            yield from _tier_key_values(value, path)


def validate_tier_key_value(raw: dict[str, Any], source: str) -> None:
    """Refuse a ``control_system.writes`` that is not ``never``, ``asked`` or ``allowed``.

    Runs after :func:`refuse_retired_write_keys` on every document it
    sees — files, text and the ``--set`` layer. Only the exact lowercase strings pass: a boolean, ``null``,
    ``"Allowed"`` or ``"yes"`` is refused rather than read as a tier. Whether
    a login may spell an arming word is its audience's question, judged where
    the render is composed.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On any other value.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    values = list(_tier_key_values(config))
    if not values:
        return
    for value in values:
        if not (isinstance(value, str) and value in TIER_WORDS):
            raise BuildProfileError(
                f"{source}: `{_WRITES_LABEL}` must be `{_NEVER}`, `{_ASKED}` or `{_ALLOWED}`, "
                f"got {value!r}"
            )


def refuse_retired_write_keys(raw: dict[str, Any], source: str) -> None:
    """Refuse a retired write-posture leaf under ``config:``, then check the tier key.

    The flat ``control_system.writes_enabled`` and every
    ``control_system.connector.<type>.writes_enabled``, in any spelling. A
    document spelling a retired leaf beside ``control_system.writes`` is refused
    as spelling one key twice. A document spelling neither goes on to
    :func:`validate_tier_key_value`, so each caller — the parse point and the
    ``--set`` layer — checks the tier key's value too.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On a retired leaf, naming ``control_system.writes``
            and ``osprey init --revalidate``, or on a tier key value
            :func:`validate_tier_key_value` refuses.
    """
    config = raw.get("config")
    found = _WriteSpellings()
    if isinstance(config, dict):
        _scan_writes(config, (), None, found)
    if isinstance(config, dict) and (found.flat or found.per_type):
        conflict = write_spellings_conflict(config, found, source)
        if conflict is not None:
            raise conflict
        old = _retired_write_label(found)
        answer = retired_write_answer(config) or _NEVER
        several = len(found.flat) + len(found.per_type) > 1
        if found.new:
            hand_fix = f"delete every `{RETIRED_WRITES_LEAF}`" if several else f"delete `{old}`"
        elif several:
            hand_fix = f"replace every `{RETIRED_WRITES_LEAF}` with one `{_WRITES_LABEL}: {answer}`"
        else:
            hand_fix = f"replace `{old}` with `{_WRITES_LABEL}: {answer}`"
        raise _refuse_retired(
            source,
            old,
            f"a login's write ceiling is `{_WRITES_LABEL}: {_NEVER} | {_ASKED} | {_ALLOWED}`",
            hand_fix=hand_fix,
            command_line=_set_pair(_WRITES_LABEL, answer),
        )
    validate_tier_key_value(raw, source)


# ── Retired per-tool policies for the governed tools ────────────────────────
#
# The write switch's slider (off / asked / allowed) decides whether a governed
# write asks a person first, so ``approval.tools.<tool>`` for one of those tools
# states a second answer nothing reads. It is refused here, at the single parse
# point; ``osprey init --revalidate`` drops it. Every other tool keeps its policy.

#: Where the per-tool policies live under ``config:``, as path segments.
APPROVAL_TOOLS_PATH = ("approval", "tools")

#: ``approval.tools``, as the messages spell it.
_APPROVAL_POLICY_LABEL = ".".join(APPROVAL_TOOLS_PATH)


@functools.cache
def _framework_governed_tools() -> frozenset[str]:
    """Bare names of every framework tool the switch decides for, enabled by default or not.

    Read from the registry's one producer (``governed_write_tools``) over every
    framework server's own hook rules, so a tool that joins or leaves the
    governed set there joins or leaves it here. Imported lazily: the registry
    is a heavier module than this parse point otherwise needs.
    """
    from osprey.registry.mcp import FRAMEWORK_SERVERS, _hook_rule_to_dict, governed_write_tools

    servers = [
        {"enabled": True, "hooks_pre": [_hook_rule_to_dict(rule) for rule in sdef.hooks_pre]}
        for sdef in FRAMEWORK_SERVERS.values()
    ]
    return frozenset(tool.rsplit("__", 1)[-1] for tool in governed_write_tools(servers))


def _declared_governed_tools(raw: dict[str, Any]) -> set[str]:
    """Bare names of the tools *raw*'s own ``mcp_servers`` hand to the switch.

    A server's ``writes:`` tools (and the undeclared write-looking tools gated
    beside them) carry both write hooks. Malformed entries are skipped: the
    loader refuses them with its own message.
    """
    servers = raw.get("mcp_servers")
    if not isinstance(servers, dict):
        return set()
    from osprey.registry.mcp import _declared_write_rule_tools

    tools: set[str] = set()
    for name, spec in servers.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        perms = spec.get("permissions")
        perms = perms if isinstance(perms, dict) else {}
        perms = {
            k: [e for e in v if isinstance(e, str)] if isinstance(v, list) else []
            for k, v in perms.items()
            if k in ("allow", "ask")
        }
        writes = spec.get("writes")
        if isinstance(writes, list):
            declared = tuple(str(tool) for tool in writes if isinstance(tool, str))
            tools.update(_declared_write_rule_tools(name, declared, perms))
    return tools


def governed_policy_tools(raw: dict[str, Any]) -> frozenset[str]:
    """The bare tool names whose ``approval.tools`` policy *raw* may no longer state.

    The framework's governed tools plus the ones this same document's servers
    declare (:func:`_declared_governed_tools`). A login declares no
    servers, so the framework set is what applies there.
    """
    return _framework_governed_tools() | _declared_governed_tools(raw)


def governed_policy_spellings(
    config: dict, governed: frozenset[str], prefix: tuple[str, ...] = ()
) -> list[tuple[dict, str, str, tuple[tuple[dict, str], ...]]]:
    """Every ``approval.tools.<tool>`` under *config* for a tool in *governed*.

    Each hit is ``(container, key, tool, parents)``: the mapping holding the
    key, the key as spelled there (dotted, nested or mixed), the bare tool, and
    the ``(mapping, key)`` chain from *config* down to the container, so a
    caller can prune what the removal empties.
    """
    hits: list[tuple[dict, str, str, tuple[tuple[dict, str], ...]]] = []
    depth = len(APPROVAL_TOOLS_PATH)
    for key, value in list(config.items()):
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if len(path) == depth + 1 and path[:depth] == APPROVAL_TOOLS_PATH:
            if path[depth] in governed:
                hits.append((config, key, path[depth], ()))
        elif (
            len(path) <= depth
            and path == APPROVAL_TOOLS_PATH[: len(path)]
            and isinstance(value, dict)
        ):
            for container, inner, tool, parents in governed_policy_spellings(value, governed, path):
                hits.append((container, inner, tool, ((config, key), *parents)))
    return hits


def refuse_retired_approval_policies(raw: dict[str, Any], source: str) -> None:
    """Refuse ``approval.tools.<tool>`` under ``config:`` for a governed tool.

    The governed set is :func:`governed_policy_tools` of *raw*. Every other
    tool's policy, and every other ``approval.*`` key, is left to the schema.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such policy, naming the slider and
            ``osprey init --revalidate``.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    hits = governed_policy_spellings(config, governed_policy_tools(raw))
    if hits:
        raise _refuse_retired(
            source,
            f"{_APPROVAL_POLICY_LABEL}.{hits[0][2]}",
            "the write switch's slider on the control-target chip (off / asked / allowed) "
            "decides whether a governed write asks, so a per-tool policy for it is not read",
            hand_fix="delete it",
            command_line="drop the pair",
            fix="drop it",
        )


#: The retired list of extra write tools under ``config:``.
_WRITE_TOOLS_PATH = (_CONTROL_SYSTEM, "write_tools")


def refuse_retired_write_tools(raw: dict[str, Any], source: str) -> None:
    """Refuse a non-empty ``control_system.write_tools`` under ``config:``, any spelling.

    A facility server's write tools are its ``mcp_servers.<server>.writes``
    list. ``osprey init --revalidate`` cannot tell which server serves a tool,
    so the refusal names the edit to make by hand.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: When the list is spelled and not empty.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    section = _expand_config(config).get(_CONTROL_SYSTEM)
    tools = section.get(_WRITE_TOOLS_PATH[1]) if isinstance(section, dict) else None
    if not tools:
        return
    listed = (
        " (" + ", ".join(f"`{tool}`" for tool in tools) + ")" if isinstance(tools, list) else ""
    )
    label = ".".join(_WRITE_TOOLS_PATH)
    raise RetiredSpellingError(
        source,
        f"`{label}`{listed} is retired; a facility server's write tools are named by "
        "`mcp_servers.<server>.writes`",
        hand_fix=f"move each tool to its server's `writes:` list and delete `{label}`",
        command_line="name the tools in the server's `writes:` list instead",
    )


#: The switch that opened the Scaffold Gallery's writes. The gallery shows the
#: agent's artifacts and writes none of them, so the key has nothing to switch.
RETIRED_GALLERY_WRITE_KEY = "web.scaffold_gallery.write_enabled"


def retired_gallery_write_spellings(config: Any) -> list[tuple[tuple[dict, str], ...]]:
    """Every spelling of ``web.scaffold_gallery.write_enabled`` or its block under *config*.

    The block it lived in held nothing else, so the block spelled on its own
    counts as the key. Each hit is the ``(mapping, key)`` chain from *config*
    down to the key as spelled (dotted, nested or mixed); the key's own
    spellings come before the block's, so a caller deleting them in order and
    pruning what each deletion empties finds a block already gone.
    """
    segments = RETIRED_GALLERY_WRITE_KEY.split(".")
    return _leaf_spellings(config, segments) + _leaf_spellings(config, segments[:-1])


def refuse_retired_gallery_write_key(raw: dict[str, Any], source: str) -> None:
    """Refuse ``web.scaffold_gallery.write_enabled`` under ``config:``, any spelling.

    The block it lived in held nothing else, so the block spelled on its own --
    even empty -- is refused with the same sentence
    (:func:`retired_gallery_write_spellings`).

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: When the key or its block is spelled, whatever its
            value, naming ``osprey init --revalidate``.
    """
    if not retired_gallery_write_spellings(raw.get("config")):
        return
    raise RetiredSpellingError(
        source,
        f"`{RETIRED_GALLERY_WRITE_KEY}` is retired because the scaffold gallery no longer writes",
        hand_fix="delete it",
        revalidate="delete it",
        command_line="drop the pair",
    )


#: The removed Phoebus bridge: the server it ran as, which is also the
#: ``config:`` section it read, and its tools by bare name.
RETIRED_BRIDGE_SERVER = "phoebus"
RETIRED_BRIDGE_TOOLS: tuple[str, ...] = (
    "phoebus_list_displays",
    "phoebus_perceive",
    "phoebus_perceive_region",
    "phoebus_snapshot",
    "phoebus_open_panel",
    "phoebus_open_databrowser",
    "phoebus_panel_lookup",
    "phoebus_drive",
)
_SERVERS_PATH = ("claude_code", "servers")


def _spellings_at_or_below(
    node: dict, prefix: tuple[str, ...], path: tuple[str, ...] = ()
) -> list[tuple[str, tuple[tuple[dict, str], ...]]]:
    """Every key of *node* at or below *prefix*, however spelled.

    Each hit is ``(dotted, chain)``: the key's full dotted path and the
    ``(mapping, key)`` chain from *node* down to it, so a caller can prune what
    a removal empties.
    """
    hits: list[tuple[str, tuple[tuple[dict, str], ...]]] = []
    for key, value in list(node.items()):
        if not isinstance(key, str):
            continue
        full = path + tuple(key.split("."))
        if len(full) >= len(prefix) and full[: len(prefix)] == prefix:
            hits.append((".".join(full), ((node, key),)))
        elif full == prefix[: len(full)] and isinstance(value, dict):
            for dotted, chain in _spellings_at_or_below(value, prefix, full):
                hits.append((dotted, ((node, key), *chain)))
    return hits


def retired_bridge_spellings(config: Any) -> list[tuple[str, tuple[tuple[dict, str], ...]]]:
    """Every spelling of a Phoebus bridge key under *config*, in order.

    The ``phoebus`` section, the ``claude_code.servers.phoebus`` entry, every
    server entry with ``extends: phoebus`` and an ``approval.tools`` policy for
    one of :data:`RETIRED_BRIDGE_TOOLS`. Each hit is ``(dotted, chain)``
    (:func:`_spellings_at_or_below`).
    """
    if not isinstance(config, dict):
        return []
    prefixes: list[tuple[str, ...]] = [
        (RETIRED_BRIDGE_SERVER,),
        (*_SERVERS_PATH, RETIRED_BRIDGE_SERVER),
    ]
    servers = _expand_config(config).get(_SERVERS_PATH[0], {})
    servers = servers.get(_SERVERS_PATH[1]) if isinstance(servers, dict) else None
    if isinstance(servers, dict):
        prefixes.extend(
            (*_SERVERS_PATH, name)
            for name, spec in servers.items()
            if name != RETIRED_BRIDGE_SERVER
            and isinstance(spec, dict)
            and spec.get("extends") == RETIRED_BRIDGE_SERVER
        )
    prefixes.extend((*APPROVAL_TOOLS_PATH, tool) for tool in RETIRED_BRIDGE_TOOLS)
    hits: list[tuple[str, tuple[tuple[dict, str], ...]]] = []
    for prefix in prefixes:
        hits.extend(_spellings_at_or_below(config, prefix))
    return hits


def refuse_retired_bridge_keys(raw: dict[str, Any], source: str) -> None:
    """Refuse a Phoebus bridge key under ``config:`` (:func:`retired_bridge_spellings`).

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such key, whatever its value, naming
            ``osprey init --revalidate``.
    """
    hits = retired_bridge_spellings(raw.get("config"))
    if not hits:
        return
    raise RetiredSpellingError(
        source,
        f"`{hits[0][0]}` is retired because the Phoebus bridge was removed",
        hand_fix="delete it",
        revalidate="delete it",
        command_line="drop the pair",
    )


#: The stand-in switch under its retired name, and the name that replaced it.
RETIRED_STANDIN_KEY = "virtual_accelerator.live_standin"
STANDIN_KEY = "virtual_accelerator.standin"


def refuse_retired_standin_key(raw: dict[str, Any], source: str) -> None:
    """Refuse ``virtual_accelerator.live_standin``, nested or dotted, naming its successor.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: When the key is spelled, whatever its value.
    """
    if not _leaf_spellings(raw, RETIRED_STANDIN_KEY.split(".")):
        return
    raise RetiredSpellingError(
        source,
        f"`{RETIRED_STANDIN_KEY}` is now `{STANDIN_KEY}`",
        hand_fix="rename the key",
        revalidate="rename it",
        command_line=f"pass `--set {STANDIN_KEY}=<value>` instead",
    )


#: The stand-in's service block under its retired name, and the name that replaced it.
RETIRED_STANDIN_SERVICE = "services.live_standin"
STANDIN_SERVICE = "services.standin"


def _spells_below(node: Any, segments: list[str]) -> bool:
    """Whether mapping *node* states the key *segments* or one below it, however spelled."""
    if not isinstance(node, dict):
        return False
    for key in node:
        if not isinstance(key, str):
            continue
        parts = key.split(".")
        if len(parts) >= len(segments):
            if parts[: len(segments)] == segments:
                return True
        elif segments[: len(parts)] == parts and _spells_below(node[key], segments[len(parts) :]):
            return True
    return False


def refuse_retired_standin_service(raw: dict[str, Any], source: str) -> None:
    """Refuse ``services.live_standin`` under ``config:``, in any spelling, naming its successor.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: When the block or a key below it is spelled.
    """
    if not _spells_below(raw, ["config", *RETIRED_STANDIN_SERVICE.split(".")]):
        return
    raise RetiredSpellingError(
        source,
        f"`{RETIRED_STANDIN_SERVICE}` is now `{STANDIN_SERVICE}`",
        hand_fix="rename the key",
        revalidate="rename it",
        command_line=f"pass `--set config.{STANDIN_SERVICE}.<key>=<value>` instead",
    )


@dataclass(frozen=True)
class RetiredAppLine:
    """One retired spelling of an ``apps.<name>`` key, and what replaces it.

    Attributes:
        problem: What is written and what it is now, as a clause.
        command_line: The ``--set`` pair to pass instead, as a clause.
    """

    problem: str
    command_line: str


#: What ``osprey init --revalidate`` does to a retired app key.
RETIRED_APP_LINE_FIX = "rewrite it on the application's line in profile.yml, keeping who sees what"


def retired_app_line_spellings(raw: dict[str, Any]) -> list[RetiredAppLine]:
    """Every retired ``apps.<name>`` spelling of one document, in order.

    A boolean ``shown`` or ``panel_hidden`` and a list (or bare word) ``access``
    are the spellings of the login-file selection: one value for one render.
    The deployment's line keys each of them by members instead.

    Args:
        raw: One raw profile mapping; not changed.

    Returns:
        The retired spellings; empty when there is none.
    """
    apps = raw.get("apps")
    if not isinstance(apps, dict):
        return []
    found: list[RetiredAppLine] = []
    for name, entry in apps.items():
        if not isinstance(entry, dict):
            continue
        shown = entry.get("shown")
        if isinstance(shown, bool):
            found.append(
                RetiredAppLine(
                    f"`apps.{name}.shown: {str(shown).lower()}` is retired; `shown` is the "
                    "list of members the application is shown to, in the deployment's "
                    f"profile.yml: write `[host, ...]` with `host` to keep {name} on the host "
                    "render, then the `tier:<tier>`, `roster`, `user:<id>` or card names "
                    "that see it, or `[]` for nobody",
                    f"pass `apps.{name}.shown=[host, tier:<tier>]` with the members instead",
                )
            )
        panel_hidden = entry.get("panel_hidden")
        if isinstance(panel_hidden, bool):
            found.append(
                RetiredAppLine(
                    f"`apps.{name}.panel_hidden: {str(panel_hidden).lower()}` is retired; "
                    "`panel_hidden` is a mapping from member to true or false, e.g. "
                    "`{host: true, tier:admin: false}`",
                    f"pass `apps.{name}.panel_hidden.<member>=true` instead",
                )
            )
        access = entry.get("access")
        if isinstance(access, list | str):
            found.append(
                RetiredAppLine(
                    f"`apps.{name}.access: {access!r}` is retired; `access` is a mapping from "
                    "member to the access set its cards open the panel with, e.g. "
                    "`{tier:admin: [self], alice: [user:bob@example.org]}`",
                    f"pass `apps.{name}.access.<member>=[...]` instead",
                )
            )
    return found


def refuse_retired_app_lines(raw: dict[str, Any], source: str) -> None:
    """Refuse a retired ``apps.<name>`` spelling (:func:`retired_app_line_spellings`).

    Run on each document before any merge, so a retired spelling in a variant
    overlay or an ``extends:`` base is refused even where a later layer
    replaces the key.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first retired spelling, naming its
            replacement and ``osprey init --revalidate``.
    """
    found = retired_app_line_spellings(raw)
    if found:
        raise RetiredSpellingError(
            source,
            found[0].problem,
            hand_fix="write the line by hand",
            revalidate=RETIRED_APP_LINE_FIX,
            command_line=found[0].command_line,
        )


def refuse_retired_spellings(raw: dict[str, Any], source: str) -> None:
    """Every refusal of a retired spelling one document can carry.

    Run at the parse point on every file — the root profile, a login file, an
    ``extends`` parent, a host variant — and on the ``--set`` layer, so a
    spelling is refused wherever it is written.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first retired spelling.
    """
    from .build_profile_load import refuse_config_server_spellings

    refuse_retired_roster_keys(raw, source)
    refuse_retired_write_keys(raw, source)
    refuse_retired_bridge_keys(raw, source)
    refuse_retired_approval_policies(raw, source)
    refuse_retired_write_tools(raw, source)
    refuse_retired_gallery_write_key(raw, source)
    refuse_retired_app_lines(raw, source)
    refuse_retired_standin_key(raw, source)
    refuse_retired_standin_service(raw, source)
    refuse_config_server_spellings(raw, source)


#: The retired bar arrangement: ``web.bar_items`` and its four sub-keys, which
#: arranged the header and the status bar the sidebar shell replaced.
RETIRED_BAR_ITEMS_PATH: tuple[str, ...] = ("web", "bar_items")
_BAR_ITEMS_LABEL = ".".join(RETIRED_BAR_ITEMS_PATH)


def retired_bar_items_spellings(
    config: dict, prefix: tuple[str, ...] = ()
) -> list[tuple[dict, str, tuple[tuple[dict, str], ...]]]:
    """Every ``web.bar_items`` (or a key beneath it) under *config*, however spelled.

    Each hit is ``(container, key, parents)``: the mapping holding the key, the
    key as spelled there (dotted, nested or mixed), and the ``(mapping, key)``
    chain from *config* down to the container, so a caller can prune what the
    removal empties.
    """
    hits: list[tuple[dict, str, tuple[tuple[dict, str], ...]]] = []
    depth = len(RETIRED_BAR_ITEMS_PATH)
    for key, value in list(config.items()):
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if len(path) >= depth and path[:depth] == RETIRED_BAR_ITEMS_PATH:
            hits.append((config, key, ()))
        elif (
            len(path) < depth
            and path == RETIRED_BAR_ITEMS_PATH[: len(path)]
            and isinstance(value, dict)
        ):
            for container, inner, parents in retired_bar_items_spellings(value, path):
                hits.append((container, inner, ((config, key), *parents)))
    return hits


def normalize_retired_bar_items(raw: dict[str, Any], source: str) -> dict[str, Any]:
    """Drop ``web.bar_items`` under ``config:``, in place, with one warning.

    The key arranged the header and the status bar, and the sidebar shell
    replaced both: nothing reads it, so a profile that still spells it (or any
    key beneath it) loses the key -- and any ``web`` mapping the removal
    empties -- and is told so once per build. The build goes on; the key is
    ignored, not refused, because a profile emitted before the sidebar is
    otherwise sound. Every other ``web.*`` key survives.

    Args:
        raw: One raw profile mapping, mutated in place.
        source: How to name the document in the warning.

    Returns:
        ``raw``.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return raw
    hits = retired_bar_items_spellings(config)
    if not hits:
        return raw
    for container, key, parents in hits:
        container.pop(key, None)
        node: dict = container
        for parent, parent_key in reversed(parents):
            if node or parent.get(parent_key) is not node:
                break
            del parent[parent_key]
            node = parent
    # One warning per build, not per document: a build parses the same profile
    # again for its image staging copy, and a second block for the same key
    # would read as two problems. The first source is the one named.
    if ("*", _BAR_ITEMS_LABEL) not in _WARNED_RETIRED_KEYS:
        _WARNED_RETIRED_KEYS.add(("*", _BAR_ITEMS_LABEL))
        # Promoted rather than logged bare: the altitude gate keeps a raw
        # WARNING off the terminal while a lifecycle verb draws its phases, and
        # this one is the operator's only notice that a key they set does
        # nothing. ``warn_fact`` prints the block in the run's own column and
        # still emits the record, marked printed, for the sinks and ``-v``.
        from osprey.cli import output

        output.warn_fact(
            _LOGGER,  # type: ignore[arg-type]  # a plain logger emits the same record
            f"{source}: `{_BAR_ITEMS_LABEL}` ignored",
            retired_bar_items_message(),
            "drop the key from the profile, or run `osprey init --revalidate`",
        )
    return raw


def retired_bar_items_message() -> str:
    """What the dropped ``web.bar_items`` is told: where the bars went."""
    return (
        "The web terminal's sidebar replaced the header and the status bar that "
        "key arranged: Workspace (Agent, Artifacts, Script runs, Events), Tools "
        "(one row per panel) and ☰ More. Its groups are arranged in the browser, "
        "per user, so nothing reads the key."
    )


def retired_approval_policy_message(tools: list[str]) -> str:
    """What ``osprey init --revalidate`` reports for the dropped policies of *tools*."""
    spelled = ", ".join(f"`{_APPROVAL_POLICY_LABEL}.{tool}`" for tool in tools)
    return (
        f"{spelled} dropped: the write switch's slider on the control-target chip "
        "(off / asked / allowed) decides whether a governed write asks, so a "
        "per-tool policy for it is no longer read. Three consequences: a `skip` "
        "policy no longer runs it unprompted (it prompts at asked; pick allowed on "
        "an allowed tier for that); an `always` policy no longer prompts at "
        "allowed (an `execute: always` loses its prompt on read-only code); and "
        "`approval.enabled: false` no longer silences governed tools (it still "
        "silences every other tool)"
    )


#: The ``web:`` keys the web terminal no longer reads. The first is refused rather
#: than ignored: ignoring ``web.expert_view: false`` would offer a terminal the
#: deployment ruled out.
RETIRED_TERMINAL_KEY = "web.expert_view"
TERMINAL_KEY = "web.terminal"
RETIRED_LAYOUT_KEY = "web.ui_mode"


def _leaf_spellings(
    node: Any, segments: list[str], parents: tuple[tuple[dict, str], ...] = ()
) -> list[tuple[tuple[dict, str], ...]]:
    """Every way mapping *node* writes the leaf *segments*, as a (mapping, key) chain."""
    if not isinstance(node, dict):
        return []
    found: list[tuple[tuple[dict, str], ...]] = []
    for cut in range(1, len(segments) + 1):
        head = ".".join(segments[:cut])
        if head not in node:
            continue
        chain = (*parents, (node, head))
        rest = segments[cut:]
        found.extend([chain] if not rest else _leaf_spellings(node[head], rest, chain))
    return found


def normalize_retired_web_keys(raw: dict[str, Any], source: str) -> dict[str, Any]:
    """Refuse ``web.expert_view`` and drop ``web.ui_mode`` under ``config:``, in place.

    ``web.expert_view`` says whether the deployment offers a terminal, so the
    document is refused rather than read as saying nothing. ``web.ui_mode``
    chose a layout that no longer exists, so it loses every spelling (and any
    mapping that empties) with one warning per *source* and spelling.

    Args:
        raw: One raw profile mapping, mutated in place.
        source: How to name the document in the error and the warning.

    Returns:
        ``raw``.

    Raises:
        BuildProfileError: If the document states ``web.expert_view``.
    """
    config = raw.get("config")
    for chain in _leaf_spellings(config, RETIRED_TERMINAL_KEY.split(".")):
        spelled = ": ".join(key for _mapping, key in chain)
        value = chain[-1][0][chain[-1][1]]
        value = str(value).lower() if isinstance(value, bool) else value
        raise BuildProfileError(
            f"{source} states `{spelled}: {value}`, which is no longer read. Write "
            f"`{TERMINAL_KEY}: {value}` in its place: it says whether this deployment "
            "offers the terminal."
        )
    for chain in _leaf_spellings(config, RETIRED_LAYOUT_KEY.split(".")):
        spelled = ": ".join(key for _mapping, key in chain)
        for mapping, key in reversed(chain):
            del mapping[key]
            if mapping:
                break
        if (source, spelled) not in _WARNED_RETIRED_KEYS:
            _WARNED_RETIRED_KEYS.add((source, spelled))
            _LOGGER.warning("%s: `%s` is no longer read; delete it", source, spelled)
    return raw


#: The gallery no longer seeds a shipped example artifact, so the key that
#: switched it on is dropped from a profile that still states it.
RETIRED_EXAMPLE_ARTIFACT_KEY = "artifact_server.example_artifact"


def normalize_retired_example_artifact(raw: dict[str, Any], source: str) -> dict[str, Any]:
    """Drop ``artifact_server.example_artifact`` under ``config:``, in place.

    Every repo materialized from the demo preset states it. Each
    spelling (and any mapping that empties) warns once per *source* and is
    dropped.

    Args:
        raw: One raw profile mapping, mutated in place.
        source: How to name the document in the warning.

    Returns:
        ``raw``.
    """
    for chain in _leaf_spellings(raw.get("config"), RETIRED_EXAMPLE_ARTIFACT_KEY.split(".")):
        spelled = ": ".join(key for _mapping, key in chain)
        for mapping, key in reversed(chain):
            del mapping[key]
            if mapping:
                break
        if (source, spelled) not in _WARNED_RETIRED_KEYS:
            _WARNED_RETIRED_KEYS.add((source, spelled))
            _LOGGER.warning("%s: `%s` is no longer read; delete it", source, spelled)
    return raw


#: The retired LATTICE panel's id, and the ``config:`` paths that configured it:
#: its ``web.panels`` block and the dashboard server's own section.
RETIRED_PANEL_ID = "lattice"
_RETIRED_PANEL_CONFIG = (("web", "panels", RETIRED_PANEL_ID), ("lattice_dashboard",))


def _drop_config_path(node: dict, prefix: tuple[str, ...], path: tuple[str, ...] = ()) -> list[str]:
    """Delete every key of *node* at or below *prefix*, in any dotted spelling.

    A mapping emptied by the deletion goes with it. Returns the dotted path of
    each key deleted.
    """
    dropped: list[str] = []
    for key in list(node):
        if not isinstance(key, str):
            continue
        full = path + tuple(key.split("."))
        depth = min(len(full), len(prefix))
        if full[:depth] != prefix[:depth]:
            continue
        if len(full) >= len(prefix):
            del node[key]
            dropped.append(".".join(full))
        elif isinstance(node[key], dict):
            dropped.extend(_drop_config_path(node[key], prefix, full))
            if not node[key]:
                del node[key]
    return dropped


def normalize_retired_panel(raw: dict[str, Any], source: str) -> dict[str, Any]:
    """Drop the retired LATTICE panel from one profile document, in place.

    Every repo materialized from the demo preset selects it, and a
    tab that no longer exists has nothing to protect, so each spelling — the
    ``web_panels`` entry and its ``config:`` keys — warns once per *source* and
    is dropped. A ``default_panel`` naming it is judged on the resolved profile
    (:func:`drop_retired_default_panel`): the lattice application's panel has the
    same id, and one document cannot tell whether the deployment runs it.

    Args:
        raw: One raw profile mapping, mutated in place.
        source: How to name the document in the warning.

    Returns:
        ``raw``.
    """
    panels = raw.get("web_panels")
    if isinstance(panels, list) and RETIRED_PANEL_ID in panels:
        raw["web_panels"] = [panel for panel in panels if panel != RETIRED_PANEL_ID]
        _warn_retired_panel(source, f"web_panels: {RETIRED_PANEL_ID}")
    config = raw.get("config")
    if isinstance(config, dict):
        for prefix in _RETIRED_PANEL_CONFIG:
            for spelled in _drop_config_path(config, prefix):
                _warn_retired_panel(source, f"config: {spelled}")
    return raw


def drop_retired_default_panel(raw: dict[str, Any]) -> dict[str, Any]:
    """Drop a ``default_panel`` naming the retired LATTICE panel from a resolved profile.

    The lattice application's panel carries the retired panel's id, so the key
    stays when the resolved ``apps:`` block names that application; whether this
    login shows it is the profile's validation.

    Args:
        raw: The resolved profile mapping, mutated in place.

    Returns:
        ``raw``.
    """
    if raw.get("default_panel") != RETIRED_PANEL_ID:
        return raw
    apps = raw.get("apps")
    if isinstance(apps, dict) and RETIRED_PANEL_ID in apps:
        return raw
    del raw["default_panel"]
    _warn_retired_panel("the profile", f"default_panel: {RETIRED_PANEL_ID}")
    return raw


def _warn_retired_panel(source: str, spelled: str) -> None:
    if (source, spelled) in _WARNED_RETIRED_KEYS:
        return
    _WARNED_RETIRED_KEYS.add((source, spelled))
    _LOGGER.warning(
        "%s: `%s` is no longer read — the LATTICE panel was retired; delete it",
        source,
        spelled,
    )


def refuse_layer_file_spellings(root_dir: Path) -> None:
    """Read every login file of the deployment at *root_dir* through the parse point.

    A command that judges the whole deployment merges a login file over the
    root only when it renders that login, so a retired spelling in one is
    refused here, before anything is rendered, naming the file.

    Args:
        root_dir: The deployment repo, the directory holding ``profile.yml``.

    Raises:
        BuildProfileError: On the first retired spelling, or a file that is
            not valid YAML.
    """
    from .profile_root import layer_files

    for _kind, path in layer_files(root_dir):
        _read_profile_document(path, path.relative_to(root_dir).as_posix())


def _read_profile_document(path: Path, source: str | None = None) -> Any:
    """Read one raw profile-YAML document.

    Args:
        path: File to read.
        source: How to name the file in error messages (defaults to ``path``).

    Returns:
        The parsed document — normalized in place when it is a mapping.

    Raises:
        BuildProfileError: On invalid YAML.
    """
    return _parse_profile_document(
        path.read_text(encoding="utf-8"), str(path) if source is None else source
    )


def _parse_profile_document(text: str, source: str, *, record: bool = False) -> Any:
    """Parse one raw profile-YAML document.

    The only YAML parse of a profile document in the pipeline (pinned
    by a guard test), reached from files through :func:`_read_profile_document`
    and directly for a document that exists only as text — the profile the
    emitter would write. Mapping-shape checks stay with the callers so each
    keeps naming its own layer ("Override must be a YAML mapping", ...); a
    non-mapping document is returned exactly as parsed.

    Args:
        text: The document.
        source: How to name it in error messages.
        record: The document is OSPREY's own record of what a preset once
            produced, not a file anyone configures. A spelling retired since
            is what the preset said then, so it is read, not refused.

    Returns:
        The parsed document — normalized in place when it is a mapping.

    Raises:
        BuildProfileError: On invalid YAML, or a retired spelling.
    """
    try:
        raw = yaml_loader.safe_load(text)
    except yaml.YAMLError as e:
        raise BuildProfileError(f"Invalid YAML in {source}: {e}") from e
    if isinstance(raw, dict):
        _normalize_empty_collections(raw)
        if not record:
            refuse_retired_spellings(raw, source)
        normalize_retired_web_keys(raw, source)
        normalize_retired_example_artifact(raw, source)
        normalize_retired_panel(raw, source)
        normalize_retired_bar_items(raw, source)
    return raw
