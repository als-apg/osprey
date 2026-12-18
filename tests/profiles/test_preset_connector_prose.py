"""The connector and archiver types the root presets name in prose.

A preset is a static document: it cannot render its "the alternatives are ..."
comment from :mod:`osprey_connectors.types`, so the enumeration is hand-kept and
goes stale silently the moment a connector is added or removed. These tests are
the pin that makes that loud.

What is read is narrow on purpose: the value of ``control_system.type`` /
``archiver.type`` plus the comment block directly above it — the prose that
introduces the key and lists its alternatives. Inside that block every
double-quoted lower_snake token is a type name; elsewhere in the file a quoted
token is as likely to be an approval policy or a render id.

Four rules. The third keeps a partial list honest; the fourth keeps the
complete one from being a list of names with nothing behind them:

1. every type name the block mentions is a type the framework actually ships —
   a renamed or deleted connector cannot be left behind in the copy;
2. ``demo``, the reference document, mentions every shipped type —
   a new connector nobody documented fails here;
3. a block that mentions only some of them points the reader at
   ``osprey config --defaults``, so a short list never reads as a complete one,
   and that ledger really does name every type — a pointer at a surface that
   enumerates nothing is worse than the short list it excuses;
4. every type the reference document names, it also SHOWS: at least one
   ``control_system.connector.<type>.`` line, or for an archiver an
   ``archiver.type: <type>`` line directly followed by an
   ``archiver.settings.`` line, live or commented, so a reader who picks a type
   off the list finds a stanza to start from rather than a name and nowhere to
   write it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from osprey_connectors.factory import BUILTIN_CONNECTORS
from osprey_connectors.types import CLI_CONTROL_SYSTEM_TYPES, SET_CONTROL_SYSTEM_TYPES

PRESET_DIR = Path(__file__).resolve().parents[2] / "src" / "osprey" / "profiles" / "presets"

#: The four documents an operator starts from.
ROOT_PRESETS = ("demo", "hello-world")

#: The preset that enumerates the alternatives, and is therefore held to the
#: complete list. The other three describe only the one type they set.
REFERENCE_PRESET = "demo"

#: Where a block sends a reader whose type it does not name.
FULL_LIST_POINTER = "osprey config --defaults"

#: The built-in archivers: the names ``archiver.type`` takes without a dotted path.
BUILTIN_ARCHIVERS = frozenset(c.name for c in BUILTIN_CONNECTORS if c.kind == "archiver")

#: ``live_standin`` is settable but not initable, so prose may name it while the
#: CLI choice list does not carry it.
SHIPPED = {
    "control_system.type": frozenset(SET_CONTROL_SYSTEM_TYPES),
    "archiver.type": BUILTIN_ARCHIVERS,
}

#: The complete list each block is measured against — what ``osprey init`` will
#: actually materialize, which is the narrower of the two control-system lists.
ADVERTISED = {
    "control_system.type": frozenset(CLI_CONTROL_SYSTEM_TYPES),
    "archiver.type": BUILTIN_ARCHIVERS,
}

#: Where a type's own stanza is written, per key. A stanza is recognised by its
#: dotted prefix rather than by any particular leaf: which leaves a connector
#: takes is the connector's business, and only the presence of a block is.
#: Every archiver shares one settings block, so an archiver stanza is the line
#: selecting the type followed directly by a line of that shared block.
STANZA_PREFIX = {
    "control_system.type": "control_system.connector.{name}.",
    "archiver.type": "archiver.type: {name}",
}

#: The block every archiver's settings are written under.
ARCHIVER_SETTINGS_PREFIX = "archiver.settings."

#: The archivers that take no settings: the line selecting one is its whole stanza.
ARCHIVERS_WITHOUT_SETTINGS = frozenset({"no_archiver"})

_QUOTED_TOKEN_RE = re.compile(r'"([a-z][a-z0-9_]*)"')
#: The ledger writes prose, and prose quotes a name in backticks.
_BACKTICK_TOKEN_RE = re.compile(r"`([a-z][a-z0-9_]*)`")


def _type_block(preset: str, key: str) -> tuple[set[str], str] | None:
    """The names *key*'s block in *preset* mentions, and the block's text.

    Returns ``None`` when the preset does not set *key* at all: a preset that
    stays silent makes no claim to check.
    """
    lines = (PRESET_DIR / f"{preset}.yml").read_text().splitlines()
    for index, line in enumerate(lines):
        if not line.strip().startswith(f"{key}:"):
            continue
        value = line.split(":", 1)[1].strip()
        comments: list[str] = []
        cursor = index - 1
        while cursor >= 0 and lines[cursor].strip().startswith("#"):
            comments.append(lines[cursor])
            cursor -= 1
        names = {value} if value else set()
        for comment in comments:
            names.update(_QUOTED_TOKEN_RE.findall(comment))
        return names, "\n".join(reversed(comments))
    return None


def _written(line: str) -> str:
    """*line* with its indentation and comment marker removed."""
    return line.strip().lstrip("#").strip()


def _stanza_lines(preset: str, key: str, name: str) -> list[str]:
    """The lines of *preset* that open a stanza for *name*, live or commented.

    A key is written only at the head of a line, so prose that names a block in
    passing ("its coordinates, ``archiver.mongodb_archiver.*``, are derived")
    does not count as showing one. An archiver's type line counts only when the
    line after it writes the shared settings block, unless the archiver takes
    no settings.
    """
    lines = (PRESET_DIR / f"{preset}.yml").read_text().splitlines()
    prefix = STANZA_PREFIX[key].format(name=name)
    if key != "archiver.type":
        return [line for line in lines if _written(line).startswith(prefix)]
    return [
        line
        for line, following in zip(lines, lines[1:], strict=False)
        if _written(line) == prefix
        and (
            name in ARCHIVERS_WITHOUT_SETTINGS
            or _written(following).startswith(ARCHIVER_SETTINGS_PREFIX)
        )
    ]


_CASES = [(preset, key) for preset in ROOT_PRESETS for key in SHIPPED]

#: One case per advertised type, read from the registry rather than listed here.
_STANZA_CASES = sorted((key, name) for key in ADVERTISED for name in ADVERTISED[key])


@pytest.mark.parametrize(("preset", "key"), _CASES)
def test_prose_names_only_shipped_types(preset: str, key: str) -> None:
    """No preset advertises a connector or archiver the framework does not have."""
    block = _type_block(preset, key)
    if block is None:
        pytest.skip(f"{preset} does not set {key}")
    assert block[0] <= SHIPPED[key]


@pytest.mark.parametrize("key", sorted(ADVERTISED))
def test_the_reference_preset_names_every_shipped_type(key: str) -> None:
    """A connector added without a line in the reference document fails here."""
    block = _type_block(REFERENCE_PRESET, key)
    assert block is not None
    assert ADVERTISED[key] <= block[0]


@pytest.mark.parametrize(("key", "name"), _STANZA_CASES)
def test_every_advertised_type_has_an_example_stanza(key: str, name: str) -> None:
    """A type the reference document advertises carries a block to copy.

    Naming a connector in the "the alternatives are ..." comment and then
    showing nothing for it leaves the reader to invent the block's spelling
    from the docs. A commented stanza counts: it is the starting point, not a
    rendered value. A newly registered type with no stanza reds here.
    """
    prefix = STANZA_PREFIX[key].format(name=name)

    assert _stanza_lines(REFERENCE_PRESET, key, name), (
        f"{REFERENCE_PRESET} advertises {name!r} for {key} but shows no "
        f"{prefix} stanza to start from"
    )


@pytest.mark.parametrize(("preset", "key"), _CASES)
def test_a_partial_list_points_at_the_full_one(preset: str, key: str) -> None:
    """Prose that names some of the types must say where the rest are.

    A block naming all of them passes on its own; the failure is the middle
    case, which reads as a complete list and is not one.
    """
    block = _type_block(preset, key)
    if block is None:
        pytest.skip(f"{preset} does not set {key}")
    names, comment_text = block
    if ADVERTISED[key] <= names:
        return
    assert FULL_LIST_POINTER in comment_text


def _ledger_note(key: str) -> str:
    """The comment block ``osprey config --defaults`` prints above *key*."""
    from osprey.cli.config_cmd import _render_defaults_ledger

    lines = _render_defaults_ledger().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(f"{key}: "))
    note: list[str] = []
    cursor = index - 1
    while cursor >= 0 and lines[cursor].startswith("# ") and not lines[cursor].startswith("# ──"):
        note.append(lines[cursor])
        cursor -= 1
    return "\n".join(reversed(note))


@pytest.mark.parametrize("key", sorted(ADVERTISED))
def test_the_pointed_at_ledger_names_every_type(key: str) -> None:
    """The surface a partial list sends the reader to lists the whole set.

    ``control_system.type`` and ``archiver.type`` have no fallback, so the
    ledger's ``default:`` column prints ``<required>`` and nothing else. Their
    admissible values are a closed set with nowhere else to appear for a reader
    holding only the ledger, so the manifest's ``default_note`` names them and
    this is the pin that keeps that list whole.
    """
    named = set(_BACKTICK_TOKEN_RE.findall(_ledger_note(key)))
    assert ADVERTISED[key] <= named
    assert named <= SHIPPED[key]
