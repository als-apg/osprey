"""The change targets that are not one config key, and what each one needs.

Most proposable rows of the settings page are config keys, and the settings
registry answers for them. Six kinds of row are not, and this fixed table
answers for those instead. A target is spelled as a *handle*:

* ``skills:<name>`` — a skill on or off for every login, in ``profile.yml``;
  only the admin may propose it.
* ``person-skill:<name>`` — an OSPREY library skill one login adds for itself,
  in that login's person file.
* ``limits:<channel>`` — one channel's entry in the deployment's limits file:
  changed, added or removed.
* ``watchdogs.<name>.enabled`` — one watchdog on or off, in ``profile.yml``.
* ``text:<piece>`` — the whole body of one authored instruction piece, in the
  deployment's agent text; every login may propose it.
* ``person-text:<user>`` — the body of one login's own instruction piece, in
  the deployment's agent text for that login.

Only authored pieces have a text handle: a generated piece names the settings
it is built from, and a piece's frontmatter is never a change target.

Each handle states the file an accepted change lands in, who it reaches, where
the value it is checked against comes from (:class:`BaseSource`), and the data
that decides its marks. A config key's value is checked against the rendered
``config.yml`` and the render's sources map (:data:`KEY_BASE_SOURCE`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from osprey.settings_registry import Direction, DirectionKind
from osprey_connectors.types import LIMITS_MODE_EXCLUSIVE

__all__ = [
    "HANDLES",
    "KEY_BASE_SOURCE",
    "LIMIT_FIELDS",
    "LOOSENING_SKILLS",
    "BaseSource",
    "FileKind",
    "Handle",
    "Reach",
    "base_source_of",
    "handle_of",
]


class FileKind(StrEnum):
    """The deployment file an accepted change lands in."""

    #: The deployment profile, ``profile.yml``.
    PROFILE = "profile"
    #: The requesting login's person file, ``users/<roster name>.yml``.
    PERSON = "person"
    #: The deployment's limits file.
    LIMITS = "limits"
    #: The deployment's agent text: the file an authored instruction piece's
    #: body is taken from (under ``agent/``, or a helper's or skill's own file).
    AGENT = "agent"


class Reach(StrEnum):
    """Whom an accepted change reaches."""

    #: Every login of the deployment.
    EVERY_LOGIN = "every-login"
    #: The requesting login only.
    THIS_LOGIN = "this-login"


class BaseSource(StrEnum):
    """Where the value a change line is checked against comes from."""

    #: The rendered ``config.yml`` for the value, the render's sources map for
    #: the file that sets it.
    CONFIG = "config"
    #: The deployment's files at the base of the pull request (``profile.yml``,
    #: ``tiers/``, ``apps/*/app.yml``), fetched from the forge: a render cannot
    #: tell a profile skill from one an access level or app turns on.
    FORGE = "forge"
    #: The facts the build records of the login's person file.
    PERSON_FILE = "person-file"
    #: The channel's entry, parsed by the limits loader the render uses.
    LIMITS_ENTRY = "limits-entry"
    #: The rendered watchdogs (on) and the sources file's ``watchdogs_off``
    #: section (off, with its ``profile.yml`` line).
    WATCHDOGS = "watchdogs"
    #: The hash of the piece's source body without its frontmatter, as the
    #: pieces record carries it.
    TEXT = "text"


#: Where a config key's checked value comes from.
KEY_BASE_SOURCE = BaseSource.CONFIG

#: The skills whose turning on loosens: the one that lets the agent edit the
#: deployment's settings.
LOOSENING_SKILLS = frozenset({"setup-mode"})


def _frozen(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(mapping))


#: The fields of a limits entry: the JSON type each takes, and the value an
#: entry that leaves one out holds (the limits loader's own defaults).
LIMIT_FIELDS: Mapping[str, tuple[str, Any]] = _frozen(
    {
        "min_value": ("number", None),
        "max_value": ("number", None),
        "max_step": ("number", None),
        "writable": ("bool", None),
        "confirm": ("bool", True),
    }
)


@dataclass(frozen=True, slots=True)
class Handle:
    """One kind of change target that is not a config key.

    Attributes:
        kind: The handle's name, e.g. ``limits``.
        spelling: The handle as written, ``<name>`` standing for its argument.
        file: The file an accepted change lands in.
        reach: Whom an accepted change reaches.
        base_source: Where the value a line is checked against comes from.
        admin_only: Whether only the admin may propose it.
        direction: For an on/off handle, the safe value; else ``None``.
        loosening_on: The arguments whose turning on loosens (for the other
            arguments a skill switch carries no mark).
        field_directions: For an entry handle, each field's direction.
        strict_on: The operations whose acceptance needs the name typed
            (``remove`` for an entry, or the unsafe value of a switch).
        add_loosens_in_mode: The limits mode in which adding an entry loosens
            (an entry added in any other mode tightens), or ``None``.
        accept_all_skips: Whether "accept all" leaves every line on this
            handle for the admin to decide one by one, whatever its marks.
    """

    kind: str
    spelling: str
    file: FileKind
    reach: Reach
    base_source: BaseSource
    admin_only: bool = False
    direction: Direction | None = None
    loosening_on: frozenset[str] = frozenset()
    field_directions: Mapping[str, Direction] = field(default_factory=lambda: _frozen({}))
    strict_on: frozenset[Any] = frozenset()
    add_loosens_in_mode: str | None = None
    accept_all_skips: bool = False

    def target(self, name: str) -> str:
        """The handle spelled for one argument, e.g. ``limits:SR:RF:01``."""
        return self.spelling.replace("<name>", name)


_LOW_SAFE = Direction(DirectionKind.RANGE, "low-safe")
_HIGH_SAFE = Direction(DirectionKind.RANGE, "high-safe")

SKILLS = Handle(
    kind="skills",
    spelling="skills:<name>",
    file=FileKind.PROFILE,
    reach=Reach.EVERY_LOGIN,
    base_source=BaseSource.FORGE,
    admin_only=True,
    loosening_on=LOOSENING_SKILLS,
)

PERSON_SKILL = Handle(
    kind="person-skill",
    spelling="person-skill:<name>",
    file=FileKind.PERSON,
    reach=Reach.THIS_LOGIN,
    base_source=BaseSource.PERSON_FILE,
    loosening_on=LOOSENING_SKILLS,
)

LIMITS = Handle(
    kind="limits",
    spelling="limits:<name>",
    file=FileKind.LIMITS,
    reach=Reach.EVERY_LOGIN,
    base_source=BaseSource.LIMITS_ENTRY,
    field_directions=_frozen(
        {
            # A wider range loosens: a lower minimum, a higher maximum.
            "min_value": _HIGH_SAFE,
            "max_value": _LOW_SAFE,
            # A larger step loosens, and no step limit at all is the loosest.
            "max_step": _LOW_SAFE,
            "writable": Direction(DirectionKind.SAFE, False),
            # Waiting for the readback to confirm a write is the safe side.
            "confirm": Direction(DirectionKind.SAFE, True),
        }
    ),
    strict_on=frozenset({"remove"}),
    # Under `exclusive` a channel with no entry is refused, so an added entry
    # opens it; under `optional` it was written unchecked, so an entry narrows it.
    add_loosens_in_mode=LIMITS_MODE_EXCLUSIVE,
)

WATCHDOG = Handle(
    kind="watchdogs",
    spelling="watchdogs.<name>.enabled",
    file=FileKind.PROFILE,
    reach=Reach.EVERY_LOGIN,
    base_source=BaseSource.WATCHDOGS,
    direction=Direction(DirectionKind.SAFE, True),
)

# A text body carries no direction: a typo fix is not "loosening". Every text
# line is still left for the admin to read, so "accept all" never takes one.
TEXT = Handle(
    kind="text",
    spelling="text:<name>",
    file=FileKind.AGENT,
    reach=Reach.EVERY_LOGIN,
    base_source=BaseSource.TEXT,
    accept_all_skips=True,
)

PERSON_TEXT = Handle(
    kind="person-text",
    spelling="person-text:<name>",
    file=FileKind.AGENT,
    reach=Reach.THIS_LOGIN,
    base_source=BaseSource.TEXT,
    accept_all_skips=True,
)

#: The handle table, by kind.
HANDLES: Mapping[str, Handle] = _frozen(
    {handle.kind: handle for handle in (SKILLS, PERSON_SKILL, LIMITS, WATCHDOG, TEXT, PERSON_TEXT)}
)

_WATCHDOG_PREFIX, _WATCHDOG_SUFFIX = "watchdogs.", ".enabled"


def handle_of(target: str) -> tuple[Handle, str] | None:
    """The handle a target is spelled with, and its argument.

    Returns ``None`` for a target no handle spells, such as a config key.
    """
    if target.startswith(_WATCHDOG_PREFIX) and target.endswith(_WATCHDOG_SUFFIX):
        name = target[len(_WATCHDOG_PREFIX) : -len(_WATCHDOG_SUFFIX)]
        if name and "." not in name:
            return WATCHDOG, name
        return None
    kind, sep, name = target.partition(":")
    handle = HANDLES.get(kind)
    if not sep or not name or handle is None or handle is WATCHDOG:
        return None
    return handle, name


def text_handle_of(target: str) -> tuple[Handle, str] | None:
    """The text handle a target is spelled with, and its argument; else ``None``."""
    found = handle_of(target)
    if found is None or found[0] not in (TEXT, PERSON_TEXT):
        return None
    return found


def base_source_of(target: str) -> BaseSource:
    """Where the value a line on ``target`` is checked against comes from."""
    found = handle_of(target)
    return KEY_BASE_SOURCE if found is None else found[0].base_source
