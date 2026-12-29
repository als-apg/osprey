"""The render's sources file: where each rendered setting came from.

Every render carries ``settings-sources.json`` at its root. The build writes it
(:class:`osprey.cli.build_cmd.SourcesRecorder`) and the running render's reader
reads it back (:mod:`osprey.interfaces.web_terminal.settings_page.render_reader`);
this module is the contract the two share, and it stays a light leaf module so
the build and the web terminal can both import it without importing each other.

The document::

    {
      "schema": 1,
      "keys": {"<dotted config leaf>": ["<source>", ...], ...},
      "person_skills": {"<skill entry>": "users/<name>.yml:<line>", ...},
      "watchdogs_off": {"<watchdog>": "profile.yml:<line>", ...}
    }

``keys`` covers every leaf of the render's ``config.yml``. A source reads
``<path>:<line>``, ``preset:<name>``, ``derived:<step>[@<source>]`` or
``default``. ``person_skills`` names each skill a person file turned on over its
access level, with the person file's line; it is present only in a person's
render whose file adds a skill. ``watchdogs_off`` names each watchdog the profile
declares and the render ships switched off (its ``enabled`` is not ``true``), with
the source of the profile's ``watchdogs:`` block; it is present only in a render
whose profile declares such a watchdog. A render with neither holds ``schema``
and ``keys`` and nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "KEYS_SECTION",
    "PERSON_SKILLS_SECTION",
    "SETTINGS_SOURCES_FILENAME",
    "SETTINGS_SOURCES_SCHEMA",
    "WATCHDOGS_OFF_SECTION",
    "SettingsSources",
    "read_settings_sources",
]

#: The render's sources file, at the root of every render directory.
SETTINGS_SOURCES_FILENAME = "settings-sources.json"

#: The document's schema version.
SETTINGS_SOURCES_SCHEMA = 1

#: The section mapping each config leaf to its sources.
KEYS_SECTION = "keys"

#: The section mapping each skill a person file adds to that file's line.
PERSON_SKILLS_SECTION = "person_skills"

#: The section mapping each watchdog the render ships switched off to the
#: source of the profile's ``watchdogs:`` block.
WATCHDOGS_OFF_SECTION = "watchdogs_off"


@dataclass(frozen=True, slots=True)
class SettingsSources:
    """One render's sources file, as read.

    Attributes:
        keys: Dotted config leaf -> its sources, in merge order.
        person_skills: Skill entry, as the person file spells it -> the
            person file's ``users/<name>.yml:<line>``; empty outside a person's
            render or when the person adds no skill.
        watchdogs_off: Watchdog name -> the source of the profile's
            ``watchdogs:`` block, for each declared watchdog the render ships
            switched off; empty when the profile declares none.
    """

    keys: Mapping[str, tuple[str, ...]]
    person_skills: Mapping[str, str]
    watchdogs_off: Mapping[str, str]


def _string_list(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return tuple(value)


def read_settings_sources(render_dir: Path) -> SettingsSources | None:
    """Read *render_dir*'s sources file, or ``None`` when it is absent or unreadable.

    A document of another schema, or whose sections are not the shapes above,
    reads as ``None``: a partial record would credit a setting to the wrong
    origin. An entry of the wrong shape inside a well-formed section is the same
    failure, not a skipped entry.
    """
    try:
        document = json.loads((render_dir / SETTINGS_SOURCES_FILENAME).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("schema") != SETTINGS_SOURCES_SCHEMA:
        return None
    raw_keys = document.get(KEYS_SECTION)
    raw_skills = document.get(PERSON_SKILLS_SECTION, {})
    raw_off = document.get(WATCHDOGS_OFF_SECTION, {})
    if not isinstance(raw_keys, dict):
        return None
    if not isinstance(raw_skills, dict) or not isinstance(raw_off, dict):
        return None
    keys: dict[str, tuple[str, ...]] = {}
    for dotted, sources in raw_keys.items():
        listed = _string_list(sources)
        if listed is None:
            return None
        keys[dotted] = listed
    for section in (raw_skills, raw_off):
        if not all(isinstance(source, str) for source in section.values()):
            return None
    return SettingsSources(
        keys=MappingProxyType(keys),
        person_skills=MappingProxyType(dict(raw_skills)),
        watchdogs_off=MappingProxyType(dict(raw_off)),
    )
