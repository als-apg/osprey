"""Facility identity and facility zone, resolved in one place.

Every reader that needs the facility's name asks here, so the build path that
renders the agent prompts and the servers and apps that label their answers
cannot each pick their own spelling.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from difflib import get_close_matches
from pathlib import Path
from typing import Any, TypedDict
from zoneinfo import available_timezones

from osprey_connectors import config as connector_config
from osprey_facility import FACILITY_FILE, fold_code
from osprey_facility.errors import FacilityFileError
from osprey_facility.reading import load_facility

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_FACILITY_ZONE",
    "SET_FACILITY_ZONE",
    "FacilityIdentity",
    "closest_zone_name",
    "facility_identity",
    "facility_name",
    "facility_sentence",
    "identity_record",
    "is_zone_name",
    "to_facility_iso",
]

#: The zone every reader falls back to and every preset pins.
DEFAULT_FACILITY_ZONE = "UTC"

#: The one remedy sentence the build reminder and the health row both print.
SET_FACILITY_ZONE = (
    "Set system.timezone under `config:` in profile.yml to your facility's zone, "
    "for example America/New_York."
)


class FacilityIdentity(TypedDict):
    """Who a render's facility is.

    Attributes:
        code: The ``PN_LOCAL`` token that names the facility in identifiers.
        name: The display name.
        description: One free-form sentence, or ``None`` when none is authored.
    """

    code: str
    name: str
    description: str | None


def facility_identity(
    render_root: Path, project_name: str | None = None
) -> FacilityIdentity | None:
    """Read the facility identity of a render.

    The facility file at the root of the render is the source. A render without
    one answers with the identity the build would write for a project that
    authors none: the project name as the display name and its fold as the
    code.

    Args:
        render_root: The directory that holds the rendered ``config.yml``.
        project_name: The project's name, used where the facility file names no
            display name and as the whole identity where there is no file.

    Returns:
        FacilityIdentity | None: The identity, or ``None`` when there is neither
        a facility file nor a project name.

    Raises:
        FacilityFileError: The facility file is present but cannot be read, is
            not a JSON object, carries a header this reader does not read (the
            message names the rebuild), or names no identity code.
    """
    recorded = _recorded_identity(render_root)
    if recorded is not None:
        return identity_record(recorded, project_name)
    if not project_name:
        return None

    return {"code": fold_code(project_name), "name": project_name, "description": None}


def identity_record(recorded: Mapping[str, Any], project_name: str | None) -> FacilityIdentity:
    """The identity a recorded ``identity`` block gives its facility.

    The display name is the recorded ``name``, else the project name, else the
    ``code``: the one precedence every reader of a facility's identity applies.

    Args:
        recorded: The facility document's ``identity`` record; it carries a
            ``code``.
        project_name: The project's name, used where the record names no
            display name.

    Returns:
        FacilityIdentity: The identity, its ``description`` a ``str`` or
        ``None`` when none is authored.
    """
    code = str(recorded["code"])
    description = recorded.get("description")
    return {
        "code": code,
        "name": str(recorded.get("name") or project_name or code),
        "description": str(description) if description else None,
    }


def facility_name(render_root: Path, project_name: Any) -> str:
    """The display name of a render's facility.

    The ``name`` :func:`facility_identity` gives the render: the name its
    facility file records, else the project name, else the identity code.

    Args:
        render_root: The directory that holds the rendered ``config.yml``.
        project_name: The project's name as the config spells it; a falsy value
            names no project.

    Returns:
        str: The name, or ``""`` when there is neither a facility file nor a
        project name.

    Raises:
        FacilityFileError: The facility file is present but cannot be read, is
            not a JSON object, carries a header this reader does not read (the
            message names the rebuild), or names no identity code.
    """
    identity = facility_identity(render_root, str(project_name) if project_name else None)
    return identity["name"] if identity is not None else ""


def facility_sentence(render_root: Path, project_name: str | None = None) -> str:
    """One sentence that tells a model which facility it writes for.

    Appended to the framework's own prompts for model-written labels (session
    names, logbook drafts), which name no domain themselves. The sentence is
    the display name and, where the facility authors one, its description.

    Args:
        render_root: The directory that holds the rendered ``config.yml``.
        project_name: The project's name; a falsy value names no project.

    Returns:
        str: ``The facility is <name>: <description>``, ``The facility is
        <name>.`` without a description, or ``""`` when
        :func:`facility_identity` gives the render no identity. ``""`` too
        when the facility file cannot be read: a label is still written, so
        the refusal is logged here and the caller's prompt goes without the
        sentence.
    """
    try:
        identity = facility_identity(render_root, project_name or None)
    except FacilityFileError as exc:
        logger.warning("Model-written labels do not name the facility: %s", exc)
        return ""
    if identity is None:
        return ""
    description = " ".join((identity["description"] or "").split())
    if not description:
        return f"The facility is {identity['name']}."
    stop = "" if description.endswith((".", "!", "?")) else "."
    return f"The facility is {identity['name']}: {description}{stop}"


def _recorded_identity(render_root: Path) -> dict[str, Any] | None:
    """Return the ``identity`` record of the render's facility file, if it has one.

    Args:
        render_root: The directory that holds the rendered ``config.yml``.

    Returns:
        dict[str, Any] | None: The record, or ``None`` when the file is absent.

    Raises:
        FacilityFileError: The file is present but cannot be read, is not a
            JSON object, carries a header this reader does not read (the
            message names the rebuild), or names no identity code.
    """
    path = Path(render_root) / FACILITY_FILE
    try:
        document = load_facility(path)
    except FileNotFoundError:
        return None
    identity = document.get("identity")
    if not isinstance(identity, dict) or not identity.get("code"):
        raise FacilityFileError(f"The facility file {path} names no identity code")
    return identity


def is_zone_name(name: str) -> bool:
    """Whether *name* is a zone in the IANA time zone database, spelled exactly.

    Membership, not ``ZoneInfo(name)``: the lookup opens a file, so on a
    case-insensitive filesystem it accepts ``america/los_angeles``, while the
    case-sensitive filesystem of every container refuses it. A host with no
    zone database at all (no system tzdata and no ``tzdata`` wheel) cannot
    judge, so it accepts every name rather than refusing all of them.

    Args:
        name: The zone name as written.

    Returns:
        bool: ``True`` when the name is a zone, or when there is no database.
    """
    if name == DEFAULT_FACILITY_ZONE:
        return True
    zones = available_timezones()
    if not zones:
        return True
    return name in zones


def closest_zone_name(name: str) -> str | None:
    """The zone a mistyped *name* most likely meant.

    A case-insensitive exact match first, then the closest spelling.

    Args:
        name: The zone name as written.

    Returns:
        str | None: A zone name, or ``None`` when nothing is close.
    """
    zones = available_timezones()
    folded = name.casefold()
    for zone in zones:
        if zone.casefold() == folded:
            return zone
    matches = get_close_matches(name, sorted(zones), n=1, cutoff=0.8)
    return matches[0] if matches else None


def to_facility_iso(value: Any) -> str | None:
    """Render a value as a facility-local ISO-8601 string with explicit offset.

    The single shared timestamp-egress transform for agent- and operator-facing
    output (the ARIEL MCP ``serialize_entry``/``entry_get`` and the ARIEL web
    responses). An aware datetime is converted to the facility zone; a naive
    datetime is treated as facility-local wall-clock via
    :func:`~osprey_connectors.config.localize_facility` (never the box ``$TZ``);
    ``None`` passes through; anything else degrades to ``str(value)`` so callers
    never crash on an unexpected shape.
    """
    if value is None:
        return None
    if hasattr(value, "astimezone"):  # a datetime
        # localize_facility stamps the naive case; astimezone converts aware
        # values into the facility zone for display.
        # Read through the module, so the zone is the one the connector
        # package's config resolver answers at call time.
        zone = connector_config.get_facility_timezone()
        return str(connector_config.localize_facility(value).astimezone(zone).isoformat())
    return str(value)
