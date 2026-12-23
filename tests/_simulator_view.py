"""Stage a render's simulator view, its channel records and scenarios, as the build does."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from osprey.facility.views import view_bytes
from osprey.facility.views.simulator import SCENARIOS_DIR, SCENARIOS_FILE, SCENARIOS_SCHEMA
from osprey_connectors.simulation.view import SCHEMAS
from osprey_facility.sources import read_yaml

#: The documents of a texture-only view with no channels, by file name.
_MINIMAL_VIEW: Mapping[str, Mapping[str, Any]] = {
    "simulated_models.json": {"models": ["texture"]},
    "addresses.json": {
        "channels": [],
        "status": [],
        "server_health": [
            "T:SIM:texture:HEARTBEAT",
            "T:SIM:texture:UPTIME",
            "T:SIM:texture:ENGINEER",
        ],
    },
    "variables.json": {
        "code": "T",
        "models": [
            {
                "name": "texture",
                "engine": "texture",
                "simulated": True,
                "settings": {},
                "deck": None,
                "wiring": [],
            }
        ],
        "channels": [],
    },
    "behaviours.json": {"behaviours": {}},
}


def write_scenarios_view(
    render: Path,
    scenarios: Mapping[str, Mapping[str, Any]],
    files: Path | None = None,
) -> Path:
    """Write ``<render>/data/simulator/scenarios.json`` listing ``scenarios``.

    Each other view document not already present is written as a minimal
    texture-only view, so the directory opens as a simulator view.

    Args:
        render: The render's root.
        scenarios: Scenario name -> its blocks (``description``, ``archiver``,
            ``logbook``, ...), carried verbatim.
        files: A facility ``simulation/scenarios/`` directory whose ``<name>/``
            subdirectories, holding the files the entries attach, are copied
            beside the view as the build copies them.

    Returns:
        The file written.
    """
    document = {
        "schema": SCENARIOS_SCHEMA,
        "scenarios": [{"name": name, **dict(scenarios[name])} for name in sorted(scenarios)],
    }
    path = render / "data" / "simulator" / SCENARIOS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(view_bytes(document))
    for name, minimal in _MINIMAL_VIEW.items():
        if not (path.parent / name).is_file():
            (path.parent / name).write_bytes(view_bytes({"schema": SCHEMAS[name], **minimal}))
    if files is not None:
        for name in scenarios:
            if (files / name).is_dir():
                shutil.copytree(files / name, path.parent / SCENARIOS_DIR / name)
    return path


def facility_scenarios(directory: Path) -> dict[str, dict[str, Any]]:
    """The scenarios of a facility's ``simulation/scenarios/`` directory, by file stem."""
    return {
        path.stem: read_yaml(path.read_text(encoding="utf-8")) or {}
        for path in sorted(directory.glob("*.yaml"))
    }


def view_channel(address: str, owner: str = "texture", **fields: Any) -> dict[str, Any]:
    """One channel record, every field filled.

    A readback by default, owned by ``owner``; a setpoint pairs with itself
    unless ``pair`` says otherwise. Any other field in ``fields`` replaces its
    default or is added to the record.
    """
    role = fields.pop("role", "readback")
    return {
        "address": address,
        "role": role,
        "pair": address if role == "setpoint" else None,
        "value_type": "float",
        "unit": None,
        "description": None,
        "writable": False,
        "value_range": None,
        "owner": owner,
        "on": None,
        **fields,
    }


def view_record(record_id: str, address: str, direction: str, **keys: Any) -> dict[str, Any]:
    """One wiring record of one channel, as ``variables.json`` states it.

    A written channel is the record's one input, a read channel its one read;
    ``default`` goes on the channel's entry, every other key on the record.
    """
    entry = {"address": address}
    if "default" in keys:
        entry["default"] = keys.pop("default")
    side = "inputs" if direction == "write" else "reads"
    return {"id": record_id, side: [entry], **keys}


#: The keys of a channel entry that are the entry's own, and none of its record's.
_CHANNEL_ONLY = frozenset({"id", "address", "direction", "held", "mixed", "inputs"})


def channel_record(channel: Mapping[str, Any]) -> dict[str, Any]:
    """The wiring record of one channel alone, from its ``wired_channels`` entry.

    An engine describes a record. What it makes of one channel of a record of
    several is what it makes of the record that names that channel alone.
    """
    keys = {key: value for key, value in channel.items() if key not in _CHANNEL_ONLY}
    return view_record(
        str(channel.get("id", channel["address"])),
        str(channel["address"]),
        str(channel["direction"]),
        **keys,
    )


#: The fields of a :func:`write_texture_view` channel that go to ``behaviours.json``.
_SEED_FIELDS = ("start", "noise", "drift", "clamp")


def write_texture_view(
    render: Path,
    channels: Mapping[str, Mapping[str, Any]],
    scenarios: Mapping[str, Mapping[str, Any]] | None = None,
    models: Sequence[Mapping[str, Any]] = (),
) -> Path:
    """Write a whole simulator view, every document carrying its schema.

    Args:
        render: The render's root.
        channels: Address -> its ``value_type`` (``float`` when absent),
            ``options``, ``role`` (``readback`` when absent) and ``owner``
            (``texture`` when absent), plus the behaviour fields ``start``,
            ``noise``, ``drift`` and ``clamp``.
        scenarios: Scenario name -> its blocks, as :func:`write_scenarios_view`
            takes them.
        models: Served physics models, each a ``variables.json`` model record
            (``name``, ``engine``, ``settings``, ``deck`` and ``wiring``, every
            wiring record carrying its ``engine_role``, ``plane`` and ``refresh``);
            each is listed as served with its status and IOC health addresses.

    Returns:
        The view directory, ``<render>/data/simulator``.
    """
    records = []
    seeds: dict[str, dict[str, Any]] = {}
    for address in sorted(channels):
        spec = dict(channels[address])
        role = spec.get("role", "readback")
        records.append(
            view_channel(
                address,
                spec.get("owner", "texture"),
                role=role,
                value_type=spec.get("value_type", "float"),
                writable=role == "setpoint",
                **({"options": spec["options"]} if "options" in spec else {}),
            )
        )
        seed = {field: spec[field] for field in _SEED_FIELDS if field in spec}
        if seed:
            seeds[address] = seed
    physics = [{"simulated": True, **dict(model)} for model in models]
    names = sorted(str(model["name"]) for model in physics)
    view = render / "data" / "simulator"
    documents = {
        "simulated_models.json": {"models": [*names, "texture"]},
        "addresses.json": {
            "channels": sorted(channels),
            "status": [f"T:SIM:{name}:STATUS" for name in names],
            "server_health": [
                f"T:SIM:{name}:{signal}"
                for name in (*names, "texture")
                for signal in ("HEARTBEAT", "UPTIME", "ENGINEER")
            ],
        },
        "variables.json": {"code": "T", "models": physics, "channels": records},
        "behaviours.json": {"behaviours": seeds},
    }
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (view / name).write_bytes(view_bytes({"schema": SCHEMAS[name], **document}))
    write_scenarios_view(render, {"nominal": {}, **(scenarios or {})})
    return view
