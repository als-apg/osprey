"""A minimal render's simulator view, written as ``osprey build`` writes one.

The view is the five files under ``data/simulator/`` beside a render's
``config.yml``, each stamped with the schema :data:`osprey_connectors.simulation.view.SCHEMAS`
names. Its one model is the texture, so serving it loads no physics engine: every
channel is a setpoint the texture holds, written and read back as it is.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    SCENARIOS_FILE,
    SCHEMAS,
    SEEDS_FILE,
    SERVED_MODELS_FILE,
    VARIABLES_FILE,
    VIEW_RELPATH,
)

#: The facility code the view carries.
CODE = "CV1"

#: The setpoints the view serves, with the value each starts at.
SETPOINTS: dict[str, float] = {
    "CV1:MAG:A:SP": 1.0,
    "CV1:MAG:B:SP": 2.0,
    "CV1:MAG:LIM:SP": 3.0,
}

#: A readback the view serves; not writable.
READBACK = "CV1:BEAM:CURRENT"
READBACK_VALUE = 500.0


def _channel(address: str, *, role: str, unit: str) -> dict[str, Any]:
    return {
        "address": address,
        "role": role,
        "pair": address if role == "setpoint" else None,
        "value_type": "float",
        "unit": unit,
        "description": f"{address}, served by the texture.",
        "writable": role == "setpoint",
        "value_range": None,
        "owner": "texture",
        "on": None,
    }


def write_view(render_root: Path) -> Path:
    """Write the view under *render_root* and return its directory.

    The render's ``config.yml`` is the caller's: a deployment writes it beside
    the ``data/`` tree, which is where the in-process simulator looks for the view.
    """
    channels = [_channel(address, role="setpoint", unit="A") for address in SETPOINTS]
    channels.append(_channel(READBACK, role="readback", unit="mA"))
    seeds = {address: {"nominal": value} for address, value in SETPOINTS.items()}
    seeds[READBACK] = {"nominal": READBACK_VALUE}
    documents: dict[str, dict[str, Any]] = {
        SERVED_MODELS_FILE: {"models": ["texture"]},
        ADDRESSES_FILE: {"channels": sorted(c["address"] for c in channels), "status": []},
        VARIABLES_FILE: {
            "code": CODE,
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "served": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                }
            ],
            "channels": channels,
        },
        SEEDS_FILE: {"seeds": seeds},
        SCENARIOS_FILE: {"scenarios": [{"name": "nominal"}]},
    }
    view = render_root / Path(*VIEW_RELPATH.parts)
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        payload = {"schema": SCHEMAS[name], **document}
        (view / name).write_text(json.dumps(payload), encoding="utf-8")
    return view


def in_process_section(**block: Any) -> dict[str, Any]:
    """The ``control_system`` section of a deployment that runs the simulator in process."""
    return {
        "type": "virtual_accelerator",
        "writes": "allowed",
        "connector": {"virtual_accelerator": {"serving": "in_process", **block}},
    }
