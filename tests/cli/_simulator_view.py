"""A simulator view under a stubbed ``build/``, for the ``osprey sim`` CLI tests.

The view holds one physics model, ``SR``, served by the ``stub`` engine this
module registers, plus the texture. ``SR`` fails to build when an active
scenario seeds its ``poison`` fault, with :data:`SR_ERROR` as its error text.
No real engine runs, so a test reads model status without a lattice.

:func:`add_deck_models` adds two more stub models the way a facility states
them: ``RING2``, which wires a readback over a deck the view no longer holds (so
it fails, as a model whose deck was taken away does), and ``BR``, which names
no deck and wires nothing (so it is not built, by design).
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from lume.model import LUMEModel
from lume.variables import ScalarVariable, Variable

from osprey_connectors.simulation.engines import ENGINE_GROUP
from osprey_connectors.simulation.view import SCHEMAS
from tests._simulator_view import view_channel, write_scenarios_view

#: The rendered config of a deployment serving the view's simulator in process.
IN_PROCESS_CONFIG = """\
claude_code:
  provider: anthropic
control_system:
  type: virtual_accelerator
  connector:
    virtual_accelerator:
      serving: in_process
"""

#: The error text ``SR`` fails with while a scenario seeds its ``poison`` error.
SR_ERROR = "closed orbit is not finite at 3 monitors"

#: A scenario that fails ``SR``.
SR_BROKEN = {
    "name": "sr-broken",
    "description": "SR cannot find a closed orbit.",
    "errors": {"SR": {"targets": {"poison": {"dose": 1.0}}, "stated": ["places.SR"]}},
}

#: The scenario every view lists.
NOMINAL = {"name": "nominal", "description": "Baseline machine."}

_BPM = "SR:DIAG:BPM:01:POSITION:X"
_TEXTURE_SP = "SR:VAC:PUMP:01:CURRENT:SP"


class _StubModel(LUMEModel):
    """One readback that always reads the same value."""

    def __init__(self) -> None:
        self._variables: dict[str, Variable] = {
            _BPM: ScalarVariable(name=_BPM, read_only=True),
        }

    @property
    def supported_variables(self) -> dict[str, Variable]:
        return self._variables

    def reset(self) -> None:
        pass

    def _set(self, values: dict[str, Any]) -> None:
        del values

    def _get(self, names: list[str]) -> dict[str, Any]:
        return dict.fromkeys(names, 0.0)


def _build(model: str, wiring: Any, deck: Any, settings: Any, active: Any = None) -> Any:
    del model, wiring, settings
    if deck is not None:
        Path(deck).read_bytes()
    if (active or {}).get("poison/dose"):
        raise RuntimeError(SR_ERROR)
    return _StubModel()


_STUB = SimpleNamespace(build=_build)
#: The module name the ``stub`` engine's entry point loads :data:`_STUB` from.
_STUB_MODULE = "_osprey_cli_stub_engine"


def register_stub_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register this module's ``stub`` engine beside every engine this Python registers."""
    monkeypatch.setitem(sys.modules, _STUB_MODULE, _STUB)
    real = importlib.metadata.entry_points
    stub = importlib.metadata.EntryPoint(name="stub", value=_STUB_MODULE, group=ENGINE_GROUP)

    def entry_points(**selection: Any) -> Any:
        if selection.get("group") != ENGINE_GROUP:
            return real(**selection)
        return importlib.metadata.EntryPoints((*real(**selection), stub)).select(**selection)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)


def write_simulator_view(
    build: Path, scenarios: Sequence[Mapping[str, Any]] = (NOMINAL, SR_BROKEN)
) -> Path:
    """Write the view into ``<build>/data/simulator`` and return its directory.

    Args:
        build: The render directory, ``<repo>/build``.
        scenarios: The scenarios ``scenarios.json`` lists, sorted by name there.

    Returns:
        The view directory.
    """
    channels = [view_channel(_BPM, "SR"), view_channel(_TEXTURE_SP, role="setpoint")]
    documents = {
        "simulated_models.json": {"models": ["SR", "texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": ["erf:SIM:SR:STATUS"],
        },
        "variables.json": {
            "code": "erf",
            "models": [
                {
                    "name": "SR",
                    "engine": "stub",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [
                        {
                            "id": "0",
                            "address": _BPM,
                            "direction": "read",
                            "engine_role": "monitor",
                            "plane": "x",
                            "refresh": "pass",
                        }
                    ],
                },
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                },
            ],
            "channels": sorted(channels, key=lambda channel: channel["address"]),
        },
        "behaviours.json": {"behaviours": {_TEXTURE_SP: {"start": 5.0}}},
    }
    view = build / "data" / "simulator"
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    write_scenarios_view(
        build, {str(s["name"]): {k: v for k, v in s.items() if k != "name"} for s in scenarios}
    )
    return view


#: The readback ``RING2`` wires, over its deck.
RING2_READBACK = "RING2:DIAG:BPM:01:POSITION:X"


def add_deck_models(view: Path) -> None:
    """Add ``RING2``, whose deck is missing, and ``BR``, which names no deck, to ``view``."""
    variables = json.loads((view / "variables.json").read_text(encoding="utf-8"))
    variables["channels"] = sorted(
        [*variables["channels"], view_channel(RING2_READBACK, "RING2")],
        key=lambda channel: channel["address"],
    )
    variables["models"] = [
        {
            "name": "RING2",
            "engine": "stub",
            "simulated": True,
            "settings": {},
            "deck": "decks/RING2.json",
            "wiring": [
                {
                    "id": "1",
                    "address": RING2_READBACK,
                    "direction": "read",
                    "engine_role": "monitor",
                    "plane": "x",
                    "refresh": "pass",
                }
            ],
        },
        {
            "name": "BR",
            "engine": "stub",
            "simulated": True,
            "settings": {},
            "deck": None,
            "wiring": [],
        },
        *variables["models"],
    ]
    (view / "variables.json").write_text(json.dumps(variables), encoding="utf-8")
    addresses = json.loads((view / "addresses.json").read_text(encoding="utf-8"))
    addresses["channels"] = sorted([*addresses["channels"], RING2_READBACK])
    addresses["status"] = ["erf:SIM:RING2:STATUS", "erf:SIM:BR:STATUS", *addresses["status"]]
    (view / "addresses.json").write_text(json.dumps(addresses), encoding="utf-8")
    served = json.loads((view / "simulated_models.json").read_text(encoding="utf-8"))
    served["models"] = ["RING2", "BR", *served["models"]]
    (view / "simulated_models.json").write_text(json.dumps(served), encoding="utf-8")
