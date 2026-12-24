"""Simulated models: a simulated line's channels, read fresh as the single-pass tables.

A simulated model has no deck to compute from. Its analyses are what the simulator serves
right now, read through a connector to the deployment's default target, which must be
the virtual accelerator. Nothing is cached: every answer is a fresh read, stamped with
its ``read_at`` time.

A read never fails the request. Whatever stops it (another default target, a model the
simulator no longer serves, a connector that refuses, fails or hangs) is an answer with
``status: unavailable`` and a ``reason``, given within :data:`DEADLINE_S`: one deadline
covers the connect and every read, and the channels are read concurrently.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lattice_app.catalog import ANALYSES, normalize_result
from lattice_app.config import SERVED_NEEDS, Model
from osprey_connectors.config import get_config_value
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors
from osprey_connectors.simulation.engines import curve_from_record, evaluate
from osprey_connectors.simulation.view import SimulatorView
from osprey_connectors.types import TARGET_VA, default_target, resolve_target
from osprey_connectors.workspace import resolve_config_path

#: How long one served answer may take, connect and every read together. Well under
#: the tools' HTTP bound, so an unreachable simulator is an answer, never a timeout.
DEADLINE_S = 4.0

#: The units of each served table's columns.
UNITS: dict[str, dict[str, str]] = {
    "profile": {"s": "m", "energy_mev": "MeV", "size_x_m": "m", "size_y_m": "m", "size_z_m": "m"},
    "bpms": {"s": "m", "x_m": "m", "y_m": "m", "phase_advance_deg": "deg"},
}

#: The ``beam_profile`` columns and the served waveform each is read from.
PROFILE_COLUMNS = {
    "s": "s",
    "energy_mev": "energy",
    "size_x_m": "size_x",
    "size_y_m": "size_y",
    "size_z_m": "size_z",
}

#: The ``bpm_readings`` columns and the served monitor quantity each is read from.
BPM_COLUMNS = {"x_m": "bpm_x", "y_m": "bpm_y", "phase_advance_deg": "bpm_phase_advance"}

#: Each served monitor quantity's ``bpm_readings`` column.
_BPM_COLUMN_OF = {quantity: column for column, quantity in BPM_COLUMNS.items()}

ConnectorFor = Callable[[str], Awaitable[Any]]


@dataclass(frozen=True)
class Wire:
    """What the wiring says of one served channel.

    Attributes:
        element: The deck element the channel reads, which names a BPM row; ``None``
            when the record names none.
        curve: The calibration from the channel's value to physics units; ``None``
            when the channel serves physics units.
    """

    element: str | None
    curve: Any


class Unavailable(Exception):
    """A served read that cannot be answered, and why."""


def _section() -> dict[str, Any]:
    section = get_config_value("control_system", {})
    return section if isinstance(section, dict) else {}


def baseline() -> str:
    """The deployment's baseline control target."""
    return str(default_target(_section()))


async def build_connector(target: str) -> Any:
    """A connector for the baseline control target *target*, connected.

    In its container, compose names the baseline's name server; the config's gateways
    are the host's view, and connecting through them would replace it.
    """
    section = _section()
    kind = resolve_target(section, target)
    config = {**section, "type": kind}
    if os.environ.get("EPICS_CA_NAME_SERVERS") and target == default_target(section):
        connectors = dict(section.get("connector") or {})
        block = {k: v for k, v in (connectors.get(kind) or {}).items() if k != "gateways"}
        config["connector"] = {**connectors, kind: block}
    register_builtin_connectors()  # idempotent; a fresh process has none registered
    return await ConnectorFactory.create_control_system_connector(config, control_target=target)


def view_wiring(model: str) -> dict[str, Wire]:
    """The wiring of simulated model *model*, by address, from the render's simulator view.

    Raises:
        LookupError: The simulator does not serve *model*.
    """
    view = SimulatorView.of_render(Path(resolve_config_path()).parent)
    if model not in view.simulated():
        raise LookupError(f"the simulator does not serve {model}")
    wires: dict[str, Wire] = {}
    for binding in view.model(model).bindings:
        calibration = binding.record.get("calibration")
        curve = calibration.get("curve") if isinstance(calibration, Mapping) else None
        wire = Wire(binding.element, curve_from_record(curve) if curve is not None else None)
        for address in binding.addresses:
            wires[address] = wire
    return wires


def unoffered(model: Model, analysis: str) -> str:
    """Why simulated model *model* is not offered *analysis*."""
    needs = SERVED_NEEDS.get(analysis)
    if needs is None:
        return f"{analysis} is computed from a deck, and {model.name} is read from the simulator"
    wired = {str(entry.get("quantity")) for entry in model.served_quantities}
    return f"its wiring serves no {', '.join(sorted(needs - wired))}"


def note(model: Model) -> str | None:
    """What the panel says of a simulated model offered no analysis; ``None`` otherwise."""
    if not model.served or model.offered():
        return None
    needs = "; ".join(f"{name} reads {', '.join(sorted(q))}" for name, q in SERVED_NEEDS.items())
    return (
        f"{model.name} is served, but its wiring serves none of what a single-pass "
        f"analysis reads: {needs}"
    )


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _number(value: Any, curve: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"the value {value!r} is not a number")
    number = float(value)
    return evaluate(curve, number) if curve is not None and math.isfinite(number) else number


def _waveform(value: Any, curve: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"the value {value!r} is not a waveform")
    return [_number(item, curve) for item in value]


class ServedReader:
    """Reads simulated models' tables through one connector to the default target."""

    def __init__(
        self,
        connector_for: ConnectorFor = build_connector,
        *,
        target: Callable[[], str] = baseline,
        wiring: Callable[[str], Mapping[str, Wire]] = view_wiring,
        deadline_s: float = DEADLINE_S,
    ) -> None:
        """Build the reader.

        Args:
            connector_for: Builds the connector of one control target.
            target: The deployment's baseline control target.
            wiring: A simulated model's wiring by address; raises ``LookupError`` for a
                model the simulator does not serve.
            deadline_s: How long one answer may take, connect and reads together.
        """
        self._connector_for = connector_for
        self._target = target
        self._wiring = wiring
        self._deadline_s = deadline_s
        self._connector: Any = None
        self._building = asyncio.Lock()
        self._closing: set[asyncio.Task[None]] = set()

    async def _connected(self, target: str) -> Any:
        async with self._building:
            if self._connector is None:
                self._connector = await self._connector_for(target)
            return self._connector

    def _drop(self) -> None:
        """Forget the connector after a failure, so the next answer connects afresh."""
        connector, self._connector = self._connector, None
        if connector is not None:
            task = asyncio.ensure_future(self._disconnect(connector))
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    async def _disconnect(self, connector: Any) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(connector.disconnect(), self._deadline_s)

    async def _read(self, addresses: list[str]) -> dict[str, Any]:
        """Every address's value, read concurrently on the default target."""
        target = self._target()
        if target != TARGET_VA:
            raise Unavailable(
                "a simulated model is read on the virtual accelerator, and this deployment's "
                f"default target is {target}"
            )
        connector = await self._connected(target)
        values = await asyncio.gather(*(connector.read_channel(a) for a in addresses))
        return {address: value.value for address, value in zip(addresses, values, strict=True)}

    async def _answer(self, work: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(work, self._deadline_s)
        except Unavailable as exc:
            return {"status": "unavailable", "reason": str(exc)}
        except TimeoutError:
            self._drop()
            return {
                "status": "unavailable",
                "reason": f"the simulator did not answer within {self._deadline_s:g} s",
            }
        except (LookupError, ValueError, TypeError) as exc:
            return {"status": "unavailable", "reason": str(exc) or type(exc).__name__}
        except Exception as exc:  # any connector failure: the simulator cannot be read
            self._drop()
            reason = str(exc) or type(exc).__name__
            return {"status": "unavailable", "reason": f"the simulator cannot be read: {reason}"}

    async def probe(self, model: Model) -> dict[str, Any] | None:
        """``None`` when *model* reads now, else its unavailable answer; one channel read."""

        async def work() -> dict[str, Any]:
            self._wiring(model.name)
            entries = [
                entry
                for entry in model.served_quantities
                if entry.get("quantity") in {"s", *BPM_COLUMNS.values()}
            ]
            entries.sort(key=lambda entry: entry.get("quantity") != "s")
            if not entries:
                raise Unavailable(f"{model.name}'s wiring serves no channel the panel reads")
            await self._read([str(entries[0]["address"])])
            return {}

        answer = await self._answer(work())
        return answer or None

    async def read(self, model: Model, analysis: str) -> dict[str, Any]:
        """*analysis* of served *model*, read now: ``ready`` with tables, or ``unavailable``."""

        async def work() -> dict[str, Any]:
            wires = self._wiring(model.name)
            if analysis == "beam_profile":
                raw = await self._profile(model, wires)
            else:
                raw = await self._bpms(model, wires)
            document = normalize_result(ANALYSES[analysis], raw)
            return {"status": "ready", "read_at": _now(), **document}

        return await self._answer(work())

    async def _profile(self, model: Model, wires: Mapping[str, Wire]) -> dict[str, Any]:
        sources: dict[str, str] = {}
        for column, quantity in PROFILE_COLUMNS.items():
            address = next(
                (e["address"] for e in model.served_quantities if e.get("quantity") == quantity),
                None,
            )
            if address is None:
                raise Unavailable(f"{model.name}'s wiring serves no {quantity}")
            sources[column] = str(address)
        values = await self._read(list(sources.values()))
        columns = {
            column: _waveform(values[address], _curve(wires, address))
            for column, address in sources.items()
        }
        if len({len(column) for column in columns.values()}) > 1:
            raise ValueError(f"the waveforms {model.name} serves differ in length")
        return {"tables": {"profile": {"columns": columns, "units": UNITS["profile"]}}}

    async def _bpms(self, model: Model, wires: Mapping[str, Wire]) -> dict[str, Any]:
        rows: dict[Any, dict[str, Any]] = {}
        for entry in model.served_quantities:
            column = _BPM_COLUMN_OF.get(str(entry.get("quantity")))
            if column is None:
                continue
            address = str(entry["address"])
            wire = wires.get(address)
            element = wire.element if wire is not None else None
            key = element if element is not None else ("s", entry.get("s"))
            row = rows.setdefault(key, {"bpm": element or address, "s": entry.get("s")})
            if row["s"] is None:
                row["s"] = entry.get("s")
            row[column] = address
        values = await self._read(
            [row[c] for row in rows.values() for c in BPM_COLUMNS if c in row]
        )
        ordered = sorted(
            rows.values(), key=lambda row: (row["s"] is None, row["s"] or 0.0, row["bpm"])
        )

        def cell(row: Mapping[str, Any], column: str) -> float | None:
            address = row.get(column)
            if address is None:
                return None
            return _number(values[address], _curve(wires, address))

        columns: dict[str, list[Any]] = {
            "s": [row["s"] for row in ordered],
            "bpm": [row["bpm"] for row in ordered],
            **{column: [cell(row, column) for row in ordered] for column in BPM_COLUMNS},
        }
        return {"tables": {"bpms": {"columns": columns, "units": UNITS["bpms"]}}}

    async def close(self) -> None:
        """Disconnect the connector, and wait for any earlier one's disconnect."""
        connector, self._connector = self._connector, None
        if connector is not None:
            await self._disconnect(connector)
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)


def _curve(wires: Mapping[str, Wire], address: str) -> Any:
    wire = wires.get(address)
    return None if wire is None else wire.curve
