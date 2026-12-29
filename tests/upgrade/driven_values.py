"""What the simulator of a deployment drives: every wired channel and every scenario.

:func:`before` states it for the sources of a 2026.11 deployment, :func:`built`
for the simulator view a current build writes. Both answer in the same words, so
an upgrade kept the meaning of a file when the two are equal.

:func:`before` follows the code of the release ``v2026.11.1``: its simulator
view, its server rule, its channel selection, its engine's description of a
wiring record and its rule for two active scenarios. It takes nothing from the
upgrade entries. It reads the sources and builds nothing, because an edited
deployment may hold clashes no release builds. A source it has no rule for is an
error, never a silent gap.

A fact is one entry of the mapping both return:

* ``wired <address>``: the model, the direction, the element or slices, the
  engine block, the calibration, the weight of a setpoint, the setpoints it adds
  up with, and the further addresses that serve the same value. A record's
  addresses are all the same channel to a reader, so each has its own fact.
* ``<scenario>``: the scenario exists.
* ``<scenario>: error <model> <channel, element or lattice> <field>``: the
  value. A supply's sign counts with its factor and its offset, since the supply
  delivers their product.
* ``<scenario>: override <address>``: the value.
* ``<scenario>: fault <address>``: the fault words on the channel.
* ``<scenario>: still <address>``: the reading does not move.
* ``<scenario> with <scenario>``: the two are refused together.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Iterator, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

from osprey_connectors.simulation.state import scenario_targets, validate_composition
from osprey_facility.sources import read_yaml

Facts = dict[str, Any]
_Record = Mapping[str, Any]

#: What the simulator serves for a model besides its channels, as ``<code>:SIM:<model>:<signal>``.
#: The texture server serves no status.
_HEALTH_SIGNALS = ("HEARTBEAT", "UPTIME", "ENGINEER")
_STATUS_SIGNAL = "STATUS"
_TEXTURE = "texture"

#: The keys a person states in one wiring record of 2026.11.
_OLD_WIRING_KEYS = {"address", "also", "element", "slices", "engine", "calibration"}
#: The blocks of a 2026.11 scenario that drive no channel's value.
_OLD_NARRATIVE = {"description", "archiver", "logbook", "sessions", "start"}
_OLD_DRIVING = {"overrides", "faults", "channel_faults", "stopped_servers", "still"}
_OLD_MOTION = {"drivers", "couple", "noise"}


def differences(was: Facts, now: Facts) -> dict[str, tuple[Any, Any]]:
    """Each fact the two do not share, as ``(was, now)``; ``None`` where one lacks it."""
    return {
        key: (was.get(key), now.get(key))
        for key in sorted({*was, *now})
        if was.get(key) != now.get(key)
    }


# --- shared words --------------------------------------------------------------------


def _drives(record: _Record) -> Facts:
    """What a wiring record says of all its channels alike."""
    slices = record.get("slices")
    return {
        "element": record.get("element"),
        "slices": slices
        and [(piece["element"], piece.get("weight", 1.0), piece.get("curve")) for piece in slices],
        "engine": record.get("engine"),
    }


def _error_facts(name: str, model: str, target: str, fields: _Record, supply: bool) -> Facts:
    stated = {field: float(value) for field, value in fields.items()}
    if supply and "polarity" in stated:
        sign = stated.pop("polarity")
        stated["cal_factor"] = sign * stated.get("cal_factor", 1.0)
        if "cal_offset" in stated:
            stated["cal_offset"] *= sign
    return {f"{name}: error {model} {target} {field}": value for field, value in stated.items()}


def _first_element(record: _Record) -> str | None:
    slices = record.get("slices")
    return slices[0]["element"] if slices else record.get("element")


# --- the sources of 2026.11 ----------------------------------------------------------


def _rows(path: Path) -> list[dict[str, Any]]:
    return read_yaml(path.read_text(encoding="utf-8")) if path.exists() else []


class _Old:
    """The sources of a 2026.11 facility tree, joined as its build joined them."""

    def __init__(self, repo: Path) -> None:
        facility = repo / "data/facility"
        for layered in ("imported", "provenance/fixes.yaml"):
            if (facility / layered).exists():
                raise ValueError(f"{facility / layered}: this reader joins no layers or fixes")
        profile = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
        records = facility / "records"
        self.code: str = read_yaml((facility / "identity.yaml").read_text(encoding="utf-8"))["code"]
        self.channels = {row["id"]: row for row in _rows(records / "channels.yaml")}
        self.devices = {row["id"]: row for row in _rows(records / "devices.yaml")}
        self.groups = {row["id"]: row for row in _rows(records / "groups.yaml")}
        self.models = {row["name"]: row for row in _rows(facility / "models.yaml")}
        self.scenarios = {
            path.stem: read_yaml(path.read_text(encoding="utf-8")) or {}
            for path in sorted((facility / "scenarios").glob("*.yaml"))
        }
        #: Each wired address with its model and record.
        self.wired: dict[str, tuple[str, _Record]] = {}
        for model, row in self.models.items():
            for record in row.get("wiring") or ():
                if unknown := set(record) - _OLD_WIRING_KEYS:
                    raise ValueError(f"{model}: a wiring record states {sorted(unknown)}")
                for address in (record["address"], *record.get("also", ())):
                    if address in self.wired:
                        raise ValueError(f"{address} is wired twice")
                    self.wired[address] = (model, record)
        chosen = profile["config"].get("simulation.models")
        self.simulated = set(self.models if chosen is None else chosen) & {
            name for name, row in self.models.items() if row["engine"] != _TEXTURE
        }

    def served_with(self, address: str) -> tuple[str, ...]:
        """Every address that serves what ``address`` serves in the simulator."""
        model, record = self.wired.get(address, (None, {}))
        if model not in self.simulated:
            return (address,)
        return (record["address"], *record.get("also", ()))

    def direction(self, address: str) -> str:
        return "write" if self.channels[address].get("role") == "setpoint" else "read"

    def plane(self, address: str) -> str | None:
        """The plane the engine says a wired channel steers or reads."""
        _model, record = self.wired[address]
        engine = record["engine"]
        if "signal" in engine:
            return None
        attribute, index = engine.get("attribute"), engine.get("index")
        by_index = {0: "x", 1: "y"}.get(index)
        if self.direction(address) == "read" and (
            attribute is None or _first_element(record) is None
        ):
            return engine.get("axis") or by_index
        return by_index if attribute == "KickAngle" else None

    def models_of_devices(self) -> dict[str, str]:
        """Each device's model: the one that wires an element of it, else the stated one."""
        found = {name: row["model"] for name, row in self.devices.items() if "model" in row}
        for address, (model, record) in self.wired.items():
            own = (self.channels[address].get("on") or {}).get("device")
            for piece in record.get("slices") or [{}] * ("element" in record):
                if device := piece.get("device", own):
                    found[device] = model
        return found

    def is_float(self, address: str) -> bool:
        return self.channels[address].get("value_type", "float") == "float"

    # --- scenarios

    def stilled(self, still: str | list[Any]) -> set[str]:
        if still == "all":
            return {address for address in self.channels if self.is_float(address)}
        found: set[str] = set()
        for entry in still:
            found |= {entry} if isinstance(entry, str) else set(self._selected(entry))
        return {served for address in found for served in self.served_with(address)}

    def _selected(self, entry: _Record) -> Iterator[str]:
        if unknown := set(entry) - {"model", "group", "signal", "plane"}:
            raise ValueError(f"this reader does not select by {sorted(unknown)}")
        devices = self.models_of_devices()
        for address, channel in self.channels.items():
            device = (channel.get("on") or {}).get("device")
            wired_in = self.wired.get(address, (None,))[0]
            if (
                self.is_float(address)
                and ("model" not in entry or entry["model"] in (wired_in, devices.get(device)))
                and ("group" not in entry or device in self.groups[entry["group"]]["members"])
                and ("signal" not in entry or entry["signal"] == channel.get("signal"))
                and (
                    "plane" not in entry
                    or (
                        wired_in is not None
                        and entry.get("model", wired_in) == wired_in
                        and self.plane(address) == entry["plane"]
                    )
                )
            ):
                yield address

    def served_by(self, server: str) -> set[str]:
        """Every address one simulated server serves; none for a server that does not run."""
        name = server.removeprefix("sim-")
        if name not in {_TEXTURE, *self.simulated}:
            return set()
        owner = {
            address: model for address, (model, _) in self.wired.items() if model in self.simulated
        }
        signals = _HEALTH_SIGNALS if name == _TEXTURE else (_STATUS_SIGNAL, *_HEALTH_SIGNALS)
        return {address for address in self.channels if owner.get(address, _TEXTURE) == name} | {
            f"{self.code}:SIM:{name}:{signal}" for signal in signals
        }

    def scenario_facts(self, name: str) -> Facts:
        stated = self.scenarios[name]
        if unknown := set(stated) - _OLD_NARRATIVE - _OLD_DRIVING - _OLD_MOTION:
            raise ValueError(f"{name}: this reader does not know {sorted(unknown)}")
        facts: Facts = {name: True}
        for address, value in (stated.get("overrides") or {}).items():
            facts |= {f"{name}: override {served}": value for served in self.served_with(address)}
        for model, targets in (stated.get("faults") or {}).items():
            if model in self.simulated:
                for target, value in targets.items():
                    facts |= self._fault(name, model, target, value)
        words: dict[str, set[str]] = {}
        for address, word in (stated.get("channel_faults") or {}).items():
            for served in self.served_with(address):
                words.setdefault(served, set()).add(word)
        for server in stated.get("stopped_servers") or ():
            for address in self.served_by(server):
                words.setdefault(address, set()).add("unreachable")
        facts |= {f"{name}: fault {address}": sorted(said) for address, said in words.items()}
        facts |= {
            f"{name}: still {address}": True for address in self.stilled(stated.get("still") or [])
        }
        return facts

    def _fault(self, name: str, model: str, target: str, value: Any) -> Facts:
        """One entry of ``faults``: the fields of a target, or one value under a name."""
        if not isinstance(value, Mapping):
            if target in self.channels:
                if self.direction(target) != "write":
                    raise ValueError(f"{name}: a value on the reading {target} had no effect")
                return {f"{name}: override {served}": value for served in self.served_with(target)}
            target, field = target.rsplit("/", 1)
            value = {field: value}
        if target not in self.channels:
            return _error_facts(name, model, target, value, supply=False)
        facts: Facts = {}
        fields = dict(value)
        supply = self.direction(target) == "write"
        if not supply and "roll" in fields:
            # A monitor rolls as one body, so its element carries the roll.
            element = _first_element(self.wired[target][1])
            facts |= _error_facts(name, model, str(element), {"roll": fields.pop("roll")}, False)
        for served in self.served_with(target):
            facts |= _error_facts(name, model, served, fields, supply)
        return facts

    def touches(self, name: str) -> tuple[set[str], set[str], set[str]]:
        """What a scenario writes, sets in motion and stills, as two active ones are compared."""
        stated = self.scenarios[name]
        moved = {*(stated.get("couple") or {}), *(stated.get("noise") or {})}
        written = {
            *moved,
            *(stated.get("overrides") or {}),
            *(stated.get("channel_faults") or {}),
            *(target for targets in (stated.get("faults") or {}).values() for target in targets),
        }

        def own(names: Iterable[str]) -> set[str]:
            return {self.served_with(name)[0] for name in names}

        return own(written), own(moved), own(self.stilled(stated.get("still") or []))


def before(repo: Path) -> Facts:
    """What the simulator of the 2026.11 deployment at ``repo`` drives, from its sources."""
    old = _Old(repo)
    facts: Facts = {}
    for address, (model, record) in old.wired.items():
        direction = old.direction(address)
        named = (record["address"], *record.get("also", ()))
        facts[f"wired {address}"] = {
            "model": model,
            "direction": direction,
            **_drives(record),
            "calibration": record.get("calibration"),
            # A setpoint sets its quantity alone; no record names a second one.
            "weight": 1.0 if direction == "write" else None,
            "adds up with": [],
            "same as": sorted({*named} - {address}),
        }
    old.scenarios.setdefault("still", {"still": "all"})
    touched = {name: old.touches(name) for name in old.scenarios}
    for name in old.scenarios:
        facts |= old.scenario_facts(name)
    for first, second in combinations(sorted(touched), 2):
        writes, moves, stills = touched[first]
        other_writes, other_moves, other_stills = touched[second]
        if writes & other_writes or moves & other_stills or stills & other_moves:
            facts[f"{first} with {second}"] = "refused"
    return facts


# --- the build of a current tree -----------------------------------------------------


def _document(repo: Path, name: str) -> dict[str, Any]:
    return json.loads((repo / "build/data/simulator" / name).read_text(encoding="utf-8"))


def built(repo: Path) -> Facts:
    """What the simulator view of the built deployment at ``repo`` drives."""
    facts: Facts = {}
    #: Every address that serves what the key serves, for the models the build simulates.
    served_with: dict[str, Collection[str]] = {}
    setpoints: set[str] = set()
    for model in _document(repo, "variables.json")["models"]:
        for record in model["wiring"]:
            inputs = record.get("inputs", [])
            for entry in (*inputs, *record.get("reads", [])):
                is_input = any(entry is one for one in inputs)
                named = (entry["address"], *entry.get("also", ()))
                for address in named:
                    if f"wired {address}" in facts:
                        raise ValueError(f"{address} is wired twice")
                    facts[f"wired {address}"] = {
                        "model": model["name"],
                        "direction": "write" if is_input else "read",
                        **_drives(record),
                        "calibration": entry.get("calibration", record.get("calibration")),
                        "weight": entry.get("weight", 1.0) if is_input else None,
                        "adds up with": sorted(
                            one["address"] for one in inputs if is_input and one is not entry
                        ),
                        "same as": sorted({*named} - {address}),
                    }
                    if is_input:
                        setpoints.add(address)
                    if model["simulated"]:
                        served_with[address] = named

    scenarios = {entry["name"]: entry for entry in _document(repo, "scenarios.json")["scenarios"]}
    for name, stated in scenarios.items():
        facts[name] = True
        for block, word in (("overrides", "override"), ("channel_faults", "fault")):
            for address, value in stated.get(block, {}).items():
                for served in served_with.get(address, (address,)):
                    facts[f"{name}: {word} {served}"] = [value] if word == "fault" else value
        for address in stated.get("still", ()):
            for served in served_with.get(address, (address,)):
                facts[f"{name}: still {served}"] = True
        for model, errors in stated.get("errors", {}).items():
            if "inactive" in errors:
                continue
            for target, fields in errors["targets"].items():
                for served in served_with.get(target, (target,)):
                    facts |= _error_facts(name, model, served, fields, served in setpoints)
    touched = {name: scenario_targets(entry) for name, entry in scenarios.items()}
    for first, second in combinations(sorted(touched), 2):
        if validate_composition(touched, [first, second]):
            facts[f"{first} with {second}"] = "refused"
    return facts
