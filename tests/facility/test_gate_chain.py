"""The injector's gate chain, as the generator writes it and the simulator serves it.

The generator owns one ordered chain, GTL -> LN -> LTB -> BR -> BTS -> SR
injection, in the element table's beam order, and writes it as explicit
``gate`` seeds. A screen's paddle readback ``TRUE`` gates every BPM sum, every
transmission/charge proxy and every BPM ``STATUS:VALID`` after it in beam order,
and lights its own lamp; the gun's high voltage or heater on-status ``FALSE``
gates every one of those readings; any paddle in sets the "all paddles out"
count to 1. The booster's circulating beam is read by its monitors'
``STATUS:VALID`` and its DCCT current: the gun and every paddle up to the end
of the booster gate them, a screen anywhere in the ring stopping the beam for
all of them. A BPM's positions carry no gate, and the chain gates no storage
ring channel: the storage ring's only gates are its sector valves' closed
switches, which the peripherals generator writes, each reading closed while its
own open switch reads not open.

The committed ``behaviours.yaml`` holds exactly what the generators write. In the
nominal state of the built example facility no gate is active, and inserting
any one paddle gates what the chain says it gates.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from osprey_facility.sources import read_yaml
from tests.facility.conftest import BuiltProject

REPO_ROOT = Path(__file__).resolve().parents[2]
FACILITY_DEMO = REPO_ROOT / "scripts/facility_demo"
TREE = REPO_ROOT / "src/osprey/templates/facilities/example"
SEEDS = TREE / "simulation/behaviours.yaml"

GUN_HV = "GTL:GUN:EGUN:01:HV_ON:RB"
GUN_HEATER = "GTL:GUN:EGUN:01:HEATER_ON:RB"
PADDLE_COUNT = "BTS:DIAG:PADDLES:01:COUNT:INSERTED"

#: The roles of the readings the beam gates, and what each reads when gated.
BEAM_ROLES = ("bpm_sum", "ict_charge", "bpm_valid")

#: The booster's readings of its circulating beam, which no model serves: the
#: valid flag of each of its 20 monitors and its DCCT current.
BOOSTER_VALID = [f"BR:DIAG:BPM:{n:02d}:STATUS:VALID" for n in range(1, 21)]
BOOSTER_CURRENT = "BR:DIAG:DCCT:01:CURRENT:RB"
BOOSTER_READINGS = [*BOOSTER_VALID, BOOSTER_CURRENT]

#: The sections whose paddles stop the beam before or inside the booster.
BOOSTER_UPSTREAM = ("GTL:", "LN:", "LTB:", "BR:")


def _module(name: str) -> ModuleType:
    """Import a ``scripts/facility_demo`` module, which imports its siblings by bare name."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, FACILITY_DEMO / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # import-time required because the paddle parametrize below reads the loaded table, and decorators are evaluated at import; scripts/ is not a package, so the
    # module is registered for its dataclasses and its siblings are found on a
    # sys.path entry held only while it executes.
    sys.modules[name] = module
    added = str(FACILITY_DEMO) not in sys.path
    if added:
        sys.path.insert(0, str(FACILITY_DEMO))
    try:
        spec.loader.exec_module(module)
    finally:
        if added:
            sys.path.remove(str(FACILITY_DEMO))
    return module


@cache
def seeds() -> dict[str, dict[str, Any]]:
    """The committed seeds by address."""
    return dict(read_yaml(SEEDS.read_text(encoding="utf-8")))


@cache
def gated() -> dict[str, dict[str, Any]]:
    """The committed ``gate`` seeds by address."""
    return {address: seed["gate"] for address, seed in seeds().items() if "gate" in seed}


@cache
def rows() -> list[Any]:
    """The element table's rows, one per address, in beam order."""
    elements = _module("_elements")
    seen: dict[str, Any] = {}
    for row in elements.load_elements():
        seen.setdefault(row.demo_name, row)
    order = {section: i for i, section in enumerate(elements.SECTIONS)}
    return sorted(seen.values(), key=lambda row: order[row.section])


@cache
def valve_closed_switches() -> dict[str, dict[str, Any]]:
    """The ``gate`` seeds the peripherals generator writes: the sector valves' closed switches."""
    _devices, _channels, written = _module("_peripherals").emitted()
    return {address: seed["gate"] for address, seed in written.items() if "gate" in seed}


def by_role(*roles: str) -> list[str]:
    return [row.demo_name for row in rows() if row.role in roles]


def paddles() -> list[str]:
    return by_role("tv_paddle_rb")


def position(address: str) -> int:
    return [row.demo_name for row in rows()].index(address)


# --- the written chain -----------------------------------------------------------


def test_the_committed_gates_are_exactly_what_the_generator_writes():
    chain = _module("_injector").gates(TREE)
    assert not set(chain) & set(valve_closed_switches())
    assert gated() == {**chain, **valve_closed_switches()}


def test_gtl_tv1_gates_bpm2_sum_and_not_bpm1_sum():
    screen = "GTL:DIAG:TV:01:PADDLE:RB"

    assert gated()["GTL:DIAG:BPM:02:SUM:RB"]["inputs"][screen] == "TRUE"
    assert screen not in gated()["GTL:DIAG:BPM:01:SUM:RB"]["inputs"]


def test_only_the_sector_valves_closed_switches_and_no_bpm_position_carry_a_storage_ring_gate():
    positions = set(by_role("bpm_x", "bpm_y"))
    switches = [f"SR:VAC:VALVE:{n:02d}:POSITION:CLOSED" for n in range(1, 25)]

    assert positions
    assert sorted(a for a in gated() if a.startswith("SR:")) == switches
    for switch in switches:
        assert gated()[switch] == {
            "inputs": {switch.removesuffix("CLOSED") + "OPEN": "FALSE"},
            "gated": "TRUE",
        }
    assert not positions & set(gated())


def test_every_beam_reading_is_gated_by_the_gun_and_every_paddle_upstream_of_it():
    for address in by_role(*BEAM_ROLES):
        upstream = {p: "TRUE" for p in paddles() if position(p) < position(address)}
        expected = {GUN_HEATER: "FALSE", GUN_HV: "FALSE", **upstream}

        assert gated()[address]["inputs"] == expected, address


def test_the_booster_s_beam_readings_are_its_deck_s_monitors_and_its_dcct():
    text = (TREE / "records" / "channels.yaml").read_text(encoding="utf-8")
    served = {str(record["id"]) for record in read_yaml(text)}
    valid = sorted(a for a in served if a.startswith("BR:DIAG:BPM:") and a.endswith("VALID"))

    assert valid == BOOSTER_VALID
    assert BOOSTER_CURRENT in served
    assert list(_module("_injector").booster_beam_readings(TREE)) == BOOSTER_READINGS


def test_the_booster_s_beam_readings_are_gated_by_the_gun_and_every_paddle_up_to_its_end():
    upstream = [p for p in paddles() if p.startswith(BOOSTER_UPSTREAM)]
    expected = {GUN_HEATER: "FALSE", GUN_HV: "FALSE", **dict.fromkeys(upstream, "TRUE")}

    assert len(upstream) == 14
    assert sum(p.startswith("BR:") for p in upstream) == 5
    for address in BOOSTER_READINGS:
        assert gated()[address]["inputs"] == expected, address
    assert not {a for a in gated() if a.startswith("BR:DIAG:BPM:") and ":POSITION:" in a}
    assert "BR:DIAG:DCCT:01:STATUS:VALID" not in gated()


def test_a_gated_booster_reading_reads_as_a_gated_line_reading_does():
    assert 0.0 < gated()[BOOSTER_CURRENT]["gated"] <= 0.1
    for address in BOOSTER_VALID:
        assert gated()[address]["gated"] == "FALSE", address


def test_a_gated_beam_reading_drops_by_a_factor_and_never_to_zero():
    for address in by_role("bpm_sum", "ict_charge"):
        factor = gated()[address]["gated"]

        assert 0.0 < factor <= 0.1, address
    for address in by_role("bpm_valid"):
        assert gated()[address]["gated"] == "FALSE", address


def test_each_lamp_is_lit_by_its_own_paddle_alone():
    lamps = by_role("tv_lamp_rb")

    assert len(lamps) == len(paddles()) == 21
    for lamp in lamps:
        assert gated()[lamp] == {
            "inputs": {lamp.removesuffix("LAMP:RB") + "PADDLE:RB": "TRUE"},
            "gated": "TRUE",
        }


def test_any_paddle_sets_all_paddles_out_to_one():
    gate = gated()[PADDLE_COUNT]

    assert seeds()[PADDLE_COUNT]["start"] == 0
    assert gate == {"inputs": dict.fromkeys(sorted(paddles()), "TRUE"), "gated": 1}


def test_only_the_chain_and_the_valve_closed_switches_carry_gates():
    chain = set(by_role(*BEAM_ROLES, "tv_lamp_rb", "paddle_count")) | set(BOOSTER_READINGS)

    assert set(gated()) == chain | set(valve_closed_switches())


# --- the served chain ------------------------------------------------------------


class Served:
    """The composite the in-process simulator builds from the demo view."""

    def __init__(self, view: Path) -> None:
        from osprey_connectors.simulation.composite import Composite

        self.composite = Composite(view, model_log=False)
        self.seeds: dict[str, dict[str, Any]] = json.loads(
            (view / "behaviours.json").read_text(encoding="utf-8")
        )["behaviours"]

    def held(self, addresses: list[str]) -> dict[str, Any]:
        return self.composite.held(sorted(addresses))

    def nominal(self, address: str) -> Any:
        return self.seeds[address]["start"]


@pytest.fixture(scope="module")
def served(built_demo: BuiltProject) -> Served:
    pytest.importorskip("at")
    return Served(built_demo.build_dir / "data" / "simulator")


def _ungated(served: Served, held: dict[str, Any]) -> list[str]:
    """The addresses of ``held`` that do not read their seed nominal."""
    off = []
    for address, value in held.items():
        nominal = served.nominal(address)
        if isinstance(nominal, float):
            if value != pytest.approx(nominal):
                off.append(address)
        elif value != nominal:
            off.append(address)
    return off


def test_in_the_nominal_state_no_gate_is_active(served: Served):
    targets = sorted(gated())

    assert all("gate" in served.seeds[a] for a in targets)
    assert _ungated(served, served.held(targets)) == []


@pytest.mark.parametrize("paddle", paddles())
def test_any_paddle_in_sets_all_paddles_out_and_lights_its_lamp(served: Served, paddle: str):
    lamp = paddle.removesuffix("PADDLE:RB") + "LAMP:RB"
    setpoint = paddle.removesuffix("RB") + "SP"

    served.composite.set({setpoint: "TRUE"})
    try:
        held = served.held([PADDLE_COUNT, lamp])

        assert held[PADDLE_COUNT] == 1
        assert held[lamp] == "TRUE"
    finally:
        served.composite.set({setpoint: "FALSE"})
    assert _ungated(served, served.held(sorted(gated()))) == []


def test_gtl_tv1_in_drops_bpm2_sum_and_leaves_bpm1_sum(served: Served):
    bpm1, bpm2 = "GTL:DIAG:BPM:01:SUM:RB", "GTL:DIAG:BPM:02:SUM:RB"

    served.composite.set({"GTL:DIAG:TV:01:PADDLE:SP": "TRUE"})
    try:
        held = served.held([bpm1, bpm2])
    finally:
        served.composite.set({"GTL:DIAG:TV:01:PADDLE:SP": "FALSE"})

    assert held[bpm1] == pytest.approx(served.nominal(bpm1))
    assert 0.0 < held[bpm2] <= 0.1 * served.nominal(bpm2)


@pytest.mark.parametrize(
    "setpoint",
    ["GTL:DIAG:TV:01:PADDLE:SP", "LTB:DIAG:TV:03:PADDLE:SP", "BR:DIAG:TV:04:PADDLE:SP"],
)
def test_a_paddle_before_or_in_the_booster_stops_its_circulating_beam(
    served: Served, setpoint: str
):
    served.composite.set({setpoint: "TRUE"})
    try:
        held = served.held(BOOSTER_READINGS)
    finally:
        served.composite.set({setpoint: "FALSE"})

    assert all(held[address] == "FALSE" for address in BOOSTER_VALID)
    assert 0.0 < held[BOOSTER_CURRENT] <= 0.1 * served.nominal(BOOSTER_CURRENT)
    assert _ungated(served, served.held(BOOSTER_READINGS)) == []


def test_a_paddle_after_the_booster_leaves_its_circulating_beam(served: Served):
    served.composite.set({"BTS:DIAG:TV:01:PADDLE:SP": "TRUE"})
    try:
        held = served.held(BOOSTER_READINGS)
    finally:
        served.composite.set({"BTS:DIAG:TV:01:PADDLE:SP": "FALSE"})

    assert _ungated(served, held) == []
