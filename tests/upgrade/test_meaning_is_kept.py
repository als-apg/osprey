"""An upgraded deployment drives in the simulator what its 2026.11 form drove.

:mod:`tests.upgrade.driven_values` states what the old sources drive and what
the upgraded and built tree drives. The two must be equal but for what each
deployment here lists by name: the accepted exceptions of a rewrite, and what a
person's answer to a guided entry changed. A listed exception that no longer
applies fails as well.

The bundled example has few spellings to rewrite, so two more deployments state
the ones it lacks: :func:`_lay_each_rewrite` and :func:`_lay_an_idle_model`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from osprey_facility.sources import read_yaml
from tests.cli._lifecycle_build import invoke_build
from tests.upgrade.driven_values import Facts, before, built, differences
from tests.upgrade.hand_edited_2026_11 import (
    ANSWERS,
    SHUNT,
    TRIM_SUPPLY,
    TURN_SUM,
    _swap,
    lay,
)
from tests.upgrade.test_upgrade_from_2026_11 import UNEDITED, _unpack, _upgrade_to_current

pytestmark = [pytest.mark.slow]

DEMO = "demo-2026.11.1"

#: What an exception makes of the old facts: the new value of each fact it
#: changes, ``None`` for one that is gone.
Changes = Mapping[str, Any]


def _server_answers(scenario: str, model: str) -> Changes:
    """A stopped server's own status and health addresses, which no scenario can name."""
    signals = ("STATUS", "HEARTBEAT", "UPTIME", "ENGINEER")
    return {f"{scenario}: fault ca:SIM:{model}:{signal}": None for signal in signals}


def _texture_answers(scenario: str) -> Changes:
    """The same of the server ``sim-texture``, which serves no status."""
    own = _server_answers(scenario, "texture")
    return {key: gone for key, gone in own.items() if not key.endswith(":STATUS")}


def _refused(*pairs: str) -> Changes:
    return dict.fromkeys(pairs, "refused")


# --- the deployments -----------------------------------------------------------------


def _nothing(_repo: Path) -> None:
    """The deployment as ``osprey init`` wrote it."""


def _add_scenarios(repo: Path, scenarios: Mapping[str, str]) -> None:
    for name, text in scenarios.items():
        path = repo / f"data/facility/scenarios/{name}.yaml"
        path.write_text(f"description: {name}.\n{text}", encoding="utf-8")


def _probe_a_channel_left_alone(repo: Path) -> None:
    """The build refuses a scenario that silences the channel the target switch probes."""
    timeout = "  control_system.connector.virtual_accelerator.timeout_s: 5.0\n"
    _swap(
        repo / "profile.yml",
        timeout,
        f"{timeout}  control_system.connector.virtual_accelerator.probe_channel:"
        " LTB:DIAG:BPM:01:POSITION:X\n",
    )


#: A bare value under ``faults`` is a start value; it joins the overrides the file has.
_START_VALUE = """\
overrides:
  LINE:MAG:VCM:01:CURRENT:SP: 0.5
faults:
  LINE:
    LINE:MAG:HCM:01:CURRENT:SP: 1.5
"""


def _lay_each_rewrite(repo: Path) -> None:
    """Give the example the scenario and wiring spellings it lacks, each decided by its files."""
    _add_scenarios(
        repo,
        {
            "start-value": _START_VALUE,
            "wrong-sign": (
                "faults:\n"
                "  SR:\n"
                "    SR:MAG:VCM:05:CURRENT:SP: {cal_factor: -0.8}\n"
                "    SR:MAG:VCM:06:CURRENT:SP: {cal_factor: 1.2, cal_offset: 0.1}\n"
            ),
            "tilted-monitor": (
                "faults:\n  SR:\n    SR:DIAG:BPM:05:POSITION:X: {roll: 0.01, offset: 0.2}\n"
            ),
            "shifted-magnets": (
                "faults:\n"
                "  SR:\n"
                "    QF01: {dx: 0.0002}\n"
                "    QF02/dB2: 0.01\n"
                "    lattice/circumference_error: 0.0001\n"
            ),
            "texture-server-stopped": (
                "stopped_servers: [sim-texture]\n"
                "channel_faults:\n  SR:MAG:HCM:03:CURRENT:SP: stuck\n"
            ),
            "frozen-copy": "channel_faults:\n  SR:MAG:HCM:07:CURRENT:RACK: frozen\n",
            "calm": (
                "still:\n"
                "  - {model: BTS}\n"
                "  - {model: SR, signal: position_x_readback}\n"
                "  - {model: LTB, group: LTB/BPM}\n"
                "  - BR:DIAG:BPM:01:POSITION:X\n"
            ),
        },
    )
    _probe_a_channel_left_alone(repo)
    models = repo / "data/facility/models.yaml"
    # One supply feeds two quadrupoles; the second one's own supply is on no model.
    for side in ("RB", "SP"):
        _swap(
            models,
            f"  - address: SR:MAG:QF:03:CURRENT:{side}\n    element: QF03\n",
            f"  - address: SR:MAG:QF:03:CURRENT:{side}\n"
            "    slices:\n"
            "      - {element: QF03}\n"
            "      - {element: QF05, weight: 0.5}\n",
        )
        text, count = re.subn(
            rf"  - address: SR:MAG:QF:05:CURRENT:{side}\n(?:    .*\n)+",
            "",
            models.read_text(encoding="utf-8"),
        )
        assert count == 1
        models.write_text(text, encoding="utf-8")
    # One reading served under two addresses.
    own = "SR:MAG:HCM:07:CURRENT:RB\n"
    _swap(
        models, f"  - address: {own}", f"  - address: {own}    also: [SR:MAG:HCM:07:CURRENT:RACK]\n"
    )
    _swap(
        repo / "data/facility/records/channels.yaml",
        f"- id: {own}",
        f"- id: SR:MAG:HCM:07:CURRENT:RACK\n  'on':\n    device: SR/HCM07\n- id: {own}",
    )


def _lay_an_idle_model(repo: Path) -> None:
    """Leave the model ``LINE`` out of the simulator, with three scenarios that reach for it."""
    _add_scenarios(
        repo,
        {
            "start-value": _START_VALUE,
            "texture-server-stopped": "stopped_servers: [sim-texture]\n",
        },
    )
    _probe_a_channel_left_alone(repo)
    _swap(
        repo / "profile.yml",
        "\n  simulation.models:\n",
        "\n  simulation.models: [BTS, LTB, SR]\n",
    )


@dataclass(frozen=True)
class _Deployment:
    """One 2026.11 deployment, the answers its guided stops get, and what may differ.

    ``exceptions`` takes the old facts and every channel of the facility.
    """

    snapshot: str
    lay: Callable[[Path], None]
    exceptions: Callable[[Facts, list[str]], dict[str, Changes]]
    answers: Mapping[str, Callable[[Path], None]] = field(default_factory=lambda: UNEDITED[DEMO])


def _demo(_was: Facts, _channels: list[str]) -> dict[str, Changes]:
    return {"a stopped server's own addresses": _server_answers("line-server-stopped", "LINE")}


def _hand_edited(was: Facts, channels: list[str]) -> dict[str, Changes]:
    main = "SR:MAG:QF:01:CURRENT:SP"
    place = {f"line-server-stopped: fault {one}" for one in channels if one.startswith("BTS:")}
    return {
        "a stopped server's own addresses": _server_answers("line-server-stopped", "BTS"),
        "the answer to 011-channel-faults-by-word-by-hand": {
            "corrector-jammed: fault SR:MAG:HCM:02:CURRENT:SP": ["stuck"]
        },
        "the answer to 012-scenario-errors-by-location": {
            "pump-trip: override SR:VAC:ION-PUMP:01:VOLTAGE:SP": None
        },
        # The place holds more channels than the server served, and the word `stuck` goes.
        "the answer to 014-stopped-servers": {
            key: ["unreachable"] for key in place if was.get(key) != ["unreachable"]
        },
        "the answer to 018-wiring-per-quantity-by-hand": {
            f"wired {one}": {**was[f"wired {one}"], "adds up with": [other]}
            for one, other in ((main, TRIM_SUPPLY), (TRIM_SUPPLY, main))
        },
        "a calibration of a turn-by-turn signal, which the simulator never used": {
            f"wired {TURN_SUM}": {**was[f"wired {TURN_SUM}"], "calibration": None}
        },
        "the answer to 022-readback-weights": {
            f"wired {SHUNT}": {**was[f"wired {SHUNT}"], "slices": [("QF02", 1.0, None)]}
        },
    }


def _each_rewrite(_was: Facts, _channels: list[str]) -> dict[str, Changes]:
    return {
        "a stopped server's own addresses": {
            **_server_answers("line-server-stopped", "LINE"),
            **_texture_answers("texture-server-stopped"),
        },
        "two scenarios refused together": _refused(
            "line-server-stopped with start-value",
            "rf-thermal with texture-server-stopped",
            "rf-thermal-live with texture-server-stopped",
        ),
    }


def _idle_model(was: Facts, _channels: list[str]) -> dict[str, Changes]:
    """The steps rewrite as if every model is simulated, so the idle one's scenarios take effect."""
    line = [
        key.removeprefix("wired ")
        for key, drives in was.items()
        if key.startswith("wired ") and drives["model"] == "LINE"
    ]
    return {
        "a stopped server of a model that is not simulated": {
            f"line-server-stopped: fault {address}": ["unreachable"] for address in line
        },
        "a start value of a model that is not simulated": {
            "start-value: override LINE:MAG:HCM:01:CURRENT:SP": 1.5
        },
        # `sim-texture` served every channel no simulated model drives; the list the step
        # writes in its place holds only those no model of the facility drives.
        "a stopped texture server held the channels of a model that is not simulated": {
            f"texture-server-stopped: fault {address}": None for address in line
        },
        "a stopped server's own addresses": _texture_answers("texture-server-stopped"),
        "two scenarios refused together": _refused(
            "line-server-stopped with start-value",
            "rf-thermal with texture-server-stopped",
            "rf-thermal-live with texture-server-stopped",
        ),
    }


DEPLOYMENTS = {
    "demo": _Deployment(DEMO, _nothing, _demo),
    "hand-edited": _Deployment("demo-2026.11.0", lay, _hand_edited, ANSWERS),
    "each-rewrite": _Deployment(DEMO, _lay_each_rewrite, _each_rewrite),
    "idle-model": _Deployment(DEMO, _lay_an_idle_model, _idle_model),
}


# --- the comparison ------------------------------------------------------------------


def _upgraded(deployment: _Deployment, tmp_path: Path) -> tuple[Path, Facts]:
    """The deployment upgraded to current, and what it drove before."""
    repo = _unpack(deployment.snapshot, tmp_path)
    deployment.lay(repo)
    was = before(repo)
    _upgrade_to_current(repo, deployment.answers)
    return repo, was


def _built(repo: Path) -> Facts:
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return built(repo)


def _expected(deployment: _Deployment, repo: Path, was: Facts) -> Facts:
    """The old facts with every listed exception applied, each of which must change them."""
    rows = read_yaml((repo / "facility/records/channels.yaml").read_text(encoding="utf-8"))
    expected = dict(was)
    for name, changes in deployment.exceptions(was, [row["id"] for row in rows]).items():
        assert changes, f"{name}: the exception changes nothing"
        for key, value in changes.items():
            assert expected.get(key) != value, f"{name}: {key} already says {value}"
        expected |= changes
    return {key: value for key, value in expected.items() if value is not None}


@pytest.mark.parametrize("name", DEPLOYMENTS)
def test_the_upgraded_deployment_drives_what_the_old_one_drove(name: str, tmp_path: Path) -> None:
    deployment = DEPLOYMENTS[name]
    repo, was = _upgraded(deployment, tmp_path)
    assert differences(_expected(deployment, repo, was), _built(repo)) == {}


def test_a_swapped_value_is_seen(tmp_path: Path) -> None:
    """The same comparison names the one scenario value and the one wiring value changed."""
    deployment = DEPLOYMENTS["demo"]
    repo, was = _upgraded(deployment, tmp_path)
    simulation = repo / "facility/simulation"
    _swap(simulation / "scenarios/orm-dual-fault.yaml", "cal_factor: 0.5\n", "cal_factor: 0.6\n")
    _swap(simulation / "models.yaml", "gain: -0.0013707291601612647\n", "gain: -0.0014\n")

    seen = differences(_expected(deployment, repo, was), _built(repo))

    assert seen.pop("orm-dual-fault: error SR SR:MAG:HCM:01:CURRENT:SP cal_factor") == (0.5, 0.6)
    assert set(seen) == {f"wired SR:MAG:QD:13:CURRENT:{side}" for side in ("RB", "SP")}
    for old, new in seen.values():
        assert old["calibration"]["curve"]["linear"]["gain"] == -0.0013707291601612647
        assert new["calibration"]["curve"]["linear"]["gain"] == -0.0014
