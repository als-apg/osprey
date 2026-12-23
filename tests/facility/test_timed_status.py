"""A status's seed states ``responds``: after each write to its command it reads a value for a time.

A status channel's seed ``responds: {to, for_s, value}`` names the command
``to`` whose every write makes the simulated status read ``value`` for
``for_s`` seconds, then its ``idle`` again. A clean build carries the
statement, defaulting ``value`` on a two-label status, and the simulator view
writes it in the shape the simulator reads. Each stop the build makes on a
broken statement is a case of ``test_build_stops.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.view import BEHAVIOURS_FILE, SimulatorView
from osprey_facility.build import build_facility
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._pyaml_trees import built_document, measured_tree
from tests.facility._synthetic_trees import plain_tree, write_tree
from tests.facility.served_tree import served_tree
from tests.facility.test_command_completion import _marking

#: A command on the plain tree's quadrupole, and the status it pairs with.
COMMAND = "Q1:ON"
STATUS = "Q1:STATE"
SWITCH = {"value_type": "bool", "options": ["OFF", "ON"]}
#: An enum status of three labels.
THREE = {"value_type": "enum", "options": ["IDLE", "RAMPING", "FAULT"]}
#: The seconds the status reads its act in the trees here.
FOR_S = 0.5


def _tree(**changes: dict[str, Any]) -> dict[str, Any]:
    """The plain tree with a bounded command and its responding status; ``changes`` edit by address.

    A slot changed to ``None`` is dropped.
    """
    tree = plain_tree()
    channels = [
        {
            "id": COMMAND,
            "role": "setpoint",
            "signal": "power_on_command",
            "timeout_s": 5.0,
            "on": {"device": "SR/Q1"},
            **SWITCH,
        },
        {
            "id": STATUS,
            "signal": "power_on_status",
            "idle": "OFF",
            "simulation": {"responds": {"to": COMMAND, "for_s": FOR_S}},
            "on": {"device": "SR/Q1"},
            **SWITCH,
        },
    ]
    for channel in channels:
        channel.update(changes.get(channel["id"], {}))
        for key in [key for key, value in channel.items() if value is None]:
            del channel[key]
    tree["records/channels.yaml"] += channels
    return tree


def _responds(**slots: Any) -> dict[str, Any]:
    """The status's seed, ``responds`` to the command with ``slots`` changed; ``None`` drops one."""
    responds = {"to": COMMAND, "for_s": FOR_S, **slots}
    return {"responds": {key: value for key, value in responds.items() if value is not None}}


def _build(tmp_path: Path, tree: dict[str, Any]) -> dict[str, Any]:
    return build_facility(
        write_tree(tmp_path / "facility", tree), project_name="demo", extra_checks=FRAMEWORK_CHECKS
    )


def _seed(document: dict[str, Any], address: str = STATUS) -> dict[str, Any]:
    (channel,) = [c for c in document["channels"] if c["id"] == address]
    return channel["simulation"]


# --- clean builds ----------------------------------------------------------------


def test_a_status_states_responds_to_its_command(tmp_path: Path) -> None:
    (status,) = [c for c in _build(tmp_path, _tree())["channels"] if c["id"] == STATUS]

    assert status["simulation"] == {"responds": {"to": COMMAND, "for_s": FOR_S, "value": "ON"}}
    assert "simulation.responds.value" in status["provenance"]["defaults"]


def test_a_stated_value_is_no_default(tmp_path: Path) -> None:
    tree = _tree(
        **{
            COMMAND: THREE,
            STATUS: {**THREE, "idle": "IDLE", "simulation": _responds(value="RAMPING")},
        }
    )
    (status,) = [c for c in _build(tmp_path, tree)["channels"] if c["id"] == STATUS]

    assert status["simulation"]["responds"]["value"] == "RAMPING"
    assert "simulation.responds.value" not in status["provenance"]["defaults"]


def test_a_three_label_status_states_its_value(tmp_path: Path) -> None:
    tree = _tree(
        **{
            COMMAND: THREE,
            STATUS: {**THREE, "idle": "IDLE", "simulation": _responds(value="RAMPING")},
        }
    )

    assert _seed(_build(tmp_path, tree))["responds"]["value"] == "RAMPING"


def test_an_int_status_states_its_value(tmp_path: Path) -> None:
    status = {"value_type": "int", "options": None, "idle": 0, "simulation": _responds(value=1)}

    assert _seed(_build(tmp_path, _tree(**{STATUS: status})))["responds"]["value"] == 1


def test_a_string_status_states_its_value(tmp_path: Path) -> None:
    status = {
        "value_type": "string",
        "options": None,
        "idle": "READY",
        "simulation": _responds(value="BUSY"),
    }

    assert _seed(_build(tmp_path, _tree(**{STATUS: status})))["responds"]["value"] == "BUSY"


def test_a_status_responds_to_a_command_a_model_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _marking(monkeypatch, "QD:SP")
    tree = measured_tree()
    (qd,) = [c for c in tree["records/channels.yaml"] if c["id"] == "QD:SP"]
    qd.update(pair="QD:BUSY", timeout_s=2.0)
    responds = {"to": "QD:SP", "for_s": FOR_S, "value": 1}
    tree["records/channels.yaml"].append(
        {
            "id": "QD:BUSY",
            "value_type": "int",
            "idle": 0,
            "simulation": {"responds": responds},
            "on": {"device": "SR/QD"},
        }
    )

    assert _seed(built_document(tmp_path, tree)[0], "QD:BUSY") == {"responds": responds}


def test_a_gated_status_may_respond(tmp_path: Path) -> None:
    gate = {"inputs": {COMMAND: "ON"}, "gated": "OFF"}
    tree = _tree(**{STATUS: {"simulation": {**_responds(), "gate": gate}}})

    assert _seed(_build(tmp_path, tree))["gate"] == gate


def test_follows_none_beside_responds_builds(tmp_path: Path) -> None:
    tree = _tree(**{STATUS: {"simulation": {**_responds(), "follows": "none"}}})

    assert _seed(_build(tmp_path, tree))["follows"] == "none"


# --- the view the simulator serves ---------------------------------------------------

#: The served tree's bool command and its status, which reads ``ON`` for ``SERVED_FOR_S``.
SWITCH_COMMAND, SWITCH_STATUS = "C:CMD", "C:STS"
#: The served tree's enum command and its status of three labels, which states its value.
MODE_COMMAND, MODE_STATUS = "M:CMD", "M:STS"
SERVED_FOR_S = 0.3


def _served(root: Path) -> Path:
    """A served tree of two commands, each with a responding status."""
    return served_tree(
        root,
        {SWITCH_COMMAND: SWITCH_STATUS, MODE_COMMAND: MODE_STATUS},
        channels={
            SWITCH_COMMAND: {"signal": "power_on_command", "timeout_s": 2.0, **SWITCH},
            SWITCH_STATUS: {
                "idle": "OFF",
                "simulation": {"responds": {"to": SWITCH_COMMAND, "for_s": SERVED_FOR_S}},
                **SWITCH,
            },
            MODE_COMMAND: {"signal": "reset_command", "timeout_s": 2.0, **THREE},
            MODE_STATUS: {
                "idle": "IDLE",
                "simulation": {
                    "responds": {"to": MODE_COMMAND, "for_s": SERVED_FOR_S, "value": "RAMPING"}
                },
                **THREE,
            },
        },
    )


def test_the_released_reader_opens_a_responding_view(tmp_path: Path) -> None:
    """Each responding seed reads its ``idle`` as its nominal and carries its act's value.

    A two-label status acts with its other label; a stated value is written as stated.
    """
    seeds = SimulatorView(_served(tmp_path)).document(BEHAVIOURS_FILE)["behaviours"]

    assert seeds[SWITCH_STATUS] == {
        "start": "OFF",
        "responds": {"to": SWITCH_COMMAND, "for_s": SERVED_FOR_S, "value": "ON"},
    }
    assert seeds[MODE_STATUS] == {
        "start": "IDLE",
        "responds": {"to": MODE_COMMAND, "for_s": SERVED_FOR_S, "value": "RAMPING"},
    }
