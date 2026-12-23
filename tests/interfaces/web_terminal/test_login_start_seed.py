"""A login's start, answered by the web terminal that opens its record.

The terminal owns the login's control-context record while it runs. On the
first tick where it owns the record, it asks for the login's start (when the
login names one and has never been switched) with an ordinary switch request,
and its own request half answers that request through the switch gate every
other surface uses. So a start the gate allows moves the login there at a new
generation, and a start the gate refuses leaves it on the deployment default
with the refusal in ``last_switch``, where the chip and the agent read it.

A refused start is asked again only when the login's record is next opened,
by the next process that owns it: not on every tick.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from osprey.interfaces.web_terminal.control_context_owner import ControlContextOwnerTask
from osprey.mcp_server.control_system import target_eligibility as te
from osprey.mcp_server.control_system import target_state
from osprey_connectors import control_context
from osprey_connectors.control_context import ControlContext

_EPICS = {
    "probe_channel": "LIVE:PROBE",
    "gateways": {"read_only": {"address": "gw.example.org", "port": 5064}},
}
_VA = {
    "probe_channel": "VA:PROBE",
    "gateways": {"read_only": {"address": "localhost", "port": 5074, "use_name_server": True}},
}


def _config(baseline_type: str, start: str | None, *, ack: bool = False) -> dict[str, Any]:
    """A rendered login config on *baseline_type*, naming *start* as its start."""
    switch: dict[str, Any] = {}
    if start is not None:
        switch["start"] = start
    if ack:
        switch[te.ACK_LEAF] = "gw.example.org"
    return {
        "control_system": {
            "type": baseline_type,
            "connector": {"epics": dict(_EPICS), "virtual_accelerator": dict(_VA)},
            "target_switch": switch,
        },
        "archiver": {"type": "epics_archiver"},
    }


def _task(config: dict[str, Any]) -> ControlContextOwnerTask:
    task = ControlContextOwnerTask(SimpleNamespace(state=SimpleNamespace(broadcaster=None)))
    task._rendered_config = lambda: config  # type: ignore[method-assign]
    task._config_path = lambda: None  # type: ignore[method-assign]
    return task


def _read(root: Path) -> ControlContext | None:
    control_context.invalidate_cache()
    return control_context.read_record(path=control_context._record_path_under(root))


def _requests() -> list[Path]:
    return sorted(target_state.state_dir().glob(target_state.REQUEST_FILE_GLOB))


@pytest.fixture(autouse=True)
def _forget_the_parsed_record(monkeypatch):
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    control_context.invalidate_cache()
    yield
    control_context.invalidate_cache()


async def test_a_start_the_gate_allows_is_where_the_login_opens(control_context_root):
    await _task(_config("epics", "va")).tick_once()

    stored = _read(control_context_root)
    assert stored is not None
    assert (stored.target, stored.generation) == ("va", 1)
    assert stored.last_switch is not None
    assert stored.last_switch["status"] == control_context.SWITCH_APPLIED
    assert _requests() == []


async def test_a_refused_start_stays_on_the_default_and_says_why(control_context_root):
    """The live machine without the acknowledgment: the switch's own refusal."""
    await _task(_config("virtual_accelerator", "live")).tick_once()

    stored = _read(control_context_root)
    assert stored is not None
    assert (stored.target, stored.generation) == ("va", 0)
    assert stored.last_switch is not None
    assert stored.last_switch["status"] == control_context.SWITCH_REFUSED
    assert stored.last_switch["target"] == "live"
    assert stored.last_switch["reason"] == te.REASON_OPERATOR_ACK_MISSING


async def test_the_acknowledged_live_machine_is_a_start_like_any_switch(control_context_root):
    await _task(_config("virtual_accelerator", "live", ack=True)).tick_once()

    stored = _read(control_context_root)
    assert stored is not None
    assert (stored.target, stored.generation) == ("live", 1)


async def test_a_refused_start_is_asked_once_per_open(control_context_root):
    task = _task(_config("virtual_accelerator", "live"))
    await task.tick_once()
    first = _read(control_context_root)
    assert first is not None and first.last_switch is not None

    await task.tick_once()
    await task.tick_once()
    assert _read(control_context_root) == first, "the same open asks once"

    # The next process to open the record asks again.
    control_context.write_record(
        ControlContext(target="va", generation=0, owner=None, last_switch=first.last_switch),
        path=control_context._record_path_under(control_context_root),
    )
    await _task(_config("virtual_accelerator", "live")).tick_once()
    again = _read(control_context_root)
    assert again is not None and again.last_switch is not None
    assert again.last_switch["request_id"] != first.last_switch["request_id"]
    assert again.last_switch["status"] == control_context.SWITCH_REFUSED


async def test_a_login_that_was_switched_keeps_its_record(
    control_context_root, write_control_context
):
    write_control_context(control_context_root, target="live", generation=4, owned_by=None)

    await _task(_config("epics", "va")).tick_once()

    stored = _read(control_context_root)
    assert stored is not None
    assert (stored.target, stored.generation) == ("live", 4)
    assert stored.last_switch is None


async def test_a_read_only_run_refuses_the_start(control_context_root, monkeypatch):
    monkeypatch.setenv("OSPREY_EXECUTION_MODE", "readonly")

    await _task(_config("epics", "va")).tick_once()

    stored = _read(control_context_root)
    assert stored is not None
    assert (stored.target, stored.generation) == ("live", 0)
    assert stored.last_switch is not None
    assert stored.last_switch["reason"] == te.REASON_READONLY_RUN


async def test_a_login_without_a_start_files_nothing(control_context_root):
    await _task(_config("epics", None)).tick_once()

    stored = _read(control_context_root)
    assert stored is not None
    assert (stored.target, stored.generation, stored.last_switch) == ("live", 0, None)
