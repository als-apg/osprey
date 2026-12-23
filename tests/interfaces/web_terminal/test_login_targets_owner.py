"""The web terminal's owner task for a login that lists its own targets.

The deployment's default is the simulator and the login may be on the real
machine only (``targets: [live]``, ``start: live``). Without the operator's
acknowledgment the switch gate refuses that start, so the login opens on no
control target and the owner keeps asking for the start every
``REASK_INTERVAL_S``. Each test drives :meth:`ControlContextOwnerTask.tick_once`
against a real record file; the ordinary start path is pinned in
``test_login_start_seed.py``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from osprey.interfaces.web_terminal.control_context_owner import (
    ControlContextOwnerTask,
    _Answerable,
)
from osprey.mcp_server.control_system import login_start, target_state
from osprey.mcp_server.control_system import target_eligibility as te
from osprey_connectors import control_context
from osprey_connectors.control_context import ControlContext

_CONNECTORS = {
    "epics": {
        "probe_channel": "LIVE:PROBE",
        "gateways": {"read_only": {"address": "gw.example.org", "port": 5064}},
    },
    "virtual_accelerator": {
        "probe_channel": "VA:PROBE",
        "gateways": {"read_only": {"address": "localhost", "port": 5074, "use_name_server": True}},
    },
}


def _config(*, keyed: bool = True) -> dict[str, Any]:
    """The simulator as the default; with *keyed*, a login that may be on the real machine only."""
    section: dict[str, Any] = {"type": "virtual_accelerator", "connector": dict(_CONNECTORS)}
    if keyed:
        section["target_switch"] = {"targets": ["live"], "start": "live"}
    return {"control_system": section, "archiver": {"type": "epics_archiver"}}


class _Render:
    """The terminal's render, which a test changes under the running task."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def __call__(self) -> dict[str, Any]:
        return self.config


def _task(render: _Render) -> ControlContextOwnerTask:
    task = ControlContextOwnerTask(SimpleNamespace(state=SimpleNamespace(broadcaster=None)))
    task._rendered_config = render  # type: ignore[method-assign]
    task._config_path = lambda: None  # type: ignore[method-assign]
    return task


def _path(root: Path) -> Path:
    return control_context.record_path_under(root)


def _read(root: Path) -> ControlContext:
    control_context.invalidate_cache()
    record = control_context.read_record(path=_path(root))
    assert record is not None
    return record


def _requests() -> list[Path]:
    return sorted(target_state.state_dir().glob(target_state.REQUEST_FILE_GLOB))


def _due(task: ControlContextOwnerTask) -> None:
    """Make the start due again, as ``REASK_INTERVAL_S`` passing would."""
    assert task._start_asked_at is not None
    task._start_asked_at -= login_start.REASK_INTERVAL_S + 1


@pytest.fixture(autouse=True)
def _forget_the_parsed_record(monkeypatch):
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    control_context.invalidate_cache()
    yield
    control_context.invalidate_cache()


# -- the claim ---------------------------------------------------------------------


async def test_the_claim_opens_the_login_on_no_target_with_the_start_s_refusal(
    control_context_root,
):
    await _task(_Render(_config())).tick_once()

    stored = _read(control_context_root)
    assert stored.target is None
    assert stored.no_target == control_context.NoTarget(targets=("live",), start="live")
    assert stored.last_switch is not None
    assert stored.last_switch["target"] == "live"
    assert stored.last_switch["reason"] == te.REASON_OPERATOR_ACK_MISSING
    assert _requests() == []


# -- the start asked again ---------------------------------------------------------


async def test_a_refused_start_is_asked_again_once_the_interval_has_passed(control_context_root):
    task = _task(_Render(_config()))
    await task.tick_once()
    first = _read(control_context_root).last_switch
    assert first is not None

    await task.tick_once()
    assert _read(control_context_root).last_switch == first, "not again before the interval"

    _due(task)
    await task.tick_once()

    again = _read(control_context_root).last_switch
    assert again is not None
    assert again["request_id"] != first["request_id"]
    assert (again["target"], again["status"]) == ("live", control_context.SWITCH_REFUSED)


async def test_a_start_asked_again_does_not_replace_a_person_s_own_refusal(control_context_root):
    task = _task(_Render(_config()))
    await task.tick_once()
    stored = _read(control_context_root)
    persons = {
        "request_id": "theirs",
        "target": "va",
        "status": control_context.SWITCH_REFUSED,
        "reason": login_start.REASON_NOT_LOGIN_TARGET,
        "detail": "va is not one of this login's targets.",
        "requested_by": "operator",
    }
    control_context.write_record(
        replace(stored, last_switch=persons), path=_path(control_context_root)
    )

    _due(task)
    await task.tick_once()

    assert _read(control_context_root).last_switch == persons
    assert _requests() == [], "the start's request is answered and removed"


async def test_a_start_asked_again_that_lands_moves_the_login(control_context_root):
    render = _Render(_config())
    task = _task(render)
    await task.tick_once()
    assert _read(control_context_root).target is None

    render.config = _config()
    render.config["control_system"]["target_switch"][te.ACK_LEAF] = "gw.example.org"
    _due(task)
    await task.tick_once()

    stored = _read(control_context_root)
    assert stored.target == "live"
    assert stored.no_target is None
    assert stored.last_switch is not None
    assert stored.last_switch["status"] == control_context.SWITCH_APPLIED


# -- a render that changes under the owner -----------------------------------------


async def test_a_key_added_under_the_owner_leaves_the_login_on_no_target(control_context_root):
    render = _Render(_config(keyed=False))
    task = _task(render)
    await task.tick_once()
    before = _read(control_context_root)
    assert (before.target, before.no_target) == ("va", None)

    render.config = _config()
    await task.tick_once()

    stored = _read(control_context_root)
    assert stored.target is None
    assert stored.no_target == control_context.NoTarget(targets=("live",), start="live")
    assert stored.generation == before.generation + 1, "leaving a target is a move"


async def test_a_key_removed_under_the_owner_puts_the_login_back_on_the_default(
    control_context_root,
):
    render = _Render(_config())
    task = _task(render)
    await task.tick_once()
    before = _read(control_context_root)
    assert before.target is None

    render.config = _config(keyed=False)
    await task.tick_once()

    stored = _read(control_context_root)
    assert (stored.target, stored.no_target) == ("va", None)
    assert stored.generation == before.generation + 1


async def test_an_owned_record_the_login_s_targets_describe_is_not_written_again(
    control_context_root,
):
    task = _task(_Render(_config()))
    await task.tick_once()
    path = _path(control_context_root)
    signature = control_context.file_signature(path)

    await task.tick_once()

    assert control_context.file_signature(path) == signature


# -- already there -----------------------------------------------------------------


def test_a_target_off_the_list_is_not_already_there_when_the_record_sits_on_it(
    control_context_root,  # noqa: ARG001 - it stamps the root
):
    task = _task(_Render(_config()))
    record = ControlContext(target="va", generation=3)
    request = _Answerable(
        path=Path("unused"),
        request_id="r1",
        target="va",
        requested_by_pid=1,
        requested_by="operator",
        requested_at=None,
        config=_config(),
        baseline="va",
    )

    answer = task._answer(request, record)

    assert answer.record is not None
    last = answer.record.last_switch
    assert last is not None
    assert (last["status"], last["reason"]) == (
        control_context.SWITCH_REFUSED,
        login_start.REASON_NOT_LOGIN_TARGET,
    )


def test_the_switch_route_does_not_call_a_target_off_the_list_already_there(
    control_context_root,  # noqa: ARG001 - it stamps the root
):
    from osprey.interfaces.web_terminal.routes import websocket

    config = _config()
    facts = websocket._TargetRequestFacts(
        configured=("live", "va"),
        config=config,
        config_path=None,
        section=config["control_system"],
        baseline="va",
        in_flight=(),
        reports=(),
        kernel_names={},
    )

    mutation = websocket._switch_mutation(
        ControlContext(target="va", generation=3),
        facts=facts,
        wanted="va",
        request_id="r1",
        requested_at="2026-12-23T10:00:00+00:00",
        requested_by="operator",
    )

    assert mutation.result.status == control_context.SWITCH_REFUSED
    assert mutation.result.reason == login_start.REASON_NOT_LOGIN_TARGET
