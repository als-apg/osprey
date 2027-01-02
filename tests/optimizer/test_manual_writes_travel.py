"""What the grant of a manual write allows, and for how long, when a knob has to travel.

The write authorization is a fake that keeps what it was asked for. The real one, on a
real connector child, is met in ``engine/test_write_authorization_run.py``.
"""

import time
from types import SimpleNamespace
from typing import Any

import pytest

for _extra in ("xopt", "torch", "polars"):
    pytest.importorskip(_extra, reason="needs the optimizer's service extra")

from fastapi import HTTPException  # noqa: E402

from osprey_connectors import write_authorization as wa  # noqa: E402
from osprey_optimizer.api import manual_authorization as manual  # noqa: E402
from osprey_optimizer.api.manual_authorization import authorize_manual_write  # noqa: E402
from osprey_optimizer.environments.connector_env import ConnectorEnvironment  # noqa: E402
from osprey_optimizer.environments.spec import EnvironmentFile  # noqa: E402
from osprey_optimizer.environments.write_authority import current_write_authority  # noqa: E402
from osprey_optimizer.models.protocols import PVReading  # noqa: E402

READBACK_TIMEOUT_S = 0.5
STEP = 1.0
#: 3 is four changes of at most 0.99, and one write more for rounding.
FAR, WRITES = 3.0, 5
TAKES_S = WRITES * (READBACK_TIMEOUT_S + manual.CALLS_S)

SPEC = EnvironmentFile.model_validate(
    {
        "name": "knobs",
        "variables": {
            knob: {"setpoint": f"{knob}:SP", "min": -10, "max": 10, "step_size": 0.01}
            for knob in "ABC"
        },
        "observables": {"obj": {"channel": "OBJ"}},
        "readback_timeout_seconds": READBACK_TIMEOUT_S,
    }
)


class _Machine:
    """Every setpoint stands at zero, or where ``values`` says; ``reads`` are the batches read."""

    def __init__(self) -> None:
        self.values: dict[str, float | None] = {}
        self.reads: list[list[str]] = []

    def read_many(self, channels: list[str]) -> dict[str, PVReading]:
        self.reads.append(channels)
        found = {channel: self.values.get(channel, 0.0) for channel in channels}
        return {c: PVReading(value=v, connected=v is not None) for c, v in found.items()}


class _Plugin(ConnectorEnvironment):
    """An environment of a plugin: it moves its knobs itself, so it does not travel."""


@pytest.fixture
def machine() -> _Machine:
    return _Machine()


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
    """What each grant was asked for: ``channels``, ``steps``, ``life_s``, ``lease_s``."""
    grants: list[SimpleNamespace] = []

    def self_issue(_section: Any, _target: str, channels: Any, **asked: Any) -> SimpleNamespace:
        life_s = (asked["expires_at_ns"] - time.time_ns()) / 1e9
        grants.append(SimpleNamespace(channels=dict(channels), life_s=life_s, **asked))
        return SimpleNamespace(id="0" * 32, approver=SimpleNamespace(surface="fake"))

    monkeypatch.setattr(wa, "self_issue", self_issue)
    monkeypatch.setattr(wa, "start_lease", lambda *_, **__: None)
    monkeypatch.setattr(wa, "renew_lease", lambda *_, **__: True)
    monkeypatch.setattr(manual, "_control_system_section", lambda: None)
    return grants


def _env(
    machine: _Machine, kind: type[ConnectorEnvironment] = ConnectorEnvironment, **max_steps: float
) -> ConnectorEnvironment:
    return kind(
        {"spec": SPEC, "control_target": "va"},
        max_steps=max_steps,
        interface_factory=lambda *_: machine,
    )


def _write(env: ConnectorEnvironment, variables: dict[str, float], write: Any = lambda: "done"):
    return authorize_manual_write(
        env=env,
        variables=variables,
        target="va",
        execution_mode=None,
        owner="alice",
        label="test",
        write=write,
    )


def _refused(env: ConnectorEnvironment, variables: dict[str, float]) -> HTTPException:
    """The answer to a write that is refused; it must not be made."""
    with pytest.raises(HTTPException) as caught:
        _write(env, variables, write=lambda: pytest.fail("the write was made"))
    return caught.value


# -- what the grant allows ----------------------------------------------------------


def test_a_travelling_knob_is_granted_its_way_and_any_other_its_value(machine, asked) -> None:
    machine.values = {"A:SP": 0.25, "B:SP": 1.5}
    assert _write(_env(machine, A=STEP, B=STEP), {"A": -2.5, "B": 2.0, "C": 7.0}) == "done"
    [grant] = asked
    assert grant.channels == {"A:SP": (-2.5, 0.25), "B:SP": (1.5, 2.0), "C:SP": (7.0, 7.0)}
    # 2.75 is three changes of at most 0.99, and one write more for rounding.
    assert grant.steps == 4
    assert machine.reads == [["A:SP", "B:SP"]]


def test_a_knob_outside_its_environments_range_may_travel_back_in(machine, asked) -> None:
    machine.values = {"A:SP": 12.0}
    _write(_env(machine, A=STEP), {"A": 10.0})
    assert asked[0].channels == {"A:SP": (10.0, 12.0)}
    assert asked[0].steps == 4


@pytest.mark.parametrize(
    ("kind", "max_steps"),
    [
        pytest.param(_Plugin, {"A": STEP}, id="plugin_with_a_largest_change"),
        pytest.param(ConnectorEnvironment, {}, id="no_largest_change"),
        pytest.param(ConnectorEnvironment, {"B": STEP}, id="only_on_a_knob_left_alone"),
    ],
)
def test_a_write_that_does_not_travel_keeps_its_exact_grant(
    machine, asked, kind: type[ConnectorEnvironment], max_steps: dict[str, float]
) -> None:
    _write(_env(machine, kind, **max_steps), {"A": FAR})
    [grant] = asked
    assert grant.channels == {"A:SP": (FAR, FAR)}
    assert grant.steps == 1
    assert grant.life_s == pytest.approx(manual.LEASE_S, abs=5)
    assert machine.reads == []


# -- how long it lasts --------------------------------------------------------------


def test_the_grant_lasts_longer_by_what_its_writes_may_take(machine, asked) -> None:
    _write(_env(machine, A=STEP), {"A": FAR})
    assert asked[0].steps == WRITES
    assert asked[0].life_s == pytest.approx(manual.LEASE_S + TAKES_S, abs=5)
    assert asked[0].lease_s == pytest.approx(manual.LEASE_S)


def test_the_grant_is_held_just_under_the_longest_there_is(machine, asked, monkeypatch) -> None:
    monkeypatch.setattr(wa, "MAX_EXPIRES_S", 60 + TAKES_S + 1)
    _write(_env(machine, A=STEP), {"A": FAR})
    assert asked[0].life_s == pytest.approx(TAKES_S + 1, abs=0.5)


@pytest.mark.usefixtures("asked")
def test_the_lease_is_renewed_during_the_move_and_not_after(machine, monkeypatch) -> None:
    renewed: list[tuple[str, str]] = []
    monkeypatch.setattr(manual, "LEASE_S", 0.06)
    monkeypatch.setattr(wa, "renew_lease", lambda g, *, owner: renewed.append((g, owner)) or True)

    def move() -> None:
        deadline = time.monotonic() + 10
        while len(renewed) < 3:
            assert time.monotonic() < deadline, "the lease was not renewed"
            time.sleep(0.01)

    _write(_env(machine, A=STEP), {"A": FAR}, write=move)
    count = len(renewed)
    assert set(renewed) == {("0" * 32, "alice")}
    time.sleep(0.1)
    assert len(renewed) == count


@pytest.mark.usefixtures("asked")
def test_a_lease_that_cannot_be_renewed_ends_the_authority(machine, monkeypatch) -> None:
    monkeypatch.setattr(manual, "LEASE_S", 0.06)
    monkeypatch.setattr(wa, "renew_lease", lambda *_, **__: False)
    monkeypatch.setattr(wa, "approved_grant", lambda *_, **__: None)

    def move() -> str:
        authority = current_write_authority()
        assert authority is not None
        deadline = time.monotonic() + 10
        while authority.ended is None:
            assert time.monotonic() < deadline, "nobody noticed"
            time.sleep(0.01)
        return authority.ended

    assert _write(_env(machine, A=STEP), {"A": FAR}, write=move) == "auth_lease_lapsed"


# -- refused before any write -------------------------------------------------------


def test_a_move_of_more_writes_than_a_grant_may_hold_is_refused(
    machine, asked, monkeypatch
) -> None:
    monkeypatch.setattr(wa, "MAX_STEPS", WRITES - 1)
    answer = _refused(_env(machine, A=STEP), {"A": FAR})
    assert answer.status_code == 403
    assert answer.detail["reason"] == "authorization_too_many_steps"
    assert "needs up to 5 writes" in answer.detail["message"]
    assert "at most 4" in answer.detail["message"]
    assert asked == []


def test_a_move_that_may_take_longer_than_a_grant_lasts_is_refused(
    machine, asked, monkeypatch
) -> None:
    monkeypatch.setattr(wa, "MAX_EXPIRES_S", 60 + TAKES_S - 1)
    answer = _refused(_env(machine, A=STEP), {"A": FAR})
    assert answer.status_code == 403
    assert answer.detail["reason"] == manual.AUTHORIZATION_TOO_LONG
    assert "needs up to 5 writes" in answer.detail["message"]
    assert asked == []


def test_a_largest_change_that_allows_none_is_a_refusal(machine, asked) -> None:
    answer = _refused(_env(machine, A=0.0), {"A": FAR})
    assert (answer.status_code, answer.detail["reason"]) == (403, "LIMITS")
    assert asked == []


def test_a_setpoint_without_a_value_is_named(machine, asked) -> None:
    machine.values = {"A:SP": None}
    answer = _refused(_env(machine, A=STEP, B=STEP), {"A": FAR, "B": FAR})
    assert answer.status_code == 503
    assert "The setpoint of A (A:SP) could not be read, nothing was written" in answer.detail
    assert asked == []


def test_a_machine_that_cannot_be_read_is_unavailable(machine, asked, monkeypatch) -> None:
    def unreachable(_channels: list[str]) -> None:
        raise OSError("no gateway")

    monkeypatch.setattr(machine, "read_many", unreachable)
    answer = _refused(_env(machine, A=STEP), {"A": FAR})
    assert answer.status_code == 503
    assert "no gateway" in answer.detail
    assert asked == []
