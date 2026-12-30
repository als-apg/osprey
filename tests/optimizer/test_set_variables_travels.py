"""``set_variables`` when a knob's largest change per write is smaller than the way it has to go."""

import asyncio
import threading

import pytest

from osprey_optimizer.environments.connector_env import ConnectorEnvironment
from osprey_optimizer.environments.interface import ConnectorInterface
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.environments.write_authority import WriteAuthority, use_write_authority
from osprey_optimizer.models.exceptions import (
    AuthorizationEndedError,
    CancellationError,
    EvaluationError,
    MoveInterrupted,
    VariableOutOfBoundsError,
    WriteRefusedError,
)
from osprey_optimizer.models.exceptions import ConnectionError as OptimizerConnectionError
from osprey_optimizer.models.exceptions import TimeoutError as OptimizerTimeoutError
from osprey_optimizer.models.protocols import PVReading

STEP = 1.0
"""The largest change per write of a knob that travels here."""


class Machine:
    """Knobs A, B and C at 0, each with a setpoint and a readback that follows it.

    It refuses, as the connector does, a put that changes a setpoint by more than
    ``STEP``. ``log`` holds every call in order: ``read``, ``settle`` (a readback) and
    the values of a write.
    """

    def __init__(self) -> None:
        self.values = {f"{knob}:{end}": 0.0 for knob in "ABC" for end in ("SP", "RB")}
        self.values["OBJ"] = 7.0
        self.log: list = []
        self.limited = {"A:SP"}
        self.frozen_setpoints: set[str] = set()
        self.before_write = lambda _number: None
        self.attempts = 0
        """Every write sent, the ones that failed included."""

    @property
    def writes(self) -> list[dict[str, float]]:
        return [entry for entry in self.log if isinstance(entry, dict)]

    def _reading(self, channel):
        if channel not in self.values:
            return PVReading(value=None, connected=False)
        return PVReading(value=self.values[channel])

    def read_one(self, channel):
        self.log.append("settle")
        if channel not in self.values:
            raise OptimizerConnectionError(f"Read failed for {channel}")
        return self._reading(channel)

    def read_many(self, channel_names):
        self.log.append("read")
        return {channel: self._reading(channel) for channel in channel_names}

    def put(self, channel, value):
        if channel in self.limited:
            assert abs(value - self.values[channel]) <= STEP, "the connector would refuse this"
        if channel not in self.frozen_setpoints:
            self.values[channel] = value
        self.values[channel.replace(":SP", ":RB")] = value

    def set_values(self, channel_inputs):
        self.attempts += 1
        self.before_write(len(self.writes) + 1)
        self.log.append(dict(channel_inputs))
        for channel, value in channel_inputs.items():
            self.put(channel, value)
        return dict(channel_inputs)


@pytest.fixture
def machine():
    return Machine()


def _spec(**more) -> EnvironmentFile:
    return EnvironmentFile.model_validate(
        {
            "name": "knobs",
            "variables": {
                knob: {
                    "setpoint": f"{knob}:SP",
                    "readback": f"{knob}:RB",
                    "min": -10,
                    "max": 10,
                    "step_size": 0.01,
                }
                for knob in "ABC"
            },
            "observables": {"obj": {"channel": "OBJ"}},
            "readback_timeout_seconds": 0.1,
            **more,
        }
    )


def _env(interface, *, max_steps=None, cls=ConnectorEnvironment, **more):
    """The knobs, A alone with a largest change per write unless *max_steps* says otherwise."""
    return cls(
        {"spec": _spec(**more), "control_target": "va"},
        max_steps={"A": STEP} if max_steps is None else max_steps,
        interface_factory=lambda *_: interface,
    )


def _stopped(env, target, cause, **kwargs):
    """The report and the original error of a move that stops for *cause*."""
    with pytest.raises(MoveInterrupted) as caught:
        env.set_variables(target, **kwargs)
    report = caught.value.report
    assert report.cause == cause
    assert report.known is True
    assert [knob.name for knob in report.knobs] == list(target)
    assert caught.value.__cause__ is not None
    return report, caught.value.__cause__


def _left(report) -> dict:
    return {knob.name: (knob.last_written, knob.uncertain) for knob in report.knobs}


def _cancel_on_call(number):
    calls = []

    def check():
        calls.append(None)
        if len(calls) == number:
            raise CancellationError("cancelled by the user")

    return check


# -- a move that arrives ---------------------------------------------------------


def test_a_knob_travels_in_equal_writes_none_larger_than_allowed(machine):
    _env(machine).set_variables({"A": 3.0})
    assert [w["A:SP"] for w in machine.writes] == pytest.approx([0.75, 1.5, 2.25, 3.0])
    assert machine.writes[-1] == {"A:SP": 3.0}


def test_each_write_follows_a_setpoint_read_and_precedes_a_readback_check(machine):
    _env(machine).set_variables({"A": 1.5})
    kinds = ["write" if isinstance(entry, dict) else entry for entry in machine.log]
    assert kinds == ["read", "write", "settle"] * 2


def test_a_move_of_one_write_still_reads_the_setpoints_first(machine):
    _env(machine).set_variables({"A": 0.5})
    assert machine.log == ["read", {"A:SP": 0.5}, "settle"]


def test_travelling_knobs_arrive_together_and_the_others_go_at_once(machine):
    env = _env(machine, max_steps={"A": STEP, "B": STEP})
    env.set_variables({"A": 1.8, "B": -0.2, "C": 5.0})
    assert [list(w.values()) for w in machine.writes] == [
        pytest.approx([0.9, -0.1, 5.0]),
        pytest.approx([1.8, -0.2, 5.0]),
    ]


def test_the_way_is_measured_from_the_setpoint_not_from_the_last_write(machine):
    """A setpoint that lands short: a change counted from the last write would be refused."""
    put = machine.put

    def put_short(channel, value):
        put(channel, value)
        machine.values["A:SP"] -= 0.05

    machine.put = put_short
    _env(machine).set_variables({"A": 3.96})
    assert machine.writes[0]["A:SP"] == pytest.approx(0.99)
    assert machine.writes[-1] == {"A:SP": 3.96}


def test_a_knob_found_outside_the_environments_range_travels_back_in(machine):
    machine.values["A:SP"] = 12.0
    _env(machine).set_variables({"A": 10.0})
    assert len(machine.writes) == 3
    assert machine.values["A:SP"] == pytest.approx(10.0)


# -- a move that does not travel keeps the one write -------------------------------


class _Plugin(ConnectorEnvironment):
    """A plugin's own environment: it does not travel, whatever its knobs say."""


@pytest.mark.parametrize(
    ("cls", "max_steps", "target"),
    [
        pytest.param(ConnectorEnvironment, {}, {"A": 3.0}, id="no_largest_change"),
        pytest.param(ConnectorEnvironment, {"A": STEP}, {"B": 3.0}, id="only_another_knob_has_one"),
        pytest.param(_Plugin, {"A": STEP}, {"A": 3.0}, id="plugin"),
    ],
)
def test_a_move_without_a_travelling_knob_is_one_write_and_no_setpoint_read(
    machine, cls, max_steps, target
):
    machine.limited = set()
    _env(machine, cls=cls, max_steps=max_steps).set_variables(target)
    [(knob, value)] = target.items()
    assert machine.log == [{f"{knob}:SP": value}, "settle"]


def test_a_move_without_a_travelling_knob_raises_the_error_itself(machine):
    def refuse(_number):
        raise WriteRefusedError("no", reason="WRITES_DISABLED")

    machine.before_write = refuse
    with pytest.raises(WriteRefusedError):
        _env(machine).set_variables({"B": 3.0})


# -- nothing starts ----------------------------------------------------------------


def test_a_value_outside_the_environments_range_is_refused_before_anything(machine):
    with pytest.raises(VariableOutOfBoundsError):
        _env(machine).set_variables({"A": 11.0})
    assert machine.log == []


@pytest.mark.parametrize("target", [{"A": 5.0}, {"A": 1.0, "B": 0.5}])
def test_a_run_never_starts_for_a_value_outside_its_granted_range(machine, target):
    env = _env(machine)
    env.hold_to({"A": (-2.0, 2.0), "B": (0.0, 0.0)})
    with pytest.raises(VariableOutOfBoundsError, match="this run may write"):
        env.set_variables(target)
    assert machine.log == []


def test_the_granted_ranges_stay_as_given_when_the_callers_mapping_changes(machine):
    env = _env(machine)
    ranges = {"A": (-2.0, 2.0)}
    env.hold_to(ranges)
    ranges["A"] = (-9.0, 9.0)
    with pytest.raises(VariableOutOfBoundsError, match="this run may write"):
        env.set_variables({"A": 5.0})
    assert machine.log == []


@pytest.mark.parametrize("step", [0.0, -1.0])
def test_a_largest_change_that_allows_none_is_refused_before_anything(machine, step):
    with pytest.raises(WriteRefusedError, match="A:SP") as caught:
        _env(machine, max_steps={"A": step}).set_variables({"A": 1.0})
    assert caught.value.reason == "LIMITS"
    assert machine.log == []


# -- cancellation ------------------------------------------------------------------


def test_a_cancel_before_the_first_write_leaves_every_knob_alone(machine):
    report, cause = _stopped(
        _env(machine), {"A": 3.0}, "cancelled", check_cancellation=_cancel_on_call(1)
    )
    assert isinstance(cause, CancellationError)
    assert machine.writes == []
    assert report.between_points is False
    assert _left(report) == {"A": (None, False)}
    assert report.detail == ("The move stopped before it changed a knob: cancelled by the user.")


def test_a_cancel_between_two_writes_sends_no_further_write(machine):
    # The readbacks follow at once, so every check is the one before a write.
    report, _ = _stopped(
        _env(machine), {"A": 3.0, "C": 2.0}, "cancelled", check_cancellation=_cancel_on_call(3)
    )
    assert len(machine.writes) == 2
    assert report.between_points is True
    assert _left(report) == {"A": (pytest.approx(1.5), False), "C": (2.0, False)}
    assert machine.values["A:SP"] == pytest.approx(1.5)


def test_a_cancel_during_the_final_dwell_leaves_the_knobs_at_the_requested_point(machine):
    env = _env(machine, settle_seconds=5.0)
    # One check before each of the two writes, the third in the dwell.
    report, cause = _stopped(env, {"A": 1.5}, "cancelled", check_cancellation=_cancel_on_call(3))
    assert isinstance(cause, CancellationError)
    assert report.between_points is False
    assert _left(report) == {"A": (1.5, False)}
    assert "at the requested point" in report.detail


@pytest.mark.parametrize(
    ("target", "between"),
    [pytest.param(3.0, True, id="on_the_way"), pytest.param(0.5, False, id="arriving")],
)
def test_a_cancel_while_waiting_for_a_readback(machine, target, between):
    put = machine.put

    def put_and_lag(channel, value):
        put(channel, value)
        machine.values["A:RB"] = 99.0

    machine.put = put_and_lag
    report, _ = _stopped(
        _env(machine), {"A": target}, "cancelled", check_cancellation=_cancel_on_call(2)
    )
    assert len(machine.writes) == 1
    assert report.between_points is between


def test_a_readback_tolerance_as_large_as_a_change_does_not_hide_the_way_gone(machine):
    variables = _spec().model_dump()["variables"]
    variables["A"]["readback_tolerance"] = STEP
    env = _env(machine, variables=variables)
    # The second check is the one before the second write.
    report, _ = _stopped(env, {"A": 3.0}, "cancelled", check_cancellation=_cancel_on_call(2))
    assert len(machine.writes) == 1
    assert report.between_points is True
    assert _left(report) == {"A": (pytest.approx(0.75), False)}


# -- setpoints that say something else ---------------------------------------------


def test_a_setpoint_that_does_not_follow_stops_the_move_at_its_most_writes(machine):
    machine.frozen_setpoints = {"A:SP"}
    report, cause = _stopped(_env(machine), {"A": 3.0}, "setpoint_not_following")
    # ceil(3 / 0.99) and the one spare.
    assert len(machine.writes) == 5
    assert isinstance(cause, EvaluationError)
    assert "after 5 writes the setpoint of A was read at 0.0" in str(cause)
    assert "3.0" in str(cause)
    assert report.between_points is True


def test_a_setpoint_that_cannot_be_read_stops_before_the_first_write(machine):
    del machine.values["C:SP"]
    report, cause = _stopped(_env(machine), {"A": 3.0, "C": 1.0}, "setpoint_unreadable")
    assert "C (C:SP)" in str(cause)
    assert machine.writes == []
    assert report.between_points is False
    assert _left(report) == {"A": (None, False), "C": (None, False)}


@pytest.mark.parametrize("value", [float("nan"), "text", True])
def test_a_setpoint_that_is_no_number_later_on_stops_before_the_next_write(machine, value):
    put = machine.put

    def put_then_spoil(channel, sent):
        put(channel, sent)
        machine.values["A:SP"] = value

    machine.put = put_then_spoil
    report, _ = _stopped(_env(machine), {"A": 3.0}, "setpoint_unreadable")
    assert len(machine.writes) == 1
    assert report.between_points is True
    assert _left(report) == {"A": (pytest.approx(0.75), False)}


def test_a_read_that_fails_as_a_whole_is_the_cause_of_the_stop(machine):
    error = OptimizerTimeoutError("Batch read timed out")

    def read_many(_names):
        raise error

    machine.read_many = read_many
    report, cause = _stopped(_env(machine), {"A": 3.0}, "setpoint_unreadable")
    assert cause is error
    assert report.between_points is False


def test_a_missing_readback_stops_the_move_where_its_last_write_left_it(machine):
    put = machine.put

    def put_without_readback(channel, value):
        put(channel, value)
        del machine.values["A:RB"]

    machine.put = put_without_readback
    report, cause = _stopped(_env(machine), {"A": 3.0}, "readback_missing")
    assert isinstance(cause, EvaluationError)
    assert "A:RB" in str(cause)
    assert len(machine.writes) == 1
    assert report.between_points is True
    assert _left(report) == {"A": (pytest.approx(0.75), False)}


# -- the ranges a run was granted --------------------------------------------------


def test_a_knob_moved_out_of_its_granted_range_stops_the_run_before_the_next_write(machine):
    env = _env(machine)
    env.hold_to({"A": (0.0, 3.0)})

    put = machine.put

    def put_then_moved(channel, value):
        put(channel, value)
        machine.values["A:SP"] = 4.5

    machine.put = put_then_moved
    report, cause = _stopped(env, {"A": 3.0}, "moved_by_others")
    assert isinstance(cause, EvaluationError)
    assert "A was read at 4.5, outside its range 0.0 to 3.0" in str(cause)
    assert len(machine.writes) == 1
    assert _left(report) == {"A": (pytest.approx(0.75), False)}


@pytest.mark.parametrize(
    "found",
    [
        pytest.param(-1.0, id="a_whole_change_outside"),
        # Outside by more than the readback tolerance (0.01), by less than one change.
        pytest.param(-0.05, id="less_than_a_change_outside"),
    ],
)
def test_a_knob_found_outside_its_granted_range_is_not_written_at_all(machine, found):
    machine.values["A:SP"] = found
    env = _env(machine)
    env.hold_to({"A": (0.0, 3.0)})
    report, _ = _stopped(env, {"A": 2.0}, "moved_by_others")
    assert machine.writes == []
    assert report.between_points is False


def test_a_held_knob_one_rounding_error_off_its_value_is_only_ever_written_that_value(machine):
    held = 0.3
    machine.values["B:SP"] = 0.1 + 0.2
    assert machine.values["B:SP"] != held
    env = _env(machine, max_steps={"A": STEP, "B": STEP})
    env.hold_to({"A": (0.0, 3.0), "B": (held, held)})
    env.set_variables({"A": 3.0, "B": held})
    # Exactly: a granted range has no tolerance.
    assert {w["B:SP"] for w in machine.writes} == {held}
    assert machine.values["A:SP"] == pytest.approx(3.0)


def test_every_value_a_run_writes_lies_inside_its_granted_range(machine):
    # A is found above its range by less than the readback tolerance and has a short
    # way to go, while B needs many writes: A's share of the first ones would stay above 3.
    machine.values["A:SP"] = 3.005
    env = _env(machine, max_steps={"A": STEP, "B": STEP})
    env.hold_to({"A": (0.0, 3.0), "B": (0.0, 9.0)})
    env.set_variables({"A": 2.99, "B": 9.0})
    assert len(machine.writes) > 5
    assert all(0.0 <= w["A:SP"] <= 3.0 for w in machine.writes)


# -- writes that do not land -------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        pytest.param(OptimizerTimeoutError("late"), "write_failed", id="timeout"),
        pytest.param(OptimizerConnectionError("gone"), "write_failed", id="connection"),
        pytest.param(RuntimeError("bug"), "write_failed", id="anything_else"),
        pytest.param(WriteRefusedError("no", reason="LIMITS"), "write_refused", id="refused"),
        pytest.param(AuthorizationEndedError("auth_revoked"), "write_refused", id="ended"),
    ],
)
def test_an_error_that_says_nothing_of_the_puts_leaves_every_knob_uncertain(machine, error, cause):
    def fail(number):
        if number == 3:
            raise error

    machine.before_write = fail
    report, raised = _stopped(_env(machine), {"A": 3.0, "C": 2.0}, cause)
    assert raised is error
    # The write that failed is the last one sent: none is tried again.
    assert (machine.attempts, len(machine.writes)) == (3, 2)
    assert report.between_points is True
    assert _left(report) == {"A": (pytest.approx(1.5), True), "C": (2.0, True)}


class _Connector:
    """The machine behind a real :class:`ConnectorInterface`; *outcomes* by write, then channel."""

    def __init__(self, machine, outcomes):
        self._machine = machine
        self._outcomes = outcomes
        self._count = 0

    async def read_channel(self, address):
        return _Value(self._machine.values[address])

    async def read_multiple_channels(self, names):
        return {name: _Value(self._machine.values[name]) for name in names}

    async def validate_channel(self, _name):
        return True

    async def write_multiple_channels(self, operations):
        from osprey_connectors.control_system._base import ChannelWriteResult, WriteOutcome
        from osprey_connectors.errors import RefusalReason

        self._count += 1
        self._machine.log.append(dict(operations))
        results = []
        for channel, value in operations:
            outcome = WriteOutcome(self._outcomes.get(self._count, {}).get(channel, "confirmed"))
            confirmed = outcome is WriteOutcome.CONFIRMED
            if confirmed:
                self._machine.put(channel, value)
            refused = outcome is WriteOutcome.REFUSED
            results.append(
                ChannelWriteResult(
                    channel_address=channel,
                    value_written=value,
                    outcome=outcome,
                    refusal_reason=RefusalReason.LIMITS if refused else None,
                    error_message=None if confirmed else f"Write to '{channel}' {outcome}",
                )
            )
        return results


class _Value:
    def __init__(self, value):
        self.value = value
        self.metadata = None
        self.timestamp = None


class _Bridge:
    def __init__(self, connector):
        self._connector = connector

    def connector(self, *_args, **_kwargs):
        return self._connector

    def run(self, coro):
        # The environment awaits its readbacks inside a loop of its own.
        done = []

        def call():
            try:
                done.append((asyncio.run(coro), None))
            except BaseException as exc:
                done.append((None, exc))

        thread = threading.Thread(target=call)
        thread.start()
        thread.join()
        [(result, error)] = done
        if error is not None:
            raise error
        return result


def _through_the_interface(machine, outcomes):
    return ConnectorInterface("va", bridge=_Bridge(_Connector(machine, outcomes)))


_REFUSED = {"A:SP": "refused", "B:SP": "refused"}


@pytest.mark.parametrize(
    ("outcomes", "target", "cause", "between", "left"),
    [
        pytest.param(
            {1: {"B:SP": "refused"}},
            {"A": 3.0, "B": -3.0},
            "write_refused",
            True,
            {"A": (0.75, False), "B": (None, False)},
            id="first_write_lands_for_one_and_is_refused_for_the_other",
        ),
        pytest.param(
            {2: {"B:SP": "refused"}},
            {"A": 3.0, "B": -3.0},
            "write_refused",
            True,
            {"A": (1.5, False), "B": (-0.75, False)},
            id="second_write_lands_for_one_and_is_refused_for_the_other",
        ),
        pytest.param(
            {2: {"B:SP": "unconfirmed"}},
            {"A": 3.0, "B": -3.0},
            "write_failed",
            True,
            {"A": (1.5, False), "B": (-0.75, True)},
            id="second_write_lands_for_one_and_is_unconfirmed_for_the_other",
        ),
        pytest.param(
            {1: {"B:SP": "refused"}},
            {"A": 0.5, "B": -0.5},
            "write_refused",
            True,
            {"A": (0.5, False), "B": (None, False)},
            id="only_write_lands_for_one_and_is_refused_for_the_other",
        ),
        pytest.param(
            {1: {"B:SP": "refused"}},
            {"A": 0.5, "B": 0.0},
            "write_refused",
            False,
            {"A": (0.5, False), "B": (None, False)},
            id="the_refused_knob_already_stood_at_its_target",
        ),
        pytest.param(
            {1: _REFUSED},
            {"A": 3.0, "B": -3.0},
            "write_refused",
            False,
            {"A": (None, False), "B": (None, False)},
            id="first_write_refused_whole",
        ),
        pytest.param(
            {2: _REFUSED},
            {"A": 3.0, "B": -3.0},
            "write_refused",
            True,
            {"A": (0.75, False), "B": (-0.75, False)},
            id="second_write_refused_whole",
        ),
        pytest.param(
            {1: {"A:SP": "unconfirmed"}},
            {"A": 0.5},
            "write_failed",
            False,
            {"A": (None, True)},
            id="one_knob_whose_only_write_may_have_landed",
        ),
        pytest.param(
            {1: {"A:SP": "unconfirmed"}},
            {"A": 3.0},
            "write_failed",
            True,
            {"A": (None, True)},
            id="one_knob_whose_first_write_may_have_landed",
        ),
        pytest.param(
            {4: {"A:SP": "failed"}},
            {"A": 3.0},
            "write_failed",
            True,
            {"A": (2.25, True)},
            id="one_knob_whose_arriving_write_may_have_landed",
        ),
    ],
)
def test_a_batch_that_landed_in_part_marks_the_right_knobs(
    machine, outcomes, target, cause, between, left
):
    env = _env(_through_the_interface(machine, outcomes), max_steps={"A": STEP, "B": STEP})
    report, _ = _stopped(env, target, cause)
    assert len(machine.writes) == max(outcomes)
    assert report.between_points is between
    assert _left(report) == {
        knob: (None if value is None else pytest.approx(value), uncertain)
        for knob, (value, uncertain) in left.items()
    }


def test_an_authorization_that_ends_on_the_way_stays_the_cause(machine):
    authority = WriteAuthority(owner="alice", authorization="a" * 32)
    env = _env(_through_the_interface(machine, {}))

    def end_after_two():
        if len(machine.writes) == 2:
            authority.end("auth_revoked")

    with use_write_authority(authority):
        report, cause = _stopped(env, {"A": 3.0}, "write_refused", check_cancellation=end_after_two)
    assert isinstance(cause, AuthorizationEndedError)
    assert report.between_points is True
    # The write was never sent, so nothing about it is uncertain.
    assert _left(report) == {"A": (pytest.approx(1.5), False)}
