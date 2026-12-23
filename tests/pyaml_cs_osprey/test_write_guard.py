"""pyAML writes only inside a ``pyaml_measure`` or ``pyaml_apply`` run; elsewhere they are refused.

A run lock held as ``execute`` holds it admits no pyAML write: a set, a set inside
``run_tool`` and a set inside a run the script opens itself are each refused
before anything is read or written. Under a hold admitted for ``pyaml_measure``
the same set inside ``run_tool`` has its prior value read, then is written, and
is listed unless the runtime showed its write never went out (no attempt, or
``refused``). With no run lock held the run stops before the tool is called.
"""

from __future__ import annotations

import copy
import json
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pyaml.accelerator import Accelerator

import osprey.runtime
from osprey_connectors.control_system._base import ChannelWriteResult, WriteOutcome
from osprey_connectors.control_system._limits_validator import (
    ChannelLimitsConfig,
    LimitsValidator,
)
from osprey_connectors.errors import (
    ChannelLimitsViolationError,
    ChannelWriteBlockedError,
)
from osprey_connectors.types import LIMITS_MODE_EXCLUSIVE
from pyaml_cs_osprey import _run
from pyaml_cs_osprey._run import OUTSIDE_A_RUN
from pyaml_cs_osprey.catalog import parse_reference
from pyaml_cs_osprey.device import OspreyDevice
from pyaml_cs_osprey.devices import OspreyDeviceList
from pyaml_cs_osprey.errors import (
    OspreyReadFailed,
    OspreyWriteFailed,
    OspreyWriteRefused,
)
from pyaml_cs_osprey.run_tool import run_tool
from tests._guarded_run import measure_hold
from tests.mcp_server.python_executor.test_approved_call_forwarding import _Sandbox
from tests.pyaml_cs_osprey.conftest import DictConnector, RunRecord

MAGNET = "QF_001"
SETPOINT = "QF_001:Cm:set"
READBACK = "QF_001:Cm:rdbk"

CONFIG: dict[str, Any] = {
    "type": "pyaml.accelerator",
    "facility": "Test",
    "machine": "sr",
    "energy": 1.0e9,
    "controls": [{"type": "pyaml_cs_osprey.controlsystem", "name": "live"}],
    "devices": [
        {
            "type": "pyaml.magnet.quadrupole",
            "name": MAGNET,
            "model": {
                "type": "pyaml.magnet.identity_model",
                "physics": f"({READBACK}, {SETPOINT})[1/m]",
                "unit": "1/m",
            },
        }
    ],
}


class _CountingConnector(DictConnector):
    """A dict connector that records every read and every put it serves."""

    def __init__(self, values: dict[str, Any]) -> None:
        super().__init__(values)
        self.reads: list[str] = []
        self.puts: list[tuple[str, Any]] = []
        #: Every read and put in the order served, as ``("read", address)`` or
        #: ``("put", address)``.
        self.served: list[tuple[str, str]] = []
        self.read_error: Exception | None = None

    async def read_channel(self, channel_address: str, timeout: float | None = None):
        self.reads.append(channel_address)
        self.served.append(("read", channel_address))
        if self.read_error is not None:
            raise self.read_error
        return await super().read_channel(channel_address, timeout)

    def _put(self, channel_address: str, value: Any) -> None:
        self.puts.append((channel_address, value))
        self.served.append(("put", channel_address))
        super()._put(channel_address, value)


@pytest.fixture(scope="module")
def sr() -> Accelerator:
    return Accelerator.from_dict(copy.deepcopy(CONFIG))


@pytest.fixture
def connector(
    monkeypatch: pytest.MonkeyPatch,
    guarded_repo: Path,  # noqa: ARG001 - the run needs its repo
) -> Iterator[_CountingConnector]:
    monkeypatch.setattr(osprey.runtime, "_limits_validator", None)
    monkeypatch.setenv("OSPREY_EXECUTION_MODE", "readwrite")
    machine = _CountingConnector({SETPOINT: 1.0, READBACK: 1.0})
    with patch("osprey.runtime._get_connector", new_callable=AsyncMock) as get:
        get.return_value = machine
        yield machine


def _strength(sr: Accelerator) -> Any:
    return sr.live.magnet.get(name=MAGNET).strength


class TestExecuteIsReadOnly:
    """Under the run lock as ``execute`` holds it, a pyAML set is refused."""

    def test_a_set_under_the_run_lock_is_refused_with_no_put(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        with measure_hold("live", tool="execute"), pytest.raises(OspreyWriteRefused) as info:
            _strength(sr).set(1.5)

        assert info.value.reason == "pyAML writes run only inside pyaml_measure or pyaml_apply"
        assert info.value.channel_address == SETPOINT
        assert connector.puts == []
        assert connector.reads == []
        assert connector._state[SETPOINT] == 1.0

    def test_a_set_with_no_run_at_all_is_refused_the_same_way(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        with pytest.raises(OspreyWriteRefused, match="only inside pyaml_measure"):
            _strength(sr).set(1.5)
        assert connector.puts == []


def _execute_code(body: str) -> str:
    """User code that runs *body* on the magnet's ``strength``.

    *body* may set ``run`` to a ``run_tool`` result; the code reports how it
    ended in ``results``.
    """
    head = textwrap.dedent(
        f"""
        import copy
        from pyaml.accelerator import Accelerator
        from pyaml_cs_osprey import _run
        from pyaml_cs_osprey.errors import OspreyWriteRefused
        from pyaml_cs_osprey.run_tool import run_tool

        sr = Accelerator.from_dict(copy.deepcopy({CONFIG!r}))
        strength = sr.live.magnet.get(name={MAGNET!r}).strength
        run = None
        try:
        """
    )
    tail = textwrap.dedent(
        """
        except OspreyWriteRefused as refused:
            results = {"refused": refused.reason, "address": refused.channel_address}
        else:
            results = {"completed": None if run is None else run.completed}
        """
    )
    return head + textwrap.indent(textwrap.dedent(body).strip(), "    ") + tail


#: User code that wraps a pyAML set in ``run_tool`` itself.
_EXECUTE_CALLS_RUN_TOOL = _execute_code("run = run_tool(strength.set, 1.5)")

#: User code that opens the pyAML run itself and sets inside it.
_EXECUTE_OPENS_THE_RUN = _execute_code(
    """
    with _run.opened():
        strength.set(1.5)
    """
)


def _machine(sandbox: _Sandbox) -> dict[str, Any]:
    """The sandbox machine's values as the run left them."""
    return json.loads(sandbox.values_path.read_text(encoding="utf-8"))


class TestExecuteCannotWriteThroughRunTool:
    """``run_tool`` called by ``execute`` user code is not a ``pyaml_measure`` run.

    ``execute`` holds the target's run lock with the context the wrapper names;
    user code that imports ``run_tool`` and passes it a pyAML set, or opens the
    pyAML run itself, is still an ``execute`` write, so it is refused and
    nothing reaches the machine.
    """

    def test_a_readwrite_execute_script_that_calls_run_tool_is_refused_with_no_put(
        self, tmp_path: Path
    ) -> None:
        sandbox = _Sandbox(tmp_path / "repo", {SETPOINT: 1.0, READBACK: 1.0})

        metadata = sandbox.run({}, _EXECUTE_CALLS_RUN_TOOL, tool="execute")

        assert "_results" in metadata, metadata.get("traceback")
        machine = _machine(sandbox)
        assert machine[SETPOINT] == 1.0, "the setpoint never moved"
        assert metadata["_results"] == {"refused": OUTSIDE_A_RUN, "address": SETPOINT}

    def test_a_readwrite_execute_script_that_opens_the_run_itself_is_refused_with_no_put(
        self, tmp_path: Path
    ) -> None:
        sandbox = _Sandbox(tmp_path / "repo", {SETPOINT: 1.0, READBACK: 1.0})

        metadata = sandbox.run({}, _EXECUTE_OPENS_THE_RUN, tool="execute")

        assert "_results" in metadata, metadata.get("traceback")
        assert _machine(sandbox)[SETPOINT] == 1.0, "the setpoint never moved"
        assert metadata["_results"] == {"refused": OUTSIDE_A_RUN, "address": SETPOINT}

    def test_run_tool_under_the_lock_as_execute_holds_it_is_refused_with_no_put(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        refused: OspreyWriteRefused | None = None
        with measure_hold(tool="execute"):
            try:
                run_tool(_strength(sr).set, 1.5)
            except OspreyWriteRefused as exc:
                refused = exc

        assert connector.puts == []
        assert connector._state[SETPOINT] == 1.0
        assert refused is not None
        assert refused.reason == OUTSIDE_A_RUN

    def test_a_run_opened_directly_under_the_lock_as_execute_holds_it_is_refused(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        with (
            measure_hold(tool="execute"),
            _run.opened(),
            pytest.raises(OspreyWriteRefused) as info,
        ):
            _strength(sr).set(1.5)

        assert info.value.reason == OUTSIDE_A_RUN
        assert info.value.channel_address == SETPOINT
        assert connector.puts == []
        assert connector.reads == []


class TestPyamlMeasureWrites:
    """A run the executor admitted for ``pyaml_measure`` writes through ``run_tool``."""

    def test_a_wrapped_pyaml_measure_run_moves_the_setpoint(self, tmp_path: Path) -> None:
        sandbox = _Sandbox(tmp_path / "repo", {SETPOINT: 1.0, READBACK: 1.0})

        metadata = sandbox.run({}, _EXECUTE_CALLS_RUN_TOOL, tool=_run.MEASURE_TOOL)

        assert "_results" in metadata, metadata.get("traceback")
        assert metadata["_results"] == {"completed": True}
        assert _machine(sandbox)[SETPOINT] == 1.5

    def test_the_measure_tool_is_the_executors_tool_name(self) -> None:
        from osprey.mcp_server.python_executor.tools.pyaml_measure import TOOL_NAME

        assert _run.MEASURE_TOOL == TOOL_NAME

    def test_a_wrapped_pyaml_apply_run_moves_the_setpoint(self, tmp_path: Path) -> None:
        sandbox = _Sandbox(tmp_path / "repo", {SETPOINT: 1.0, READBACK: 1.0})

        metadata = sandbox.run({}, _EXECUTE_CALLS_RUN_TOOL, tool=_run.APPLY_TOOL)

        assert "_results" in metadata, metadata.get("traceback")
        assert metadata["_results"] == {"completed": True}
        assert _machine(sandbox)[SETPOINT] == 1.5

    def test_the_apply_tool_is_the_executors_tool_name(self) -> None:
        from osprey.mcp_server.python_executor.tools.pyaml_apply import TOOL_NAME

        assert _run.APPLY_TOOL == TOOL_NAME
        assert _run.ADMITTED_TOOLS == {_run.MEASURE_TOOL, _run.APPLY_TOOL}


class TestRunToolWrites:
    """Inside ``run_tool`` the same set has its prior value read, then is written."""

    def test_the_sets_first_value_is_read_before_it_is_written(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        with measure_hold():
            run = run_tool(lambda: _strength(sr).set(1.5))

        assert run.completed is True
        first_put = connector.served.index(("put", SETPOINT))
        assert ("read", SETPOINT) in connector.served[:first_put], "read before the put"
        assert run.moved == {SETPOINT: 1.0}
        assert connector.puts == [(SETPOINT, 1.5)]

    def test_no_run_lock_held_stops_the_run_before_the_tool(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        called: list[str] = []

        def tool() -> None:
            called.append("ran")
            _strength(sr).set(1.5)

        with pytest.raises(OspreyWriteRefused, match="only inside pyaml_measure"):
            run_tool(tool)

        assert called == []
        assert connector.puts == []

    def test_a_failed_pre_write_read_is_a_read_failure_with_no_put(
        self, sr: Accelerator, connector: _CountingConnector
    ) -> None:
        connector.read_error = TimeoutError("timed out")

        with measure_hold("live"), _run.opened(), pytest.raises(OspreyReadFailed) as info:
            _strength(sr).set(1.5)

        assert SETPOINT in str(info.value)
        assert connector.puts == []


def _setpoint() -> OspreyDevice:
    """The magnet's setpoint as an OSPREY device, below pyAML's own range check."""
    return OspreyDevice(parse_reference(f"({READBACK}, {SETPOINT})[1/m]"))


def _limits_net(ceiling: float) -> LimitsValidator:
    """An injected limits net that refuses every setpoint value above ``ceiling``."""
    return LimitsValidator(
        {
            SETPOINT: ChannelLimitsConfig(
                channel_address=SETPOINT, min_value=0.0, max_value=ceiling, writable=True
            )
        },
        {"mode": LIMITS_MODE_EXCLUSIVE},
    )


#: Three setpoints written as one device-list batch.
BATCH = ["QF_001:Cm:set", "QF_002:Cm:set", "QF_003:Cm:set"]
BATCH_HOME = {"QF_001:Cm:set": 1.0, "QF_002:Cm:set": 2.0, "QF_003:Cm:set": 3.0}


def _batch() -> OspreyDeviceList:
    devices = OspreyDeviceList()
    devices.add_devices(
        [OspreyDevice(parse_reference(f"({address}, {address})[1/m]")) for address in BATCH]
    )
    return devices


class _BatchConnector(DictConnector):
    """The three batch setpoints; ``answer`` decides one address's write.

    ``answer(address, value)`` returns a result to report for that write, raises
    to abort the connector's batch there, or returns ``None`` to write the value.
    """

    def __init__(self, answer: Any) -> None:
        super().__init__(BATCH_HOME)
        self.answer = answer

    async def write_channel(self, channel_address: str, value: Any, **kwargs: Any):
        result = self.answer(channel_address, value)
        if result is not None:
            return result
        return await super().write_channel(channel_address, value, **kwargs)


def _refused(address: str, value: Any, reason: str) -> ChannelWriteResult:
    return ChannelWriteResult(
        channel_address=address,
        value_written=value,
        outcome=WriteOutcome.REFUSED,
        refusal_reason=reason,
        error_message=f"Write to '{address}' refused ({reason})",
    )


@pytest.fixture
def serve(
    monkeypatch: pytest.MonkeyPatch,
    guarded_repo: Path,  # noqa: ARG001 - the run needs its repo
) -> Iterator[Any]:
    """Serve a connector to ``osprey.runtime`` for the test, with no injected limits net."""
    monkeypatch.setattr(osprey.runtime, "_limits_validator", None)
    monkeypatch.setenv("OSPREY_EXECUTION_MODE", "readwrite")
    with patch("osprey.runtime._get_connector", new_callable=AsyncMock) as get:
        yield lambda machine: setattr(get, "return_value", machine) or machine


class TestMovedListsOnlyWhatMoved:
    """``moved`` lists an address unless the runtime showed its write never went out.

    A write the runtime never attempted, or reported ``refused``, is not
    listed, and its refusal propagates unchanged. A write whose outcome is
    unknown is listed: it may have gone out.
    """

    def test_a_limits_refused_set_records_nothing_and_the_refusal_propagates(
        self,
        connector: _CountingConnector,
        guarded: RunRecord,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(osprey.runtime, "_limits_validator", _limits_net(10.0))

        with pytest.raises(OspreyWriteRefused) as info:
            _setpoint().set(99.0)

        assert info.value.channel_address == SETPOINT
        assert isinstance(info.value.__cause__, ChannelLimitsViolationError)
        assert guarded.moved == {}
        assert connector.puts == []

    def test_a_batch_with_one_refused_channel_lists_exactly_the_sent_ones(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        middle = BATCH[1]
        machine = serve(
            _BatchConnector(
                lambda a, v: _refused(a, v, "CONTROL_SYSTEM_REFUSED") if a == middle else None
            )
        )

        with pytest.raises(OspreyWriteFailed) as info:
            _batch().set([10.0, 20.0, 30.0])

        assert info.value.channel_address == middle
        assert isinstance(info.value.__cause__, ChannelWriteBlockedError)
        assert guarded.moved == {BATCH[0]: 1.0, BATCH[2]: 3.0}
        assert list(guarded.moved) == [BATCH[0], BATCH[2]], "in the batch's order"
        assert machine._state == {BATCH[0]: 10.0, middle: 2.0, BATCH[2]: 30.0}

    def test_a_batch_refused_whole_lists_nothing(self, serve: Any, guarded: RunRecord) -> None:
        serve(_BatchConnector(lambda a, v: _refused(a, v, "WRITES_DISABLED")))

        with pytest.raises(OspreyWriteRefused):
            _batch().set([10.0, 20.0, 30.0])

        assert guarded.moved == {}

    def test_a_repeat_write_keeps_the_first_before_value(
        self, sr: Accelerator, connector: _CountingConnector, guarded: RunRecord
    ) -> None:
        _strength(sr).set(1.5)
        _strength(sr).set(2.5)

        assert guarded.moved == {SETPOINT: 1.0}
        assert connector.reads.count(SETPOINT) == 1, "a recorded address is not read again"
        assert connector.puts == [(SETPOINT, 1.5), (SETPOINT, 2.5)]

    def test_a_refused_then_sent_write_records_the_value_before_the_sent_one(
        self,
        connector: _CountingConnector,
        guarded: RunRecord,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(osprey.runtime, "_limits_validator", _limits_net(10.0))
        with pytest.raises(OspreyWriteRefused):
            _setpoint().set(99.0)
        assert guarded.moved == {}

        connector._state[SETPOINT] = 1.25
        _setpoint().set(1.5)

        assert guarded.moved == {SETPOINT: 1.25}
        assert connector.puts == [(SETPOINT, 1.5)]

    def test_a_batch_the_connector_aborts_midway_lists_what_may_have_gone_out(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        """A transport error partway through: the channels before it, and the rest, are listed."""
        middle = BATCH[1]

        def answer(address: str, _value: Any) -> None:
            if address == middle:
                raise ConnectionError("link dropped")

        machine = serve(_BatchConnector(answer))

        with pytest.raises(OspreyWriteFailed) as info:
            _batch().set([10.0, 20.0, 30.0])

        assert isinstance(info.value.__cause__, ConnectionError)
        assert machine._state[BATCH[0]] == 10.0, "the first channel went out"
        assert guarded.moved == BATCH_HOME

    def test_a_connector_limits_refusal_midway_lists_every_channel_but_the_refused_one(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        middle = BATCH[1]

        def answer(address: str, value: Any) -> None:
            if address == middle:
                raise ChannelLimitsViolationError(address, value, "MAX_EXCEEDED", "above max")

        machine = serve(_BatchConnector(answer))

        with pytest.raises(OspreyWriteFailed) as info:
            _batch().set([10.0, 20.0, 30.0])

        assert info.value.channel_address == middle
        assert f"also sent in this batch: {BATCH[0]}, {BATCH[2]}" in str(info.value)
        assert machine._state[BATCH[0]] == 10.0, "the first channel went out"
        assert guarded.moved == {BATCH[0]: 1.0, BATCH[2]: 3.0}

    def test_writes_turned_off_midway_name_the_channel_already_sent(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        def answer(address: str, value: Any) -> ChannelWriteResult | None:
            return None if address == BATCH[0] else _refused(address, value, "WRITES_DISABLED")

        serve(_BatchConnector(answer))

        with pytest.raises(OspreyWriteFailed) as info:
            _batch().set([10.0, 20.0, 30.0])

        assert info.value.channel_address == BATCH[1]
        assert str(info.value).endswith(f"also sent in this batch: {BATCH[0]}")
        assert guarded.moved == {BATCH[0]: 1.0}

    def test_a_refusal_raised_midway_through_a_batch_lists_every_channel_but_the_refused_one(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        middle = BATCH[1]

        def answer(address: str, _value: Any) -> None:
            if address == middle:
                raise ChannelWriteBlockedError(
                    address, "CONTROL_SYSTEM_REFUSED", message=f"Write to '{address}' refused"
                )

        machine = serve(_BatchConnector(answer))

        with pytest.raises(OspreyWriteFailed):
            _batch().set([10.0, 20.0, 30.0])

        assert machine._state[BATCH[0]] == 10.0, "the first channel went out"
        assert guarded.moved == {BATCH[0]: 1.0, BATCH[2]: 3.0}

    def test_an_outcome_reported_under_another_address_lists_the_requested_one(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        class _Renaming(_BatchConnector):
            async def write_multiple_channels(
                self, operations: list[tuple[str, Any]], **_kwargs: Any
            ) -> list[ChannelWriteResult]:
                results = []
                for address, value in operations:
                    if address == BATCH[1]:
                        results.append(_refused(address, value, "CONTROL_SYSTEM_REFUSED"))
                        continue
                    self._state[address] = value
                    results.append(
                        ChannelWriteResult(
                            channel_address=address + ".VAL",
                            value_written=value,
                            outcome=WriteOutcome.UNREQUESTED,
                        )
                    )
                return results

        machine = serve(_Renaming(lambda _a, _v: None))

        with pytest.raises(OspreyWriteFailed):
            _batch().set([10.0, 20.0, 30.0])

        assert machine._state[BATCH[0]] == 10.0, "the first channel went out"
        assert guarded.moved == {BATCH[0]: 1.0, BATCH[2]: 3.0}

    def test_an_interrupt_while_the_record_is_filed_leaves_every_pending_address_listed(
        self, serve: Any, guarded: RunRecord, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        serve(_BatchConnector(lambda _a, _v: None))
        real = _run._moved
        calls = 0

        def interrupted(*args: Any) -> bool:
            nonlocal calls
            calls += 1
            if calls == 2:
                # Stands in for a SIGINT handler raising at this bytecode.
                raise KeyboardInterrupt
            return real(*args)

        monkeypatch.setattr(_run, "_moved", interrupted)

        with pytest.raises(KeyboardInterrupt):
            _batch().set([10.0, 20.0, 30.0])

        assert guarded.moved == BATCH_HOME

    def test_a_single_write_lost_to_a_transport_error_is_listed(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        def answer(_address: str, _value: Any) -> None:
            raise TimeoutError("no reply")

        serve(_BatchConnector(answer))
        device = OspreyDevice(parse_reference(f"({BATCH[0]}, {BATCH[0]})[1/m]"))

        with pytest.raises(OspreyWriteFailed):
            device.set(10.0)

        assert guarded.moved == {BATCH[0]: 1.0}

    def test_an_interrupt_escaping_the_write_lists_every_pending_address(
        self, serve: Any, guarded: RunRecord
    ) -> None:
        """A ``KeyboardInterrupt`` before any attempt: the write may still go out."""
        machine = serve(_BatchConnector(lambda _a, _v: None))
        interrupt = KeyboardInterrupt()

        def write(**_kwargs: Any) -> None:
            raise interrupt

        def unmapped(exc: BaseException, *_args: Any) -> BaseException:
            raise AssertionError(f"an interrupt is never mapped: {exc!r}")

        with pytest.raises(KeyboardInterrupt) as info:
            _run.write(BATCH_HOME, write, unmapped, map_read=unmapped, confirm=None)

        assert info.value is interrupt, "the interrupt propagates unchanged"
        assert guarded.moved == BATCH_HOME
        assert machine._state == BATCH_HOME, "nothing was written"
