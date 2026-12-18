"""Every connector answers the same way — one write contract, one read contract.

The write contract's claim is not that each connector *has* a confirm flow —
it is that all of them report the **same word** for the same situation.
A caller that reads ``result.outcome`` must not have to know whether the
channel behind it is EPICS, DOOCS, TANGO, OPC UA, or the simulator.

That claim only holds if it is written down once. So the five scenarios below
each name their expected outcome exactly once, in ``_SCENARIOS``, and every
connector is driven through the same row. A connector that drifts fails its
row against the shared expectation, not against a private copy of it.

Each connector reaches the scenarios through its own seam, and the seams are
deliberately the ones the connector authors left:

- **Mock** — ``_confirming_read`` (noise-free, and *not* ``read_channel``) and
  ``_put``. Patching ``read_channel`` no longer steers a write at all.
- **EPICS** — an injected fake ``aioca`` over one channel. The confirming read
  runs for real down to the fake ``caget``; patching the read would hide the
  very thing the confirming read does differently.
- **DOOCS** — a fake ``doocs4py`` module whose ``set``/``get`` are the put and
  the confirming read.
- **TANGO** — a fake ``tango`` module whose ``DeviceProxy`` carries the put
  (``write_attribute``) and the confirming read (``read_attribute``).
- **OPC UA** — asyncua's own server over loopback, so the statuses are the
  protocol's. The confirming read is ``read_channel``, and the put is the
  session's ``write_attributes``.

Writes are enabled through each file's existing config-patch idiom, and no
limits validator is installed anywhere: limits are a different contract, and
leaving them out keeps the subject of this file on confirmation alone.

The read half is one claim rather than a table: a read that cannot reach its
channel raises ``ChannelUnreachableError`` naming the channel. That class is a
channel failure, never a connection error: the connector that raised it stays
in place, and only a lost connector (``ConnectorUnavailableError``) is
replaced by its supervisor. Mock has no row: it accepts every channel name and
serves a value for each, so it has no transport to fail.

What a connector reads must also cross the connector host, whose frames carry
only plain data — scalars, arrays, datetimes, lists, dicts and the contract's
own result types. So each connector's real reading is encoded into one IPC
frame and decoded back once, and must come out equal to what went in.

No call outlives its bound. On every connector that bounds its transport call
itself — DOOCS and TANGO in a worker thread, OPC UA on the event loop — a read
whose transport stalls raises ``TimeoutError`` naming the channel, and a send
whose transport stalls is ``unconfirmed``, because the request is away and the
value may still arrive. EPICS (and the Virtual Accelerator, an EPICS subclass) has no row
here: each phase of its write runs under one aioca deadline that covers connect
and call, which ``test_epics_write_deadlines.py`` pins against a fake aioca on
a virtual clock, and a channel that never connects is the
``ChannelUnreachableError`` the unreachable-channel class already pins. Mock has
no transport to stall.
"""

import asyncio
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import aioca
import pytest

from osprey_connectors.control_system._base import ChannelValue, WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors.errors import ChannelUnreachableError
from osprey_connectors.ipc import _frames as frames
from osprey_connectors_tests._epics_fakes import FakeAioca, FakeChannel, ca_connector, ca_reading
from osprey_connectors_tests._stall import Stall
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests.connectors._driver_fakes import device_attribute, driven_through, eq_data
from tests.connectors._opcua_floor import HAS_OPCUA, driver_params
from tests.facility.served_tree import in_process_config, served_tree

if HAS_OPCUA:
    from osprey_connectors_tests import _opcua_plant as opcua

# The one value every scenario writes, and the value a channel that did not
# keep it holds instead.
VALUE_SENT = 5.0
VALUE_HELD_INSTEAD = 4.7

READ_ERROR = "confirming read exploded"
PUT_ERROR = "control system refused the put"
UNREACHABLE = "the channel is not reachable"


# ---------------------------------------------------------------------------
# The scenario table — one canonical expectation per row
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch, tmp_path):
    """The login's switch on for the simulator target, connectors stamped with it.

    With :func:`writes_enabled_config` serving a write tier that allows, that is
    everything the reference monitor's verdict asks before a write reaches the
    transport; a test that disarms serves a tier that does not.
    """
    return arm_switch(monkeypatch, tmp_path / "armed-data")


@dataclass(frozen=True)
class Scenario:
    """One situation a write can land in, and the result every connector owes.

    ``observed_value_set`` and ``error_message_set`` pin the field rule that
    travels with the outcome word: a mismatch carries what the channel holds
    and *no* message (both numbers are already on the result), while the two
    outcomes that carry nothing to compare carry the reason instead.

    ``confirming_reads`` is how many times the connector went back to the
    channel: exactly once when it confirms, and never when it has nothing to
    confirm — the put was refused, or confirmation was declined.
    """

    name: str
    outcome: WriteOutcome
    observed_value_set: bool
    error_message_set: bool
    confirming_reads: int


VALUE_EQUAL = Scenario(
    name="put_succeeds_value_equal",
    outcome=WriteOutcome.CONFIRMED,
    observed_value_set=True,
    error_message_set=False,
    confirming_reads=1,
)
VALUE_DIFFERS = Scenario(
    name="put_succeeds_value_differs",
    outcome=WriteOutcome.MISMATCH,
    observed_value_set=True,
    error_message_set=False,
    confirming_reads=1,
)
READ_RAISES = Scenario(
    name="confirming_read_raises",
    outcome=WriteOutcome.UNCONFIRMED,
    observed_value_set=False,
    error_message_set=True,
    confirming_reads=1,
)
PUT_FAILS = Scenario(
    name="put_fails",
    outcome=WriteOutcome.FAILED,
    observed_value_set=False,
    error_message_set=True,
    confirming_reads=0,
)
CONFIRM_DECLINED = Scenario(
    name="confirm_false",
    outcome=WriteOutcome.UNREQUESTED,
    observed_value_set=False,
    error_message_set=False,
    confirming_reads=0,
)

_SCENARIOS = [VALUE_EQUAL, VALUE_DIFFERS, READ_RAISES, PUT_FAILS, CONFIRM_DECLINED]


@dataclass(frozen=True)
class WriteRun:
    """What one connector did with one scenario."""

    result: object
    confirming_reads: int


def _confirm_argument(scenario: Scenario) -> bool | None:
    """``confirm=False`` is the scenario; every other row leaves it unset."""
    return False if scenario is CONFIRM_DECLINED else None


# ---------------------------------------------------------------------------
# Mock — seams: _put and _confirming_read
# ---------------------------------------------------------------------------


async def _run_mock(scenario: Scenario, monkeypatch, tmp_path) -> WriteRun:
    """Drive VAInProcessConnector through ``scenario``.

    The composite's held value is what the mock confirms against, so "value
    differs" is a ``_put`` that keeps a different number (a clamped setpoint),
    and "put fails" is a value the channel cannot hold. Both mirror the mock's own unit tests.
    """
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    view = served_tree(tmp_path, ["TEST:CHANNEL:SP"])
    connector = VAInProcessConnector()
    await connector.connect(in_process_config(view, response_delay_ms=0))

    reads: list[str] = []
    real_confirming_read = connector._confirming_read

    async def counted_read(channel_address):
        reads.append(channel_address)
        if scenario is READ_RAISES:
            raise RuntimeError(READ_ERROR)
        return await real_confirming_read(channel_address)

    monkeypatch.setattr(connector, "_confirming_read", counted_read)

    if scenario is VALUE_DIFFERS:

        def clamping_put(*put):
            # One mapping of channels, or an address and a value in an older connectors release.
            addresses = put[0] if len(put) == 1 else [put[0]]
            connector._composite.set(dict.fromkeys(addresses, VALUE_HELD_INSTEAD))

        monkeypatch.setattr(connector, "_put", clamping_put)

    value = "not-a-number" if scenario is PUT_FAILS else VALUE_SENT
    result = await connector.write_channel(
        "TEST:CHANNEL:SP", value, confirm=_confirm_argument(scenario)
    )
    await connector.disconnect()

    return WriteRun(result=result, confirming_reads=len(reads))


# ---------------------------------------------------------------------------
# EPICS — seam: an injected fake aioca
# ---------------------------------------------------------------------------


def _epics_connector(monkeypatch, *, channel):
    """A connected EPICS connector over one fake channel "SR:CH", writes allowed.

    connect() is skipped by injecting the runtime state it would have built;
    the module's switch fixture and a write tier that allows open the base
    class's writes gate, so ``write_channel`` reaches the confirm flow this file
    is about through the real monitor.
    """
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    return ca_connector(aioca=FakeAioca({"SR:CH": channel}))


def _time_reads(connector) -> int:
    return sum(
        1
        for call in connector._aioca.calls
        if call[0] == "caget" and call[2]["format"] == aioca.FORMAT_TIME
    )


async def _run_epics(scenario: Scenario, monkeypatch, _tmp_path) -> WriteRun:
    """Drive EPICSConnector through ``scenario``.

    A channel that never connects is the put the control system did not take:
    nothing is sent. The channel's own reading is what separates confirmed
    from mismatched.
    """
    observed = VALUE_HELD_INSTEAD if scenario is VALUE_DIFFERS else VALUE_SENT
    reading = TimeoutError(READ_ERROR) if scenario is READ_RAISES else ca_reading(observed)
    channel = FakeChannel(reading, connected=scenario is not PUT_FAILS)

    connector = _epics_connector(monkeypatch, channel=channel)
    result = await connector.write_channel("SR:CH", VALUE_SENT, confirm=_confirm_argument(scenario))

    return WriteRun(result=result, confirming_reads=_time_reads(connector))


# ---------------------------------------------------------------------------
# DOOCS — seam: a fake doocs4py module
# ---------------------------------------------------------------------------


def _fake_doocs4py(observed):
    d = MagicMock()
    d.__version__ = "2.0.0"
    d.names.return_value = [("FACILITY", "XFEL")]
    d.get.return_value = eq_data(observed)
    d.set.return_value = None
    return d


async def _run_doocs(scenario: Scenario, _monkeypatch, _tmp_path) -> WriteRun:
    """Drive DOOCSConnector through ``scenario`` against a fake doocs4py."""
    observed = VALUE_HELD_INSTEAD if scenario is VALUE_DIFFERS else VALUE_SENT
    mock_d4py = _fake_doocs4py(observed)
    if scenario is READ_RAISES:
        mock_d4py.get.side_effect = RuntimeError(READ_ERROR)
    if scenario is PUT_FAILS:
        mock_d4py.set.side_effect = RuntimeError(PUT_ERROR)

    with (
        driven_through("doocs4py", mock_d4py),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        from osprey_connectors.control_system._doocs_connector import DOOCSConnector

        conn = DOOCSConnector()
        await conn.connect({})
        result = await conn.write_channel(
            "FAC/DEV/LOC/PROP", VALUE_SENT, confirm=_confirm_argument(scenario)
        )
        await conn.disconnect()

    return WriteRun(result=result, confirming_reads=mock_d4py.get.call_count)


# ---------------------------------------------------------------------------
# TANGO — seam: a fake tango module serving one DeviceProxy
# ---------------------------------------------------------------------------


def _fake_tango(observed):
    proxy = MagicMock()
    proxy.read_attribute.return_value = device_attribute(observed)
    proxy.write_attribute.return_value = None

    t = MagicMock()
    t.__version__ = "10.0.0"
    t.DeviceProxy.return_value = proxy
    database = MagicMock()
    database.get_info.return_value = "TANGO Database sys/database/2"
    t.Database.return_value = database
    return t, proxy


async def _run_tango(scenario: Scenario, _monkeypatch, _tmp_path) -> WriteRun:
    """Drive TangoConnector through ``scenario`` against a fake tango module."""
    observed = VALUE_HELD_INSTEAD if scenario is VALUE_DIFFERS else VALUE_SENT
    mock_tango, proxy = _fake_tango(observed)
    if scenario is READ_RAISES:
        proxy.read_attribute.side_effect = RuntimeError(READ_ERROR)
    if scenario is PUT_FAILS:
        proxy.write_attribute.side_effect = RuntimeError(PUT_ERROR)

    with (
        driven_through("tango", mock_tango),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        from osprey_connectors.control_system._tango_connector import TangoConnector

        conn = TangoConnector()
        await conn.connect({})
        result = await conn.write_channel(
            "sr/power_supply/ps01/Current", VALUE_SENT, confirm=_confirm_argument(scenario)
        )
        await conn.disconnect()

    return WriteRun(result=result, confirming_reads=proxy.read_attribute.call_count)


# ---------------------------------------------------------------------------
# OPC UA — seam: asyncua's own server over loopback
# ---------------------------------------------------------------------------


def _counting_reads(connector, monkeypatch, *, raising: bool = False) -> list[str]:
    """Count the connector's reads of a channel, the confirming read among them."""
    reads: list[str] = []
    real_read = connector.read_channel

    async def counted_read(channel_address, timeout=None):
        reads.append(channel_address)
        if raising:
            raise RuntimeError(READ_ERROR)
        return await real_read(channel_address, timeout=timeout)

    monkeypatch.setattr(connector, "read_channel", counted_read)
    return reads


async def _run_opcua(scenario: Scenario, monkeypatch, _tmp_path) -> WriteRun:
    """Drive OPCUAConnector through ``scenario`` against a real server.

    "Value differs" is a server that holds another number once the write has
    landed, as a clamping device does. "Put fails" is a write to a node the
    server serves read-only, which it answers with a bad status.
    """
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    async with opcua.served() as (plant, connector):
        reads = _counting_reads(connector, monkeypatch, raising=scenario is READ_RAISES)

        if scenario is VALUE_DIFFERS:
            session = connector._session.uaclient
            real_write = session.write_attributes

            async def clamping_write(node_ids, values):
                statuses = await real_write(node_ids, values)
                await plant.hold(opcua.SETPOINT, VALUE_HELD_INSTEAD)
                return statuses

            monkeypatch.setattr(session, "write_attributes", clamping_write)

        address = opcua.TEMPERATURE if scenario is PUT_FAILS else opcua.SETPOINT
        result = await connector.write_channel(
            address, VALUE_SENT, confirm=_confirm_argument(scenario)
        )

    return WriteRun(result=result, confirming_reads=len(reads))


_DRIVERS = {
    "in_process": _run_mock,
    "epics": _run_epics,
    "doocs": _run_doocs,
    "tango": _run_tango,
    "opcua": _run_opcua,
}


# ---------------------------------------------------------------------------
# The parity matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("connector_name", driver_params(_DRIVERS))
@pytest.mark.parametrize("scenario", _SCENARIOS, ids=[s.name for s in _SCENARIOS])
class TestWriteOutcomeParity:
    """The same situation gets the same outcome word from every connector."""

    async def test_the_outcome_word_is_the_same_for_every_connector(
        self, connector_name, scenario, monkeypatch, tmp_path
    ):
        run = await _DRIVERS[connector_name](scenario, monkeypatch, tmp_path)

        assert run.result.outcome is scenario.outcome

    async def test_the_fields_that_travel_with_the_outcome_are_the_same(
        self, connector_name, scenario, monkeypatch, tmp_path
    ):
        """A mismatch names what the channel holds and says nothing else.

        The two outcomes that have nothing to compare carry the reason in
        ``error_message`` instead — and confirmation being declined is neither
        a failure nor a finding, so it carries nothing at all.
        """
        run = await _DRIVERS[connector_name](scenario, monkeypatch, tmp_path)

        assert (run.result.observed_value is not None) is scenario.observed_value_set
        assert (run.result.error_message is not None) is scenario.error_message_set
        # Whatever happened to the write, it was never a refusal.
        assert run.result.refusal_reason is None

    async def test_the_channel_is_re_read_exactly_when_there_is_something_to_confirm(
        self, connector_name, scenario, monkeypatch, tmp_path
    ):
        """``unrequested`` and ``failed`` return before any read, everywhere.

        Re-reading after a put the control system did not take would report a
        stale value as though it were this write's, and a declined confirmation
        must not quietly pay for one.
        """
        run = await _DRIVERS[connector_name](scenario, monkeypatch, tmp_path)

        assert run.confirming_reads == scenario.confirming_reads


class TestScenarioTable:
    """The table itself is the contract, so it is pinned like one."""

    def test_every_outcome_word_appears_exactly_once(self):
        """Five scenarios, five distinct outcomes — the whole closed set.

        A sixth outcome added to ``WriteOutcome`` without a row here would
        leave a word no connector is checked for, except ``refused``, which is
        the base class's guard and not part of the confirm flow.
        """
        covered = [scenario.outcome for scenario in _SCENARIOS]

        assert len(set(covered)) == len(covered)
        assert set(covered) == set(WriteOutcome) - {WriteOutcome.REFUSED}


# ---------------------------------------------------------------------------
# The read contract — a channel that cannot be reached
# ---------------------------------------------------------------------------


@dataclass
class ReadFailure:
    """How one connector answered a read it could not serve.

    ``transport_message`` is what the transport itself said, for the
    connectors whose failure arrives as a raised exception. EPICS' Channel
    Access path reports an unreachable PV as a *state* — the PV simply never
    connects — so there is no underlying error to carry and no message to
    keep.
    """

    exception: BaseException
    channel: str
    transport_message: str | None


async def _capture_read_failure(connector, channel: str, message: str | None) -> ReadFailure:
    """Run one read that must fail, and hand the exception back unclassified."""
    try:
        await connector.read_channel(channel)
    except Exception as exc:
        return ReadFailure(exception=exc, channel=channel, transport_message=message)
    raise AssertionError(f"the read of {channel!r} did not fail")


async def _unreachable_epics(monkeypatch) -> ReadFailure:
    """A PV that never connects — the CA path's own unreachable channel."""
    connector = _epics_connector(monkeypatch, channel=FakeChannel(connected=False))

    return await _capture_read_failure(connector, "SR:CH", None)


async def _unreachable_doocs(_monkeypatch) -> ReadFailure:
    """A doocs4py ``get`` that raises — the property could not be read."""
    mock_d4py = _fake_doocs4py(VALUE_SENT)
    mock_d4py.get.side_effect = RuntimeError(UNREACHABLE)

    with driven_through("doocs4py", mock_d4py):
        from osprey_connectors.control_system._doocs_connector import DOOCSConnector

        conn = DOOCSConnector()
        await conn.connect({})
        failure = await _capture_read_failure(conn, "FAC/DEV/LOC/PROP", UNREACHABLE)
        await conn.disconnect()

    return failure


async def _unreachable_tango(_monkeypatch) -> ReadFailure:
    """A ``DeviceProxy`` that cannot be built — the device is not exported."""
    mock_tango, _ = _fake_tango(VALUE_SENT)
    mock_tango.DeviceProxy.side_effect = RuntimeError(UNREACHABLE)

    with driven_through("tango", mock_tango):
        from osprey_connectors.control_system._tango_connector import TangoConnector

        conn = TangoConnector()
        await conn.connect({})
        failure = await _capture_read_failure(conn, "sr/power_supply/ps01/Current", UNREACHABLE)
        await conn.disconnect()

    return failure


async def _unreachable_opcua(_monkeypatch) -> ReadFailure:
    """A node the server does not have: it answers the read with a bad status.

    Like Channel Access, the transport reports this as a state and raises
    nothing, so there is no underlying error to keep.
    """
    async with opcua.served() as (_plant, connector):
        return await _capture_read_failure(connector, opcua.MISSING, None)


_UNREACHABLE_DRIVERS = {
    "epics": _unreachable_epics,
    "doocs": _unreachable_doocs,
    "tango": _unreachable_tango,
    "opcua": _unreachable_opcua,
}

#: The two connectors whose transport reports the failure by raising.
_TRANSLATING = ["doocs", "tango"]


@pytest.mark.parametrize("connector_name", driver_params(_UNREACHABLE_DRIVERS))
class TestUnreachableChannelParity:
    """A channel that cannot be reached is an unreachable channel on every connector."""

    async def test_a_read_that_cannot_reach_its_channel_is_an_unreachable_channel(
        self, connector_name, monkeypatch
    ):
        failure = await _UNREACHABLE_DRIVERS[connector_name](monkeypatch)

        assert isinstance(failure.exception, ChannelUnreachableError)
        # An unreachable channel leaves the connector in place; only a lost
        # connector retires it. No builtin connection or timeout class may
        # stand in for it, so no supervisor reads it as a lost connector.
        assert not isinstance(failure.exception, (ConnectionError, TimeoutError))

    async def test_the_unreachable_channel_names_the_channel(self, connector_name, monkeypatch):
        """The operator is told which channel, not that something failed."""
        failure = await _UNREACHABLE_DRIVERS[connector_name](monkeypatch)

        assert failure.exception.channel_address == failure.channel
        assert failure.channel in str(failure.exception)


@pytest.mark.parametrize("connector_name", _TRANSLATING, ids=_TRANSLATING)
class TestTranslatedReadFailures:
    """Translating the word must not lose what the transport said."""

    async def test_the_transports_own_message_is_kept(self, connector_name, monkeypatch):
        failure = await _UNREACHABLE_DRIVERS[connector_name](monkeypatch)

        assert failure.transport_message is not None
        assert failure.transport_message in str(failure.exception)

    async def test_the_transports_own_exception_is_the_cause(self, connector_name, monkeypatch):
        """``raise ... from exc``, so the traceback still reaches the transport."""
        failure = await _UNREACHABLE_DRIVERS[connector_name](monkeypatch)

        assert isinstance(failure.exception.__cause__, RuntimeError)
        assert str(failure.exception.__cause__) == UNREACHABLE


# ---------------------------------------------------------------------------
# The reading crosses the connector host
# ---------------------------------------------------------------------------


async def _reading_mock(monkeypatch, tmp_path) -> ChannelValue:
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    view = served_tree(tmp_path, readings=["TEST:CHANNEL:RB"])
    connector = VAInProcessConnector()
    await connector.connect(in_process_config(view, response_delay_ms=0))
    reading = await connector.read_channel("TEST:CHANNEL:RB")
    await connector.disconnect()
    return reading


async def _reading_epics(monkeypatch, _tmp_path) -> ChannelValue:
    connector = _epics_connector(monkeypatch, channel=FakeChannel(ca_reading(VALUE_SENT)))
    return await connector.read_channel("SR:CH")


async def _reading_doocs(_monkeypatch, _tmp_path) -> ChannelValue:
    mock_d4py = _fake_doocs4py(VALUE_SENT)

    with (
        driven_through("doocs4py", mock_d4py),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        from osprey_connectors.control_system._doocs_connector import DOOCSConnector

        conn = DOOCSConnector()
        await conn.connect({})
        reading = await conn.read_channel("FAC/DEV/LOC/PROP")
        await conn.disconnect()

    return reading


async def _reading_tango(_monkeypatch, _tmp_path) -> ChannelValue:
    mock_tango, _ = _fake_tango(VALUE_SENT)

    with (
        driven_through("tango", mock_tango),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        from osprey_connectors.control_system._tango_connector import TangoConnector

        conn = TangoConnector()
        await conn.connect({})
        reading = await conn.read_channel("sr/power_supply/ps01/Current")
        await conn.disconnect()

    return reading


async def _reading_opcua(_monkeypatch, _tmp_path) -> ChannelValue:
    """An analog item: a value with its unit, its range and the server's status."""
    async with opcua.served() as (_plant, connector):
        return await connector.read_channel(opcua.CURRENT)


_READERS = {
    "in_process": _reading_mock,
    "epics": _reading_epics,
    "doocs": _reading_doocs,
    "tango": _reading_tango,
    "opcua": _reading_opcua,
}


@pytest.mark.parametrize("connector_name", driver_params(_READERS))
class TestReadingCrossesTheConnectorHost:
    """A reading served through the connector host arrives as it was read."""

    async def test_a_reading_round_trips_through_an_ipc_frame(
        self, connector_name, monkeypatch, tmp_path
    ):
        reading = await _READERS[connector_name](monkeypatch, tmp_path)

        decoded = frames.FrameReader().feed(frames.encode_result("req", reading))

        assert len(decoded) == 1
        assert isinstance(decoded[0], frames.ResultFrame)
        assert isinstance(decoded[0].value, ChannelValue)
        assert decoded[0].value == reading


# ---------------------------------------------------------------------------
# A stalled transport is bounded
# ---------------------------------------------------------------------------


@dataclass
class StalledRun:
    """What one connector did while its transport was stalled."""

    outcome: object
    answered_first: bool  # the connector answered before the stalled call returned
    confirming_reads: int


async def _stall_doocs(action: str) -> StalledRun:
    """Drive DOOCS with ``get`` (read) or ``set`` (send) stalled."""
    mock_d4py = _fake_doocs4py(VALUE_SENT)
    with (
        Stall() as stall,
        driven_through("doocs4py", mock_d4py),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        if action == "read":
            mock_d4py.get.side_effect = stall
        else:
            mock_d4py.set.side_effect = stall
        from osprey_connectors.control_system._doocs_connector import DOOCSConnector

        conn = DOOCSConnector()
        # Connect under the default bound: the ENS probe runs in a thread, and a
        # loaded host can take longer than 0.2s to schedule it. The stall is the
        # call under test alone.
        await conn.connect({})
        conn._timeout_s = 0.2
        outcome = await _stalled_call(conn, "FAC/DEV/LOC/PROP", action)
        answered_first = not stall.returned

    return StalledRun(outcome, answered_first, confirming_reads=mock_d4py.get.call_count)


async def _stall_tango(action: str) -> StalledRun:
    """Drive TANGO with ``read_attribute`` (read) or ``write_attribute`` (send) stalled."""
    mock_tango, proxy = _fake_tango(VALUE_SENT)
    with (
        Stall() as stall,
        driven_through("tango", mock_tango),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        if action == "read":
            proxy.read_attribute.side_effect = stall
        else:
            proxy.write_attribute.side_effect = stall
        from osprey_connectors.control_system._tango_connector import TangoConnector

        conn = TangoConnector()
        await conn.connect({"timeout_s": 0.2})
        outcome = await _stalled_call(conn, "sr/power_supply/ps01/Current", action)
        answered_first = not stall.returned

    return StalledRun(outcome, answered_first, confirming_reads=proxy.read_attribute.call_count)


async def _stalled_call(conn, channel: str, action: str) -> object:
    """Run one read or confirmed send, returning what it gave."""
    if action == "read":
        try:
            await conn.read_channel(channel)
        except Exception as exc:
            return exc
        raise AssertionError(f"the stalled read of {channel!r} returned")
    return await conn.write_channel(channel, VALUE_SENT, confirm=True)


async def _stall_opcua(action: str) -> StalledRun:
    """Drive OPC UA with the session's Read or Write service never answering.

    The session is opened under an ordinary bound and held to 0.2 s afterwards,
    so a loaded host cannot time the connect out.
    """
    monkeypatch = pytest.MonkeyPatch()
    never = asyncio.Event()
    returned: list[bool] = []

    async def stalled(*_args, **_kwargs):
        await never.wait()
        returned.append(True)

    try:
        monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
        async with opcua.served() as (_plant, connector):
            # Describe the node while the server still answers; the stall is the
            # value request alone.
            await connector.read_channel(opcua.SETPOINT)
            connector._timeout_s = 0.2
            # A stalled read is the call under test; only a send can be followed
            # by a confirming read.
            reads = [] if action == "read" else _counting_reads(connector, monkeypatch)
            service = "read_attributes" if action == "read" else "write_attributes"
            monkeypatch.setattr(connector._session.uaclient, service, stalled)
            outcome = await _stalled_call(connector, opcua.SETPOINT, action)
            answered_first = not returned
    finally:
        monkeypatch.undo()

    return StalledRun(outcome, answered_first, confirming_reads=len(reads))


_STALL_DRIVERS = {
    "doocs": (_stall_doocs, "FAC/DEV/LOC/PROP"),
    "tango": (_stall_tango, "sr/power_supply/ps01/Current"),
    "opcua": (_stall_opcua, opcua.SETPOINT if HAS_OPCUA else None),
}


@pytest.mark.parametrize("connector_name", driver_params(_STALL_DRIVERS))
class TestStalledTransportParity:
    """A transport that never returns cannot hold a call past its bound."""

    async def test_a_stalled_read_is_a_timeout_error_naming_the_channel(self, connector_name):
        driver, channel = _STALL_DRIVERS[connector_name]

        run = await driver("read")

        assert run.answered_first
        assert isinstance(run.outcome, TimeoutError)
        assert not isinstance(run.outcome, ConnectionError)
        assert channel in str(run.outcome)
        assert "within 0.2s" in str(run.outcome)

    async def test_a_stalled_send_is_unconfirmed_with_no_confirming_read(self, connector_name):
        driver, _channel = _STALL_DRIVERS[connector_name]

        run = await driver("send")

        assert run.answered_first
        assert run.outcome.outcome is WriteOutcome.UNCONFIRMED
        assert "within 0.2s" in run.outcome.error_message
        assert run.confirming_reads == 0
