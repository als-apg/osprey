"""Every connector's own write passes the armed raw-put block; a raw put does not.

With the armed block installed on the client puts the product's own table
names, each connector's ``write_channel`` still reaches its client — the base
connector opens the write door around it and the put hops into
``asyncio.to_thread`` carrying the door — and the client sees the door open.
The same client put made directly from test code, outside any connector, is
refused with ``ChannelWriteBlockedError(RAW_CLIENT_WRITE)``: the negative
control that proves the block is armed on exactly the put the connector used.
The mock connector has no client library; for it the contract is only that
installing the block leaves its writes working.

Each client is a fake module built from source and registered in
``sys.modules`` under the name the connector imports (``epics``, ``tango``,
``doocs4py``, and ``aioca`` for the EPICS connector), so the block's rows resolve to the fake and the connector talks
to it. Only the rows whose owner is one of those fakes are installed, so a
real client library already imported by another test is never patched; the
fixture from :mod:`tests.runtime._patch_restore` restores the fakes and drops
the block's import-hook finder.

OPC UA is the exception: asyncua ships a server, so its connector writes to a
real one over loopback with the block armed on the installed library's own
Write service, and what the server holds is the evidence.
"""

from __future__ import annotations

import asyncio
import sys
import textwrap
from types import ModuleType

import pytest

from osprey.runtime import raw_put_block
from osprey.services.python_executor.write_surface import _ARMED_BLOCKED
from osprey_connectors.control_system import _doocs_connector as doocs_connector
from osprey_connectors.control_system import _tango_connector as tango_connector
from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.control_system._ca_loop import CaLoop
from osprey_connectors.control_system._doocs_connector import DOOCSConnector
from osprey_connectors.control_system._epics_connector import EPICSConnector
from osprey_connectors.control_system._tango_connector import TangoConnector
from osprey_connectors.control_system._va_connector import VirtualAcceleratorConnector
from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors.control_system.write_door import door_is_open
from osprey_connectors.errors import RAW_CLIENT_WRITE_MARKER, ChannelWriteBlockedError
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests.connectors._opcua_floor import HAS_OPCUA, NEEDS_OPCUA
from tests.facility.served_tree import in_process_config, served_tree
from tests.runtime._patch_restore import restore_patches  # noqa: F401

if HAS_OPCUA:
    from osprey_connectors_tests import _opcua_plant as opcua

#: Row owners that resolve to a fake below and to nothing a real library owns.
_FAKE_OWNERS = frozenset({"epics", "epics.PV", "aioca", "tango.DeviceProxy", "doocs4py"})

_EPICS_SOURCE = """
    from osprey_connectors.control_system.write_door import door_is_open

    calls = []

    def caput(pvname, value, wait=False, timeout=None, connection_timeout=None):
        calls.append((pvname, value, door_is_open()))
        return True

    class PV:
        def __init__(self, pvname, *args, **kwargs):
            self.pvname = pvname

        def put(self, value, **kwargs):
            calls.append((self.pvname, value, door_is_open()))
            return True
"""

_AIOCA_SOURCE = """
    from osprey_connectors.control_system.write_door import door_is_open

    calls = []

    class CANothing(Exception):
        def __init__(self, name, errorcode=1):
            self.name = name
            self.errorcode = errorcode

        def __bool__(self):
            return self.errorcode == 1

    async def connect(pvname, timeout=None, throw=True, **kwargs):
        return CANothing(pvname)

    class _Info:
        datatype = 6  # DBF_DOUBLE
        count = 1

    async def cainfo(pvname, timeout=None, throw=True, **kwargs):
        return _Info()

    async def caput(pvname, value, wait=False, timeout=None, throw=True, **kwargs):
        calls.append((pvname, value, door_is_open()))
        return CANothing(pvname)
"""

_TANGO_SOURCE = """
    from osprey_connectors.control_system.write_door import door_is_open

    __version__ = "10.0.0"
    calls = []

    class DeviceProxy:
        def __init__(self, name):
            self.name = name

        def dev_name(self):
            return self.name

        def set_timeout_millis(self, millis):
            pass

        def write_attribute(self, attribute, value):
            calls.append((f"{self.name}/{attribute}", value, door_is_open()))

    class Database:
        def __init__(self, *args):
            pass

        def get_info(self):
            return "TANGO Database sys/database/2"
"""

_DOOCS_SOURCE = """
    from osprey_connectors.control_system.write_door import door_is_open

    __version__ = "2.0.0"
    calls = []

    def names(pattern):
        return [("FACILITY", "XFEL")]

    def set(address, value):
        calls.append((address, value, door_is_open()))
"""


def _armed_rows() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The product's armed blocked rows, restricted to the fake owners."""
    rows: dict[str, list[str]] = {}
    for dotted, attr in _ARMED_BLOCKED:
        if dotted in _FAKE_OWNERS:
            rows.setdefault(dotted, []).append(attr)
    return tuple((dotted, tuple(attrs)) for dotted, attrs in rows.items())


@pytest.fixture
def fakes(monkeypatch, restore_patches):  # noqa: F811
    """Register the fake clients, then install the armed block over them."""
    modules: dict[str, ModuleType] = {}
    for name, source in (
        ("epics", _EPICS_SOURCE),
        ("aioca", _AIOCA_SOURCE),
        ("tango", _TANGO_SOURCE),
        ("doocs4py", _DOOCS_SOURCE),
    ):
        module = ModuleType(name)
        module.__file__ = f"<fake {name}>"
        exec(compile(textwrap.dedent(source), module.__file__, "exec"), vars(module))
        monkeypatch.setitem(sys.modules, name, module)
        restore_patches(module)
        for value in list(vars(module).values()):
            if isinstance(value, type):
                restore_patches(value)
        modules[name] = module

    raw_put_block.install(
        "armed",
        blocked_targets=_armed_rows(),
        rpc_targets=(),
        refuse_rpc=False,
        marker=RAW_CLIENT_WRITE_MARKER,
        rpc_refusals={},
    )
    return modules


def _writes_on(monkeypatch, cls) -> None:
    monkeypatch.setattr(cls, "_writes_enabled", property(lambda self: True))


def _assert_refused(call, address: str) -> None:
    with pytest.raises(ChannelWriteBlockedError) as caught:
        call()
    assert caught.value.reason == "RAW_CLIENT_WRITE"
    assert caught.value.channel_address == address
    assert RAW_CLIENT_WRITE_MARKER in str(caught.value)


def test_the_product_table_names_every_connector_put():
    rows = dict(_armed_rows())
    assert "caput" in rows["epics"]
    assert "put" in rows["epics.PV"]
    assert "caput" in rows["aioca"]
    assert "write_attribute" in rows["tango.DeviceProxy"]
    assert "set" in rows["doocs4py"]


def test_the_block_is_armed_on_the_fakes(fakes):
    assert getattr(fakes["epics"].caput, "_osprey_armed_block", False)
    assert getattr(fakes["epics"].PV.put, "_osprey_armed_block", False)
    assert getattr(fakes["aioca"].caput, "_osprey_armed_block", False)
    assert getattr(fakes["tango"].DeviceProxy.write_attribute, "_osprey_armed_block", False)
    assert getattr(fakes["doocs4py"].set, "_osprey_armed_block", False)


@pytest.mark.parametrize("cls", [EPICSConnector, VirtualAcceleratorConnector])
def test_epics_family_connector_write_passes_and_raw_caput_is_refused(fakes, monkeypatch, cls):
    """The put runs on the CA loop's own thread and still sees the door open.

    A real :class:`CaLoop` is used, not an inline stand-in: the door is a
    context variable, and what this pins is that handing the put to the CA
    loop carries the opening context across to that thread.
    """
    ca_client = fakes["aioca"]
    _writes_on(monkeypatch, cls)
    connector = cls()
    connector._aioca = ca_client
    connector._ca = CaLoop()
    connector._limits_validator = None
    connector._timeout = 5.0
    connector._connected = True
    connector._epics_configured = True

    try:
        result = asyncio.run(connector.write_channel("SR:CH", 1.5, confirm=False))
    finally:
        connector._ca.stop()

    assert result.outcome is WriteOutcome.UNREQUESTED, result.error_message
    assert ca_client.calls == [("SR:CH", 1.5, True)]
    assert door_is_open() is False
    _assert_refused(lambda: asyncio.run(ca_client.caput("SR:CH", 2.0)), "SR:CH")
    assert len(ca_client.calls) == 1


def test_tango_connector_write_passes_and_raw_write_attribute_is_refused(fakes, monkeypatch):
    tango = fakes["tango"]
    _writes_on(monkeypatch, TangoConnector)
    monkeypatch.setattr(
        tango_connector.LimitsValidator, "from_config", staticmethod(lambda **_kw: None)
    )

    async def main():
        connector = TangoConnector()
        await connector.connect({})
        result = await connector.write_channel("sr/ps/01/Current", 3.0, confirm=False)
        await connector.disconnect()
        return result

    result = asyncio.run(main())

    assert result.outcome is WriteOutcome.UNREQUESTED, result.error_message
    assert tango.calls == [("sr/ps/01/Current", 3.0, True)]
    assert door_is_open() is False
    _assert_refused(
        lambda: tango.DeviceProxy("sr/ps/01").write_attribute("Current", 4.0),
        "sr/ps/01/Current",
    )
    assert len(tango.calls) == 1


def test_doocs_connector_write_passes_and_raw_set_is_refused(fakes, monkeypatch):
    doocs4py = fakes["doocs4py"]
    _writes_on(monkeypatch, DOOCSConnector)
    monkeypatch.setattr(
        doocs_connector.LimitsValidator, "from_config", staticmethod(lambda **_kw: None)
    )

    async def main():
        connector = DOOCSConnector()
        await connector.connect({})
        result = await connector.write_channel("FAC/DEV/LOC/PROP", 7, confirm=False)
        await connector.disconnect()
        return result

    result = asyncio.run(main())

    assert result.outcome is WriteOutcome.UNREQUESTED, result.error_message
    assert doocs4py.calls == [("FAC/DEV/LOC/PROP", 7, True)]
    assert door_is_open() is False
    _assert_refused(lambda: doocs4py.set("FAC/DEV/LOC/PROP", 8), "FAC/DEV/LOC/PROP")
    assert len(doocs4py.calls) == 1


def test_mock_connector_writes_still_work_with_the_block_armed(fakes, monkeypatch, tmp_path):
    _writes_on(monkeypatch, VAInProcessConnector)
    view = served_tree(tmp_path, ["TEST:CHANNEL:SP"])

    async def main():
        connector = VAInProcessConnector()
        await connector.connect(in_process_config(view, response_delay_ms=0))
        result = await connector.write_channel("TEST:CHANNEL:SP", 4.25, confirm=False)
        read = await connector.read_channel("TEST:CHANNEL:SP")
        await connector.disconnect()
        return result, read

    result, read = asyncio.run(main())

    assert result.outcome is WriteOutcome.UNREQUESTED, result.error_message
    assert read.value == pytest.approx(4.25)
    assert door_is_open() is False
    assert all(not calls for calls in (m.calls for m in fakes.values()))


#: The owners of the Write service every asyncua write funnels into.
_OPCUA_SERVICES = frozenset(
    {"asyncua.client.ua_client.UaClient", "asyncua.client.ua_session.UaSession"}
)


@NEEDS_OPCUA
def test_opcua_connector_write_passes_and_a_raw_service_write_is_refused(
    monkeypatch,
    tmp_path,
    restore_patches,  # noqa: F811
):
    """The connector's write reaches the server; the same service call made raw does not."""
    import asyncua.client.ua_client
    import asyncua.client.ua_session
    from asyncua import ua

    restore_patches(
        asyncua.client.ua_client,
        asyncua.client.ua_client.UaClient,
        asyncua.client.ua_session,
        asyncua.client.ua_session.UaSession,
    )
    rows: dict[str, list[str]] = {}
    for dotted, attr in _ARMED_BLOCKED:
        if dotted in _OPCUA_SERVICES and attr in ("write", "write_attributes"):
            rows.setdefault(dotted, []).append(attr)
    assert set(rows) == _OPCUA_SERVICES
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)

    async def main():
        async with opcua.served() as (plant, connector):
            # Armed once the session is open, as a run arms it before its code runs.
            raw_put_block.install(
                "armed",
                blocked_targets=tuple((dotted, tuple(attrs)) for dotted, attrs in rows.items()),
                rpc_targets=(),
                refuse_rpc=False,
                marker=RAW_CLIENT_WRITE_MARKER,
                rpc_refusals={},
            )
            result = await connector.write_channel(opcua.SETPOINT, 3.0, confirm=False)
            after_connector = await plant.held(opcua.SETPOINT)

            node_id = ua.NodeId("Q1.Setpoint", plant.index)
            value = ua.DataValue(ua.Variant(4.0, ua.VariantType.Double))
            with pytest.raises(ChannelWriteBlockedError) as caught:
                await connector._session.uaclient.write_attributes([node_id], [value])
            return result, after_connector, await plant.held(opcua.SETPOINT), caught.value, node_id

    result, after_connector, after_raw, refusal, node_id = asyncio.run(main())

    assert result.outcome is WriteOutcome.UNREQUESTED, result.error_message
    assert after_connector == 3.0
    assert door_is_open() is False
    assert refusal.reason == "RAW_CLIENT_WRITE"
    assert refusal.channel_address == node_id.to_string()
    assert RAW_CLIENT_WRITE_MARKER in str(refusal)
    assert after_raw == 3.0
