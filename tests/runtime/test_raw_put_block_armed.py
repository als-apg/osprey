"""Armed mode of the raw-put block: a client put passes only through the door.

``install("armed", ...)`` refuses a raw control-system client put unless a
connector opened the write door around it, and optionally refuses the rpc and
Tango command rows outright. It takes its tables as literals, exactly as the
readonly mode does, and touches nothing it is not passed: no escape route, no
``ctypes`` loader, no process-spawning call.

Every fake here is built as a real module object registered in ``sys.modules``
under a name no installed library uses, so the defining-module step the engine
takes resolves to the fake itself and never reaches an installed client or a
test module. The fixture from :mod:`tests.runtime._patch_restore` restores
whatever the block patched, and drops its import-hook finder.
"""

from __future__ import annotations

import _ctypes
import ast
import asyncio
import ctypes
import inspect
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import pytest

from osprey.runtime import raw_put_block
from osprey.services.python_executor.execution.wrapper import READONLY_REFUSAL_MARKER
from osprey_connectors.control_system.write_door import open_door
from osprey_connectors.errors import (
    RAW_CLIENT_WRITE_MARKER,
    ChannelWriteBlockedError,
)
from tests.runtime._patch_restore import patch_restore, restore_patches  # noqa: F401

P4P_RPC_TEXT = "rpc is not mediated and cannot be approved — use the supervised write path"
TANGO_COMMAND_TEXT = (
    "Tango command refused in a limits-checked run: a command carries no value to bound"
)
OPCUA_METHOD_TEXT = (
    "OPC UA method call refused in a limits-checked run: a method call carries no value to bound"
)

_FAKE = "osprey_fake_armed"


def _fake_module(monkeypatch, restore_patches, name: str, source: str) -> ModuleType:  # noqa: F811
    """Build module *name* from *source*, register it, and track it for restore."""
    module = ModuleType(name)
    module.__file__ = f"<{name}>"
    exec(compile(textwrap.dedent(source), module.__file__, "exec"), vars(module))
    monkeypatch.setitem(sys.modules, name, module)
    restore_patches(module)
    for value in list(vars(module).values()):
        if isinstance(value, type):
            restore_patches(value)
    return module


def _install(**overrides):
    contract = {
        "blocked_targets": (),
        "rpc_targets": (),
        "refuse_rpc": False,
        "marker": RAW_CLIENT_WRITE_MARKER,
        "rpc_refusals": {},
    }
    contract.update(overrides)
    raw_put_block.install("armed", **contract)


@pytest.fixture
def client(monkeypatch, restore_patches):  # noqa: F811
    """A fake client: a module-level put, a PV class, an async put and an rpc."""
    return _fake_module(
        monkeypatch,
        restore_patches,
        _FAKE,
        """
        calls = []

        def caput(pvname, value, wait=False):
            calls.append((pvname, value))
            return "put-ok"

        async def acaput(pvname, value):
            calls.append((pvname, value))
            return "aput-ok"

        def read(pvname):
            return 1.0

        class PV:
            def __init__(self, pvname):
                self.pvname = pvname

            def put(self, value):
                calls.append((self.pvname, value))
                return "pv-ok"

            def get(self):
                return 2.0

            @staticmethod
            def static_put(pvname, value):
                calls.append((pvname, value))
                return "static-ok"

        class Context:
            name = "pva"

            def put(self, name, values):
                calls.append((name, values))
                return "ctx-ok"

            def rpc(self, name, value):
                return "rpc-ok"

        class Server:
            def post(self, value):
                return "post-ok"
        """,
    )


# --- blocked rows -----------------------------------------------------------


def test_blocked_put_refuses_with_raw_client_write_when_door_closed(client, caplog):
    _install(blocked_targets=((_FAKE, ("caput",)),))

    with caplog.at_level(logging.WARNING), pytest.raises(ChannelWriteBlockedError) as info:
        client.caput("SR:QF:SETPOINT", 3.0)

    assert info.value.reason == "RAW_CLIENT_WRITE"
    assert info.value.channel_address == "SR:QF:SETPOINT"
    assert RAW_CLIENT_WRITE_MARKER in str(info.value)
    assert "osprey.runtime.write_channel" in str(info.value)
    assert client.calls == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(RAW_CLIENT_WRITE_MARKER in r.getMessage() for r in warnings), (
        "a refusal swallowed by a callback must still be visible in the log"
    )


def test_blocked_put_passes_through_open_door(client):
    _install(blocked_targets=((_FAKE, ("caput",)),))

    with open_door():
        assert client.caput("SR:QF:SETPOINT", 3.0, wait=True) == "put-ok"

    assert client.calls == [("SR:QF:SETPOINT", 3.0)]
    with pytest.raises(ChannelWriteBlockedError):
        client.caput("SR:QF:SETPOINT", 4.0)


def test_blocked_method_derives_address_from_the_object(client):
    _install(blocked_targets=((f"{_FAKE}.PV", ("put",)),))

    with pytest.raises(ChannelWriteBlockedError) as info:
        client.PV("SR:BPM1").put(1.0)
    assert info.value.channel_address == "SR:BPM1"
    assert client.PV("SR:BPM1").get() == 2.0, "an unlisted attribute stays as it was"

    with open_door():
        assert client.PV("SR:BPM1").put(1.0) == "pv-ok"


def test_blocked_async_put_stays_a_coroutine_function(client):
    _install(blocked_targets=((_FAKE, ("acaput",)),))

    assert inspect.iscoroutinefunction(client.acaput)
    with pytest.raises(ChannelWriteBlockedError):
        asyncio.run(client.acaput("SR:A", 1))

    async def _through_door():
        with open_door():
            return await client.acaput("SR:A", 1)

    assert asyncio.run(_through_door()) == "aput-ok"


def test_blocked_put_passes_through_to_thread_but_not_a_bare_thread(client):
    import threading

    _install(blocked_targets=((_FAKE, ("caput",)),))

    async def _connector_put():
        with open_door():
            return await asyncio.to_thread(client.caput, "SR:T", 1)

    assert asyncio.run(_connector_put()) == "put-ok"

    errors: list[BaseException] = []

    def _raw():
        try:
            client.caput("SR:T", 2)
        except BaseException as error:
            errors.append(error)

    with open_door():
        worker = threading.Thread(target=_raw)
        worker.start()
        worker.join()
    assert len(errors) == 1 and isinstance(errors[0], ChannelWriteBlockedError)


def test_staticmethod_row_keeps_its_descriptor(client):
    _install(blocked_targets=((f"{_FAKE}.PV", ("static_put",)),))

    assert isinstance(inspect.getattr_static(client.PV, "static_put"), staticmethod)
    with open_door():
        assert client.PV("X").static_put("SR:S", 1) == "static-ok"
    with pytest.raises(ChannelWriteBlockedError) as info:
        client.PV.static_put("SR:S", 1)
    assert info.value.channel_address == "SR:S"


def test_reexported_put_refuses_under_both_spellings(monkeypatch, restore_patches):  # noqa: F811
    home = _fake_module(
        monkeypatch,
        restore_patches,
        f"{_FAKE}_home",
        """
        def caput(pvname, value):
            return "ok"
        """,
    )
    facade = _fake_module(monkeypatch, restore_patches, f"{_FAKE}_facade", "")
    facade.caput = home.caput

    _install(blocked_targets=((f"{_FAKE}_facade", ("caput",)),))

    for spelling in (facade.caput, home.caput):
        with pytest.raises(ChannelWriteBlockedError):
            spelling("SR:R", 1)
    with open_door():
        assert home.caput("SR:R", 1) == "ok"


def test_second_install_does_not_wrap_twice(client):
    rows = ((_FAKE, ("caput",)),)
    _install(blocked_targets=rows)
    first = client.caput
    _install(blocked_targets=rows)
    assert client.caput is first


def test_deferred_module_is_patched_when_imported(monkeypatch, tmp_path, restore_patches):  # noqa: F811
    package = f"{_FAKE}_late"
    (tmp_path / f"{package}.py").write_text("def caput(pvname, value):\n    return 'late-ok'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, package, raising=False)

    _install(blocked_targets=((package, ("caput",)),))
    module = __import__(package)
    restore_patches(module)

    with pytest.raises(ChannelWriteBlockedError):
        module.caput("SR:L", 1)
    with open_door():
        assert module.caput("SR:L", 1) == "late-ok"


def test_pvaccess_sweep_uses_the_armed_replacement(monkeypatch, restore_patches):  # noqa: F811
    pvaccess = _fake_module(
        monkeypatch,
        restore_patches,
        "pvaccess",
        """
        class Channel:
            def __init__(self, name):
                self._name = name

            def getName(self):
                return self._name

            def put(self, value):
                return "put-ok"

            def putDouble(self, value):
                return "double-ok"

            def parsePutGet(self, value):
                return "parse-ok"

            def get(self):
                return 3.0
        """,
    )
    _install(blocked_targets=(("pvaccess.Channel", ("put",)),))

    channel = pvaccess.Channel("SR:PVA")
    for verb in ("put", "putDouble", "parsePutGet"):
        with pytest.raises(ChannelWriteBlockedError) as info:
            getattr(channel, verb)(1.0)
        assert info.value.channel_address == "SR:PVA"
    with open_door():
        assert channel.putDouble(1.0) == "double-ok"
    assert channel.get() == 3.0


# --- pvaPy: the provider a channel was opened on decides --------------------

_PROVIDER_ROWS = (("pvaccess.Channel", ("put", "asyncPut", "parsePut")),)

_FAKE_PVACCESS = """
class ProviderType(int):
    pass

PVA = ProviderType(0)
CA = ProviderType(1)

class Channel:
    def __init__(self, name, provider=PVA):
        # As the binding: any ProviderType, a subclass included; nothing else.
        if not isinstance(provider, ProviderType):
            raise TypeError("provider must be a ProviderType")
        self._name = name

    def getName(self):
        return self._name

    def put(self, value):
        return "put-ok"

    def putDouble(self, value):
        return "double-ok"

    def asyncPut(self, value, callback, error):
        return "async-ok"

    def parsePut(self, args):
        return "parse-ok"

    def get(self):
        return 3.0
"""


@pytest.fixture
def pvaccess(monkeypatch, restore_patches):  # noqa: F811
    return _fake_module(monkeypatch, restore_patches, "pvaccess", _FAKE_PVACCESS)


def _refused(call, address):
    with pytest.raises(ChannelWriteBlockedError) as info:
        call()
    assert info.value.reason == "RAW_CLIENT_WRITE"
    assert info.value.channel_address == address


def test_a_channel_opened_on_ca_is_refused_across_the_put_family(pvaccess):
    _install(ca_provider_targets=_PROVIDER_ROWS)

    channel = pvaccess.Channel("SR:CA", pvaccess.CA)
    for call in (
        lambda: channel.put(1.0),
        lambda: channel.putDouble(1.0),
        lambda: channel.asyncPut(1.0, None, None),
        lambda: channel.parsePut(["1"]),
        lambda: pvaccess.Channel.putDouble(channel, 1.0),
    ):
        _refused(call, "SR:CA")
    with open_door():
        assert channel.putDouble(1.0) == "double-ok"
    assert channel.get() == 3.0


def test_a_channel_opened_on_pva_calls_through(pvaccess):
    _install(ca_provider_targets=_PROVIDER_ROWS)

    for channel in (pvaccess.Channel("SR:DEFAULT"), pvaccess.Channel("SR:PVA", pvaccess.PVA)):
        assert channel.put(1.0) == "put-ok"
        assert channel.putDouble(1.0) == "double-ok"
        assert channel.parsePut(["1"]) == "parse-ok"


def test_a_provider_that_only_claims_to_be_pva_is_refused(pvaccess):
    """The binding takes a subclass of its provider enum; one holding CA that
    compares equal to anything is still a CA channel."""
    _install(ca_provider_targets=_PROVIDER_ROWS)

    class Claims(pvaccess.ProviderType):
        def __eq__(self, other):
            return True

        __hash__ = int.__hash__

    _refused(lambda: pvaccess.Channel("SR:X", Claims(1)).put(1.0), "SR:X")


def test_rebinding_pva_after_the_block_changes_nothing(pvaccess):
    """The PVA value is the one the module held when it was patched."""
    _install(ca_provider_targets=_PROVIDER_ROWS)
    pvaccess.PVA = pvaccess.CA

    _refused(lambda: pvaccess.Channel("SR:X", pvaccess.CA).put(1.0), "SR:X")


def test_a_channel_built_before_the_block_is_refused(pvaccess):
    """No provider was recorded for it, so it is not trusted."""
    early = pvaccess.Channel("SR:EARLY")
    _install(ca_provider_targets=_PROVIDER_ROWS)

    _refused(lambda: early.put(1.0), "SR:EARLY")


def test_constructing_a_pva_channel_again_on_ca_revokes_it(pvaccess):
    _install(ca_provider_targets=_PROVIDER_ROWS)
    channel = pvaccess.Channel("SR:PVA")
    assert channel.put(1.0) == "put-ok"

    pvaccess.Channel.__init__(channel, "SR:NOW-CA", pvaccess.CA)
    _refused(lambda: channel.put(1.0), "SR:NOW-CA")

    # A reconstruction that fails leaves the channel untrusted too.
    pvaccess.Channel.__init__(channel, "SR:PVA")
    assert channel.put(1.0) == "put-ok"
    with pytest.raises(TypeError):
        pvaccess.Channel.__init__(channel, "SR:BAD", "not-a-provider")
    _refused(lambda: channel.put(1.0), "SR:PVA")


def test_a_subclass_inherits_the_provider_its_constructor_passes(pvaccess):
    _install(ca_provider_targets=_PROVIDER_ROWS)

    class OnCa(pvaccess.Channel):
        def __init__(self, name):
            super().__init__(name, pvaccess.CA)

    class OnPva(pvaccess.Channel):
        pass

    _refused(lambda: OnCa("SR:SUB").putDouble(1.0), "SR:SUB")
    assert OnPva("SR:SUB").putDouble(1.0) == "double-ok"


def test_equality_cannot_borrow_another_channels_provider(pvaccess):
    """A channel is trusted by identity, so a subclass that compares and hashes
    equal to a PVAccess channel is still refused."""
    _install(ca_provider_targets=_PROVIDER_ROWS)
    trusted = pvaccess.Channel("SR:PVA")

    class Impostor(pvaccess.Channel):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash(trusted)

    impostor = Impostor("SR:CA", pvaccess.CA)
    _refused(lambda: impostor.put(1.0), "SR:CA")
    assert trusted.put(1.0) == "put-ok"


@pytest.mark.usefixtures("earlier_garbage_frozen")
def test_the_record_of_a_pva_channel_does_not_keep_it_alive(pvaccess):
    """Trust is held weakly: a script that drops its channels does not leak
    them into the block, and the identity check keeps a later object that
    reuses the address from inheriting the record."""
    import gc
    import weakref

    _install(ca_provider_targets=_PROVIDER_ROWS)
    channel = pvaccess.Channel("SR:PVA")
    assert channel.put(1.0) == "put-ok"
    alive = weakref.ref(channel)
    del channel
    gc.collect()

    assert alive() is None


def test_a_provider_row_is_not_a_blocked_row(pvaccess):
    """Without the provider rows the class is left alone: the split is opt-in."""
    _install()

    assert pvaccess.Channel("SR:CA", pvaccess.CA).put(1.0) == "put-ok"


def test_a_second_install_does_not_wrap_the_constructor_twice(pvaccess):
    _install(ca_provider_targets=_PROVIDER_ROWS)
    init = pvaccess.Channel.__init__
    put = pvaccess.Channel.put
    _install(ca_provider_targets=_PROVIDER_ROWS)

    assert pvaccess.Channel.__init__ is init
    assert pvaccess.Channel.put is put
    assert pvaccess.Channel("SR:PVA").put(1.0) == "put-ok"


# --- rpc rows ---------------------------------------------------------------


def test_rpc_rows_refused_with_their_texts_when_refuse_rpc(monkeypatch, restore_patches, client):  # noqa: F811
    tango = _fake_module(
        monkeypatch,
        restore_patches,
        f"{_FAKE}_tango",
        """
        class DeviceProxy:
            def command_inout(self, name, arg=None):
                return "cmd-ok"
        """,
    )
    _install(
        rpc_targets=(
            (f"{_FAKE}.Context", ("rpc",)),
            (f"{_FAKE}_tango.DeviceProxy", ("command_inout",)),
        ),
        refuse_rpc=True,
        rpc_refusals={_FAKE: P4P_RPC_TEXT, f"{_FAKE}_tango": TANGO_COMMAND_TEXT},
    )

    with open_door():  # an rpc refusal does not consult the door
        with pytest.raises(RuntimeError) as p4p_info:
            client.Context().rpc("SR:RPC", 1)
        with pytest.raises(RuntimeError) as tango_info:
            tango.DeviceProxy().command_inout("Init")
    assert str(p4p_info.value) == P4P_RPC_TEXT
    assert str(tango_info.value) == TANGO_COMMAND_TEXT
    assert not isinstance(p4p_info.value, ChannelWriteBlockedError)


def test_rpc_refusal_prefers_the_longest_matching_key(client):
    _install(
        rpc_targets=((f"{_FAKE}.Context", ("rpc",)),),
        refuse_rpc=True,
        rpc_refusals={_FAKE: "outer", f"{_FAKE}.Context": "inner"},
    )
    with pytest.raises(RuntimeError, match="^inner$"):
        client.Context().rpc("SR:RPC", 1)


def test_rpc_rows_untouched_when_refuse_rpc_is_false(client):
    original = client.Context.rpc
    _install(
        rpc_targets=((f"{_FAKE}.Context", ("rpc",)),),
        refuse_rpc=False,
        rpc_refusals={_FAKE: P4P_RPC_TEXT},
    )
    assert client.Context.rpc is original
    assert client.Context().rpc("SR:RPC", 1) == "rpc-ok"


def test_rpc_row_without_a_refusal_text_fails_install(client):
    original = client.Context.rpc
    with pytest.raises(ValueError, match="rpc"):
        _install(
            rpc_targets=((f"{_FAKE}.Context", ("rpc",)),),
            refuse_rpc=True,
            rpc_refusals={"somewhere_else": "text"},
        )
    assert client.Context.rpc is original


def test_put_and_rpc_on_one_class_both_apply(client):
    _install(
        blocked_targets=((f"{_FAKE}.Context", ("put",)),),
        rpc_targets=((f"{_FAKE}.Context", ("rpc",)),),
        refuse_rpc=True,
        rpc_refusals={_FAKE: P4P_RPC_TEXT},
    )
    with pytest.raises(ChannelWriteBlockedError) as info:
        client.Context().put("SR:P4P", 1)
    assert info.value.channel_address == "SR:P4P"
    with pytest.raises(RuntimeError, match="rpc is not mediated"):
        client.Context().rpc("SR:P4P", 1)


# --- asyncua, the real library ----------------------------------------------


@pytest.fixture
def asyncua_rows(restore_patches):  # noqa: F811
    """The write-surface rows of asyncua, armed on the installed library."""
    pytest.importorskip("asyncua")
    import asyncua.client.client
    import asyncua.client.ua_client
    import asyncua.client.ua_session
    import asyncua.common.node

    from osprey.services.python_executor.execution.wrapper import (
        ARMED_RPC_REFUSALS,
        _armed_rows,
    )
    from osprey.services.python_executor.write_surface import _ARMED_BLOCKED, _ARMED_RPC

    restore_patches(
        asyncua,
        asyncua.common.node,
        asyncua.common.node.Node,
        asyncua.client.client,
        asyncua.client.client.Client,
        asyncua.client.ua_client,
        asyncua.client.ua_client.UaClient,
        asyncua.client.ua_session,
        asyncua.client.ua_session.UaSession,
    )

    def _own(table):
        return _armed_rows(
            {row: why for row, why in table.items() if row[0].startswith("asyncua.")}
        )

    _install(
        blocked_targets=_own(_ARMED_BLOCKED),
        rpc_targets=_own(_ARMED_RPC),
        refuse_rpc=True,
        rpc_refusals=dict(ARMED_RPC_REFUSALS),
    )
    return asyncua


class _FakeSession:
    """Stands in for the server: records what the Write service was handed."""

    def __init__(self) -> None:
        self.written: list = []

    async def write_attributes(self, nodeids, _datavalues, _attributeid=None):
        self.written.append([nodeid.to_string() for nodeid in nodeids])
        return ["Good"]


def test_asyncua_node_and_client_writes_are_refused_outside_the_door(asyncua_rows):
    asyncua = asyncua_rows
    node = asyncua.Node(None, "ns=2;s=Magnet.Q1.Current")
    for write in (node.write_value, node.set_value):
        with pytest.raises(ChannelWriteBlockedError) as info:
            asyncio.run(write(1.0))
        assert info.value.reason == "RAW_CLIENT_WRITE"
        assert info.value.channel_address == "ns=2;s=Magnet.Q1.Current"
    with pytest.raises(ChannelWriteBlockedError) as info:
        asyncio.run(asyncua.Client("opc.tcp://localhost:4840").write_values([node], [1.0]))
    assert info.value.channel_address == "ns=2;s=Magnet.Q1.Current"


def test_asyncua_service_write_calls_through_the_open_door(asyncua_rows):
    """The connector's own spelling: ``client.uaclient.write_attributes`` inside the door."""
    asyncua = asyncua_rows
    uaclient = asyncua.client.ua_client.UaClient()
    session = _FakeSession()
    uaclient.session = session
    nodeids = [asyncua.ua.NodeId.from_string("ns=2;s=Magnet.Q1.Current")]
    values = [asyncua.ua.DataValue(asyncua.ua.Variant(1.0))]

    with pytest.raises(ChannelWriteBlockedError) as info:
        asyncio.run(uaclient.write_attributes(nodeids, values))
    assert info.value.channel_address == "ns=2;s=Magnet.Q1.Current"
    assert session.written == []

    async def _connector_write():
        with open_door():
            return await uaclient.write_attributes(nodeids, values)

    assert asyncio.run(_connector_write()) == ["Good"]
    assert session.written == [["ns=2;s=Magnet.Q1.Current"]]


def test_asyncua_sync_wrapper_lands_on_the_refused_row(asyncua_rows):
    """``asyncua.sync`` has no row: it calls the asyncio method at call time."""
    from asyncua.sync import SyncNode, ThreadLoop

    node = asyncua_rows.Node(None, "ns=2;s=Magnet.Q1.Current")
    with ThreadLoop() as loop:
        with pytest.raises(ChannelWriteBlockedError) as info:
            SyncNode(loop, node).write_value(1.0)
    assert info.value.channel_address == "ns=2;s=Magnet.Q1.Current"


def test_asyncua_method_call_is_refused_with_its_text(asyncua_rows):
    node = asyncua_rows.Node(None, "ns=2;s=Magnet.Q1")
    with open_door(), pytest.raises(RuntimeError) as info:  # the door is not consulted
        asyncio.run(node.call_method("ns=2;s=Magnet.Q1.Reset"))
    assert str(info.value) == OPCUA_METHOD_TEXT
    assert not isinstance(info.value, ChannelWriteBlockedError)


# --- what armed mode leaves alone -------------------------------------------


def _escape_route_identities() -> dict[str, object]:
    return {
        "subprocess.Popen": subprocess.Popen,
        "subprocess.run": subprocess.run,
        "subprocess.call": subprocess.call,
        "subprocess.check_output": subprocess.check_output,
        "os.system": os.system,
        "os.popen": os.popen,
        "os.execv": os.execv,
        "ctypes.CDLL": ctypes.CDLL,
        "ctypes.PyDLL": ctypes.PyDLL,
        "ctypes.LibraryLoader.LoadLibrary": ctypes.LibraryLoader.LoadLibrary,
        "ctypes.LibraryLoader.__getattr__": ctypes.LibraryLoader.__getattr__,
        "ctypes.CDLL.__init__": ctypes.CDLL.__init__,
        "ctypes._dlopen": ctypes._dlopen,
        "_ctypes.dlopen": _ctypes.dlopen,
        "ctypes.CDLL.__getitem__": ctypes.CDLL.__getitem__,
    }


@pytest.mark.usefixtures("client")
def test_escape_routes_and_ctypes_are_untouched():
    before = _escape_route_identities()
    _install(
        blocked_targets=((_FAKE, ("caput",)), (f"{_FAKE}.PV", ("put",))),
        rpc_targets=((f"{_FAKE}.Context", ("rpc",)),),
        refuse_rpc=True,
        rpc_refusals={_FAKE: P4P_RPC_TEXT},
    )
    after = _escape_route_identities()
    changed = [name for name in before if after[name] is not before[name]]
    assert changed == [], f"armed mode patched {changed}"


def test_unlisted_rows_pass(client):
    _install(blocked_targets=((_FAKE, ("caput",)),))
    assert client.read("SR:X") == 1.0
    assert client.Server().post(1) == "post-ok"


def test_no_refusal_carries_the_readonly_marker(client):
    _install(
        blocked_targets=((_FAKE, ("caput",)),),
        rpc_targets=((f"{_FAKE}.Context", ("rpc",)),),
        refuse_rpc=True,
        rpc_refusals={_FAKE: P4P_RPC_TEXT},
    )
    with pytest.raises(ChannelWriteBlockedError) as put_info:
        client.caput("SR:M", 1)
    with pytest.raises(RuntimeError) as rpc_info:
        client.Context().rpc("SR:M", 1)
    assert P4P_RPC_TEXT in str(rpc_info.value)
    messages = [str(put_info.value), str(rpc_info.value)]
    assert all(READONLY_REFUSAL_MARKER not in message for message in messages), messages


# --- without osprey_connectors ----------------------------------------------


def _hide_connectors(monkeypatch):
    for name in list(sys.modules):
        if name == "osprey_connectors" or name.startswith("osprey_connectors."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "osprey_connectors", None)


def test_without_connectors_refusal_is_a_stdlib_runtime_error(client, monkeypatch):
    _install(blocked_targets=((_FAKE, ("caput",)),))

    # Scoped: the suite's own teardown imports osprey_connectors.
    with monkeypatch.context() as hidden, pytest.raises(RuntimeError) as info:
        _hide_connectors(hidden)
        client.caput("SR:NC", 1)
    assert type(info.value) is RuntimeError
    assert RAW_CLIENT_WRITE_MARKER in str(info.value)
    assert "SR:NC" in str(info.value)
    assert client.calls == []


def test_source_runs_in_a_private_namespace_without_osprey(client, monkeypatch):
    """The executor's spelling: exec the source into a dict, then call install."""
    source = Path(raw_put_block.__file__).read_text(encoding="utf-8")
    # Scoped: the suite's own teardown imports osprey_connectors.
    with monkeypatch.context() as hidden:
        for name in list(sys.modules):
            if name == "osprey" or name.startswith("osprey."):
                hidden.setitem(sys.modules, name, None)
        _hide_connectors(hidden)

        namespace: dict = {}
        exec(compile(source, "osprey/runtime/raw_put_block.py", "exec"), namespace)
        namespace["install"](
            "armed",
            blocked_targets=((_FAKE, ("caput",)),),
            rpc_targets=(),
            refuse_rpc=False,
            marker="custom marker text",
            rpc_refusals={},
        )
        with pytest.raises(RuntimeError, match="custom marker text") as info:
            client.caput("SR:NS", 1)
    assert type(info.value) is RuntimeError


def test_module_scope_imports_neither_write_surface_nor_errors():
    tree = ast.parse(Path(raw_put_block.__file__).read_text(encoding="utf-8"))
    top_level = [node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)]
    names = set()
    for node in top_level:
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        else:
            names.update(alias.name for alias in node.names)
    assert not any(name.startswith(("osprey", "write_surface")) for name in names), names
    source = Path(raw_put_block.__file__).read_text(encoding="utf-8")
    assert "write_surface" not in "".join(
        line for line in source.splitlines() if line.lstrip().startswith(("import", "from"))
    )


# --- contract ---------------------------------------------------------------


def test_armed_rejects_the_readonly_keywords():
    with pytest.raises(TypeError):
        raw_put_block.install("armed", eager_targets=(), deferred_targets=(), refusal="x")


@pytest.mark.parametrize("mode", ["readonly", "no_client"])
def test_a_mode_without_a_client_rejects_the_armed_keywords(mode):
    with pytest.raises(TypeError):
        raw_put_block.install(
            mode,
            blocked_targets=(),
            rpc_targets=(),
            refuse_rpc=False,
            marker="x",
            rpc_refusals={},
        )


_NO_CLIENT_KEYWORDS = {
    "denied_packages": (),
    "library_names": (),
    "library_symbols": (),
    "loader_targets": (),
    "marker": "x",
}


def test_armed_rejects_the_no_client_keywords():
    with pytest.raises(TypeError):
        raw_put_block.install("armed", **_NO_CLIENT_KEYWORDS)


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="unknown raw-put block mode"):
        raw_put_block.install("readwrite", blocked_targets=())


@pytest.mark.parametrize("marker", ["", None])
def test_armed_requires_a_marker(marker):
    with pytest.raises(ValueError, match="marker"):
        _install(marker=marker)


# --- address derivation -----------------------------------------------------


class _Named:
    def __init__(self, **attrs):
        vars(self).update(attrs)


def test_address_from_epics_ca_chid(monkeypatch):
    ca = ModuleType("epics.ca")
    ca.name = lambda chid: {7: "SR:CHID"}[chid]
    monkeypatch.setitem(sys.modules, "epics.ca", ca)
    derive = raw_put_block._derive_address
    assert derive("epics.ca", "put", (7, 1.0), {}) == "SR:CHID"
    assert derive("epics.ca", "sg_put", ("gid", 7, 1.0), {}) == "SR:CHID"


def test_address_from_cadef_chid(monkeypatch):
    cadef = ModuleType("epicscorelibs.ca.cadef")
    cadef.ca_name = lambda chid: b"SR:CADEF"
    monkeypatch.setitem(sys.modules, "epicscorelibs.ca.cadef", cadef)
    derive = raw_put_block._derive_address
    assert derive("epicscorelibs.ca.cadef", "ca_array_put", (6, 1, 9, None), {}) == "SR:CADEF"
    assert (
        derive("epicscorelibs.ca.cadef", "ca_array_put_callback", (6, 1, 9, None, None, None), {})
        == "SR:CADEF"
    )


@pytest.mark.parametrize(
    ("dotted", "attr", "args", "kwargs", "expected"),
    [
        ("epics", "caput", ("SR:A", 1), {}, "SR:A"),
        ("epics", "caput", (), {"pvname": "SR:KW", "value": 1}, "SR:KW"),
        ("epics", "caput_many", (["SR:A", "SR:B"], [1, 2]), {}, "SR:A, SR:B"),
        ("epics.PV", "put", (_Named(pvname="SR:PV"), 1), {}, "SR:PV"),
        ("aioca", "caput", ("SR:AIO", 1), {}, "SR:AIO"),
        ("p4p.client.thread.Context", "put", (_Named(name="pva"), "SR:P4P", 1), {}, "SR:P4P"),
        (
            "p4p.client.thread.Context",
            "put",
            (_Named(name="pva"), ["SR:X", "SR:Y"], [1, 2]),
            {},
            "SR:X, SR:Y",
        ),
        ("caproto.sync.client", "write", ("SR:CAP", 1), {}, "SR:CAP"),
        ("caproto.threading.client.PV", "write", (_Named(name="SR:CPV"), 1), {}, "SR:CPV"),
        (
            "caproto.threading.client.Batch",
            "write",
            (_Named(), _Named(name="SR:BAT"), 1),
            {},
            "SR:BAT",
        ),
        ("pvaccess.Channel", "put", (_Named(getName=lambda: "SR:PVA"), 1), {}, "SR:PVA"),
        ("pvaccess.MultiChannel", "putAsDoubleArray", (object(), [1.0]), {}, "<unknown>"),
        ("pvaccess.CaIoc", "putField", (object(), "SR:REC", 1.0), {}, "SR:REC"),
        ("pvaccess.CaIoc", "iocInit", (object(),), {}, "<unknown>"),
        ("doocs4py", "set", ("XFEL/MAG/Q1/CURRENT", 1), {}, "XFEL/MAG/Q1/CURRENT"),
        (
            "tango.DeviceProxy",
            "write_attribute",
            (_Named(dev_name=lambda: "sys/mag/1"), "current", 1),
            {},
            "sys/mag/1/current",
        ),
        (
            "tango.DeviceProxy",
            "write_attribute",
            (_Named(dev_name=lambda: "sys/mag/1"), _Named(name="voltage"), 1),
            {},
            "sys/mag/1/voltage",
        ),
        (
            "tango.AttributeProxy",
            "write",
            (_Named(name=lambda: "sys/mag/1/current"), 1),
            {},
            "sys/mag/1/current",
        ),
        (
            "tango.Group",
            "write_attribute",
            (_Named(get_name=lambda: "magnets"), "current", 1),
            {},
            "magnets/current",
        ),
        (
            "asyncua.Node",
            "write_value",
            (_Named(nodeid=_Named(to_string=lambda: "ns=2;s=Magnet.Q1.Current")), 1.0),
            {},
            "ns=2;s=Magnet.Q1.Current",
        ),
        (
            "asyncua.Client",
            "write_values",
            (
                object(),
                [
                    _Named(nodeid=_Named(to_string=lambda: "ns=2;s=A")),
                    _Named(nodeid=_Named(to_string=lambda: "ns=2;s=B")),
                ],
                [1, 2],
            ),
            {},
            "ns=2;s=A, ns=2;s=B",
        ),
        (
            "asyncua.client.ua_client.UaClient",
            "write_attributes",
            (object(), [_Named(to_string=lambda: "nsu=urn:plant;s=Q1")], [1.0]),
            {},
            "nsu=urn:plant;s=Q1",
        ),
        (
            "asyncua.client.ua_session.UaSession",
            "write",
            (
                object(),
                _Named(NodesToWrite=[_Named(NodeId=_Named(to_string=lambda: "ns=3;i=1001"))]),
            ),
            {},
            "ns=3;i=1001",
        ),
        ("asyncua.client.ua_session.UaSession", "add_nodes", (object(), []), {}, "<unknown>"),
        (
            "opcua.Node",
            "set_value",
            (_Named(nodeid=_Named(to_string=lambda: "ns=2;s=Legacy")), 1.0),
            {},
            "ns=2;s=Legacy",
        ),
        ("epics", "caput", (), {}, "<unknown>"),
        ("epics", "caput", (object(), 1), {}, "<unknown>"),
        ("epics.PV", "put", (object(), 1), {}, "<unknown>"),
        ("epics.ca", "put", (7, 1), {}, "<unknown>"),
    ],
)
def test_address_derivation(dotted, attr, args, kwargs, expected, monkeypatch):
    monkeypatch.delitem(sys.modules, "epics.ca", raising=False)
    assert raw_put_block._derive_address(dotted, attr, args, kwargs) == expected
