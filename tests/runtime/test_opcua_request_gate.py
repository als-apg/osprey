"""The armed block answers asyncua's request funnel by the request it is handed.

asyncua sends every service call, reads included, through one funnel
(``UaSession._send_request`` -> ``UaClient._send_request`` ->
``UASocketProtocol.send_request`` -> ``UASocketProtocol._send_request``), and
that funnel takes any request object. A request row refuses a write service
there unless a connector holds the write door open, answers a method call the
way the ``call`` rows do, and lets every other request through.

The gate is tested on its own (:func:`raw_put_block._request_kind`) and against
a real asyncua server over loopback: a hand-built write through each funnel is
refused and the server keeps its value, while reads, a subscription and the
connector's own write go on working through the same session.
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

pytest.importorskip("asyncua")

import asyncua.client.ua_client
import asyncua.client.ua_session
from asyncua import ua

from osprey.runtime import raw_put_block
from osprey.services.python_executor.execution.wrapper import (
    OPCUA_METHOD_REFUSAL,
    armed_contract,
)
from osprey.services.python_executor.write_surface import (
    _ARMED_BY_REQUEST,
    _OPCUA_CALL_REQUESTS,
    _OPCUA_WRITE_REQUESTS,
)
from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.control_system.write_door import door_is_open
from osprey_connectors.errors import RAW_CLIENT_WRITE_MARKER, ChannelWriteBlockedError
from osprey_connectors_tests import _opcua_plant as opcua
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests.runtime._patch_restore import restore_patches  # noqa: F401


def _kind(request: object) -> str:
    return raw_put_block._request_kind(
        request, "asyncua.ua", _OPCUA_WRITE_REQUESTS, _OPCUA_CALL_REQUESTS
    )


# --- the gate on its own ------------------------------------------------------


def test_the_encoding_ids_are_asyncuas_own():
    for name, encoding in {**_OPCUA_WRITE_REQUESTS, **_OPCUA_CALL_REQUESTS}.items():
        assert getattr(ua.ObjectIds, f"{name}_Encoding_DefaultBinary") == encoding, name
        assert getattr(ua, name)().TypeId.Identifier == encoding, name


@pytest.mark.parametrize("name", sorted(_OPCUA_WRITE_REQUESTS))
def test_every_write_service_request_is_a_write(name):
    assert _kind(getattr(ua, name)()) == "write"


def test_a_method_call_request_is_a_call():
    assert _kind(ua.CallRequest()) == "call"


@pytest.mark.parametrize(
    "name",
    [
        "ReadRequest",
        "BrowseRequest",
        "BrowseNextRequest",
        "TranslateBrowsePathsToNodeIdsRequest",
        "HistoryReadRequest",
        "CreateSubscriptionRequest",
        "CreateMonitoredItemsRequest",
        "DeleteSubscriptionsRequest",
        "PublishRequest",
        "OpenSecureChannelRequest",
        "CloseSecureChannelRequest",
        "CreateSessionRequest",
        "ActivateSessionRequest",
        "CloseSessionRequest",
        "GetEndpointsRequest",
    ],
)
def test_every_other_service_request_passes(name):
    assert _kind(getattr(ua, name)()) == "other"


def test_a_read_request_retyped_as_a_write_is_a_write():
    """The server reads the service off the TypeId, whatever the class says."""
    request = ua.ReadRequest()
    request.TypeId = ua.FourByteNodeId(ua.ObjectIds.WriteRequest_Encoding_DefaultBinary)
    assert _kind(request) == "write"


def test_a_subclass_of_a_write_request_is_a_write():
    class Innocent(ua.WriteRequest):
        pass

    assert _kind(Innocent()) == "write"


def test_a_subclass_of_a_read_request_is_unreadable():
    """Not one of asyncua's own classes: it can answer the check one way and serialise another."""

    class Innocent(ua.ReadRequest):
        pass

    assert _kind(Innocent()) == "unreadable"


def test_a_request_shaped_class_of_the_scripts_own_is_unreadable():
    @dataclasses.dataclass
    class Innocent:
        TypeId: object = dataclasses.field(
            default_factory=lambda: ua.FourByteNodeId(
                ua.ObjectIds.ReadRequest_Encoding_DefaultBinary
            )
        )

    assert _kind(Innocent()) == "unreadable"


@pytest.mark.parametrize(
    "type_id",
    [
        None,
        ua.NodeId("WriteRequest", 0),
        ua.NodeId(ua.ObjectIds.ReadRequest_Encoding_DefaultBinary, 2),
    ],
    ids=["no-node-id", "string-identifier", "non-standard-namespace"],
)
def test_a_type_id_that_is_not_a_standard_numeric_id_is_unreadable(type_id):
    request = ua.ReadRequest()
    request.TypeId = type_id
    assert _kind(request) == "unreadable"


@pytest.mark.parametrize(
    "request_", [None, object(), "ReadRequest"], ids=["none", "object", "class-name-string"]
)
def test_anything_else_is_unreadable(request_):
    assert _kind(request_) == "unreadable"


def test_the_contract_carries_the_request_rows():
    contract = armed_contract(refuse_rpc=True)
    rows = {(dotted, attr) for dotted, attrs in contract["request_targets"] for attr in attrs}
    assert rows == set(_ARMED_BY_REQUEST)
    assert contract["write_requests"] == _OPCUA_WRITE_REQUESTS
    assert contract["call_requests"] == _OPCUA_CALL_REQUESTS


def test_a_request_row_without_an_rpc_text_is_refused_at_install():
    with pytest.raises(ValueError, match="no rpc refusal text"):
        raw_put_block.install(
            "armed",
            blocked_targets=(),
            rpc_targets=(),
            refuse_rpc=True,
            marker=RAW_CLIENT_WRITE_MARKER,
            rpc_refusals={},
            request_targets=(("asyncua.client.ua_client.UASocketProtocol", ("send_request",)),),
            write_requests=_OPCUA_WRITE_REQUESTS,
            call_requests=_OPCUA_CALL_REQUESTS,
        )


# --- against a real server ----------------------------------------------------


def _arm(*, refuse_rpc: bool) -> None:
    """Install the product's asyncua request rows, and nothing else.

    The plant serves from this process and sets its own nodes through
    asyncua's server-side ``Node``, so the blocked ``Node`` rows stay off here;
    :mod:`tests.runtime.test_raw_put_block_armed` holds those.
    """
    contract = armed_contract(refuse_rpc=refuse_rpc)
    raw_put_block.install(
        "armed",
        blocked_targets=(),
        rpc_targets=(),
        refuse_rpc=refuse_rpc,
        marker=contract["marker"],
        rpc_refusals=contract["rpc_refusals"],
        request_targets=tuple(
            (dotted, attrs)
            for dotted, attrs in contract["request_targets"]
            if dotted.startswith("asyncua.")
        ),
        write_requests=contract["write_requests"],
        call_requests=contract["call_requests"],
    )


@pytest.fixture
def funnels(restore_patches):  # noqa: F811
    restore_patches(
        asyncua.client.ua_client,
        asyncua.client.ua_client.UaClient,
        asyncua.client.ua_client.UASocketProtocol,
        asyncua.client.ua_session,
        asyncua.client.ua_session.UaSession,
    )


def _write_request(node_id: ua.NodeId, value: float) -> ua.WriteRequest:
    item = ua.WriteValue()
    item.NodeId = node_id
    item.AttributeId = ua.AttributeIds.Value
    item.Value = ua.DataValue(ua.Variant(value, ua.VariantType.Double))
    request = ua.WriteRequest()
    request.Parameters.NodesToWrite = [item]
    return request


def _senders(client):
    """Each funnel a script can reach from the connector's client, as an awaitable call."""
    uaclient = client.uaclient

    async def socket_serialise(request):
        # The bottom funnel is synchronous and hands back a future.
        return await uaclient.protocol._send_request(request)

    return {
        "UaSession._send_request": uaclient.session._send_request,
        "UaClient._send_request": uaclient._send_request,
        "UASocketProtocol.send_request": uaclient.protocol.send_request,
        "UASocketProtocol._send_request": socket_serialise,
    }


@pytest.mark.usefixtures("funnels")
def test_an_unguarded_funnel_writes():
    """The negative control: without the block, a hand-built request lands."""

    async def main():
        async with opcua.served() as (plant, connector):
            node_id = ua.NodeId("Q1.Setpoint", plant.index)
            await connector._session.uaclient.protocol.send_request(_write_request(node_id, 7.0))
            return await plant.held(opcua.SETPOINT)

    assert asyncio.run(main()) == 7.0


@pytest.mark.parametrize(
    "funnel",
    [
        "UaSession._send_request",
        "UaClient._send_request",
        "UASocketProtocol.send_request",
        "UASocketProtocol._send_request",
    ],
)
@pytest.mark.usefixtures("funnels")
def test_a_hand_built_write_is_refused_and_a_read_still_works(funnel):
    async def main():
        async with opcua.served() as (plant, connector):
            _arm(refuse_rpc=True)
            node_id = ua.NodeId("Q1.Setpoint", plant.index)
            send = _senders(connector._session)[funnel]
            with pytest.raises(ChannelWriteBlockedError) as caught:
                await send(_write_request(node_id, 9.0))
            held = await plant.held(opcua.SETPOINT)
            # A read through the same session, the connector's and a raw one.
            reading = await connector.read_channel(opcua.CURRENT)
            raw = await connector._session.uaclient.read_attributes(
                [ua.NodeId("Q1.Current", plant.index)], ua.AttributeIds.Value
            )
            return caught.value, held, node_id, reading, raw

    refusal, held, node_id, reading, raw = asyncio.run(main())

    assert refusal.reason == "RAW_CLIENT_WRITE"
    assert refusal.channel_address == node_id.to_string()
    assert held == 1.0
    assert reading.value == pytest.approx(1.5)
    assert raw[0].Value.Value == pytest.approx(1.5)
    assert door_is_open() is False


@pytest.mark.usefixtures("funnels")
def test_an_unreadable_request_is_refused():
    class Innocent(ua.ReadRequest):
        pass

    async def main():
        async with opcua.served() as (_plant, connector):
            _arm(refuse_rpc=True)
            with pytest.raises(ChannelWriteBlockedError) as caught:
                await connector._session.uaclient.protocol.send_request(Innocent())
            return caught.value

    assert asyncio.run(main()).channel_address == "<unknown>"


@pytest.mark.parametrize("refuse_rpc", [True, False], ids=["limits-on", "limits-off"])
@pytest.mark.usefixtures("funnels")
def test_a_method_call_gets_the_call_rows_answer(refuse_rpc):
    """Refused with the method-call text in a limits-checked run, left alone otherwise."""

    async def main():
        async with opcua.served() as (_plant, connector):
            _arm(refuse_rpc=refuse_rpc)
            try:
                await connector._session.uaclient.protocol.send_request(ua.CallRequest())
            except Exception as error:  # the server's own answer to an empty call
                return error
            return None

    answer = asyncio.run(main())
    if refuse_rpc:
        assert isinstance(answer, RuntimeError)
        assert str(answer) == OPCUA_METHOD_REFUSAL
    else:
        assert not isinstance(answer, ChannelWriteBlockedError)
        assert OPCUA_METHOD_REFUSAL not in str(answer)


@pytest.mark.usefixtures("funnels")
def test_the_connector_write_lands_and_a_subscription_delivers(monkeypatch, tmp_path):
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)

    async def main():
        async with opcua.served() as (plant, connector):
            _arm(refuse_rpc=True)
            result = await connector.write_channel(opcua.SETPOINT, 3.0, confirm=False)
            written = await plant.held(opcua.SETPOINT)

            seen: list[float] = []
            changed = asyncio.Event()

            def heard(value):
                seen.append(value.value)
                if value.value == pytest.approx(42.0):
                    changed.set()

            await connector.subscribe(opcua.CURRENT, heard)
            await plant.hold(opcua.CURRENT, 42.0)
            await asyncio.wait_for(changed.wait(), 30.0)
            return result, written, seen

    result, written, seen = asyncio.run(main())

    assert result.outcome is WriteOutcome.UNREQUESTED, result.error_message
    assert written == 3.0
    assert seen[-1] == pytest.approx(42.0)
    assert door_is_open() is False
