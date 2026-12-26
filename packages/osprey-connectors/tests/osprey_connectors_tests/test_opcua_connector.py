"""
Tests for OPCUAConnector against a real OPC UA server.

asyncua ships a server beside its client, so nothing here is a fake driver:
each test opens a session over loopback to a server started for it. What the
connector reads, the type it sends a value as and what a refused write looks
like are therefore the protocol's own answers.
"""

import asyncio
from contextlib import ExitStack
from datetime import UTC
from unittest.mock import MagicMock, patch

import pytest
from asyncua import Server, ua
from asyncua.crypto.cert_gen import setup_self_signed_certificate
from asyncua.server.user_managers import User, UserManager, UserRole
from cryptography.x509.oid import ExtendedKeyUsageOID

from osprey_connectors.control_system._base import ChannelValue, WriteOutcome
from osprey_connectors.control_system._limits_validator import (
    ChannelLimitsConfig,
    LimitsValidator,
)
from osprey_connectors.control_system._opcua_connector import (
    OPCUAConnector,
    _read_security,
    _split_address,
    _typed,
)
from osprey_connectors.errors import (
    ChannelLimitsViolationError,
    ChannelUnreachableError,
    ConnectorUnavailableError,
)
from osprey_connectors.ipc import _frames as frames
from osprey_connectors_tests._harness._ports import reserved_port
from osprey_connectors_tests._opcua_plant import (
    CURRENT,
    MISSING,
    MODE,
    MODULE,
    NAMESPACE,
    NO_SECURITY,
    SETPOINT,
    TEMPERATURE,
    VALVE,
    WAVEFORM,
    Plant,
    connected,
    quiet_asyncua,
)
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config


@pytest.fixture(autouse=True)
def _quiet_asyncua():
    quiet_asyncua()


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch, tmp_path):
    """The login's switch on, as in every write-path test of the package."""
    return arm_switch(monkeypatch, tmp_path / "armed-data")


@pytest.fixture
async def plant():
    served = Plant()
    await served.start()
    yield served
    await served.stop()


@pytest.fixture
async def connector(plant):
    with (
        patch(f"{MODULE}.get_facility_timezone", return_value=UTC),
        patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
    ):
        opcua = await connected(plant)
        yield opcua
        await opcua.disconnect()


async def _until(condition, seconds: float = 30.0) -> None:
    """Wait until *condition* holds; fail the test when it never does.

    The bound is for a condition that is expected to hold, so it is long enough
    for a loaded host.
    """
    deadline = asyncio.get_running_loop().time() + seconds
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "condition never held"
        await asyncio.sleep(0.02)


# --------------------------------------------------------------------------------------
# The connector block
# --------------------------------------------------------------------------------------


class TestConnectorBlock:
    @pytest.mark.parametrize(
        ("block", "names"),
        [
            ({"security": NO_SECURITY}, "control_system.connector.opcua.url"),
            ({"url": "https://plc:4840", "security": NO_SECURITY}, "opc.tcp://"),
            ({"url": "opc.tcp://plc:4840"}, "security`.policy is required"),
            (
                {"url": "opc.tcp://plc:4840", "security": NO_SECURITY, "timeout": 2},
                "timeout_s",
            ),
            (
                {
                    "url": "opc.tcp://plc:4840",
                    "security": NO_SECURITY,
                    "auth": {"token_env": "PLC_TOKEN"},
                },
                "auth",
            ),
            (
                {
                    "url": "opc.tcp://plc:4840",
                    "security": NO_SECURITY,
                    "auth": {"username": "osprey", "password": "hunter2"},
                },
                "never written in config",
            ),
        ],
        ids=["no-url", "not-opc-tcp", "no-security", "old-timeout", "token-login", "secret"],
    )
    async def test_a_block_that_breaks_its_shape_is_refused_before_any_session(self, block, names):
        with (
            patch(f"{MODULE}.LimitsValidator.from_config", return_value=None),
            pytest.raises(ValueError, match=names),
        ):
            await OPCUAConnector().connect(block)

    @pytest.mark.parametrize(
        ("security", "names"),
        [
            (None, "policy is required"),
            ({"policy": "basic128rsa15"}, "security.policy"),
            ({"policy": "none", "mode": "sign"}, "security.mode` has no meaning"),
            ({"policy": "basic256sha256"}, "security.mode"),
            ({"policy": "basic256sha256", "mode": "sign"}, "security.certificate"),
            (
                {"policy": "basic256sha256", "mode": "sign", "certificate": "c.der"},
                "security.private_key",
            ),
            ({"policy": "none", "verify": False}, "security.verify"),
        ],
    )
    def test_the_security_policy_is_stated_never_defaulted(self, security, names):
        with pytest.raises(ValueError, match=names):
            _read_security(security)

    def test_a_secured_block_reads_as_written(self):
        security = _read_security(
            {
                "policy": "basic256sha256",
                "mode": "sign_and_encrypt",
                "certificate": "/etc/opcua/client.der",
                "private_key": "/etc/opcua/client.pem",
                "server_certificate": "/etc/opcua/server.der",
                "private_key_password_env": "OPCUA_KEY_PASSWORD",
            }
        )
        assert security.policy == "basic256sha256"
        assert security.mode == "sign_and_encrypt"
        assert str(security.server_certificate) == "/etc/opcua/server.der"
        assert security.private_key_password_env == "OPCUA_KEY_PASSWORD"

    def test_a_policy_without_the_server_certificate_is_refused(self):
        """An encrypted session to an unnamed server is encrypted to whoever answers."""
        with pytest.raises(ValueError, match="security.server_certificate` is required"):
            _read_security(
                {
                    "policy": "basic256sha256",
                    "mode": "sign_and_encrypt",
                    "certificate": "/etc/opcua/client.der",
                    "private_key": "/etc/opcua/client.pem",
                }
            )

    async def test_a_server_that_does_not_answer_is_an_unavailable_connector(self):
        with (
            reserved_port() as port,
            patch(f"{MODULE}.LimitsValidator.from_config", return_value=None),
            pytest.raises(ConnectorUnavailableError, match="opc.tcp://127.0.0.1"),
        ):
            await OPCUAConnector().connect(
                {
                    "url": f"opc.tcp://127.0.0.1:{port}",
                    "security": NO_SECURITY,
                    "timeout_s": 1.0,
                }
            )

    async def test_an_unset_password_variable_is_an_unavailable_connector(self, plant, monkeypatch):
        monkeypatch.delenv("OPCUA_TEST_PASSWORD", raising=False)
        with pytest.raises(ConnectorUnavailableError, match="OPCUA_TEST_PASSWORD"):
            await connected(
                plant, auth={"username": "osprey", "password_env": "OPCUA_TEST_PASSWORD"}
            )


# --------------------------------------------------------------------------------------
# A secured session
# --------------------------------------------------------------------------------------


class _OneUser(UserManager):
    """Lets in the one login the secured tests use."""

    def get_user(self, iserver, username=None, password=None, certificate=None):  # noqa: ARG002 - asyncua's UserManager fixes this signature
        if (username, password) == ("osprey", "s3cret"):
            return User(role=UserRole.User)
        return None


async def _mint(directory, name: str, uri: str) -> tuple[str, str]:
    """A self-signed application certificate and its key, as files."""
    key, certificate = directory / f"{name}-key.pem", directory / f"{name}-cert.der"
    await setup_self_signed_certificate(
        key,
        certificate,
        uri,
        "127.0.0.1",
        [ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH],
        {"commonName": name},
    )
    return str(certificate), str(key)


class TestSecuredSession:
    @pytest.fixture
    async def secured(self, tmp_path, monkeypatch):
        """A server that takes only signed and encrypted sessions from a known login."""
        server_certificate, server_key = await _mint(tmp_path, "server", "urn:osprey:test:server")
        certificate, key = await _mint(tmp_path, "client", "urn:osprey:test:client")
        held = ExitStack()
        url = f"opc.tcp://127.0.0.1:{held.enter_context(reserved_port())}"

        server = Server(user_manager=_OneUser())
        await server.init()
        server.set_endpoint(url)
        await server.set_application_uri("urn:osprey:test:server")
        server.set_security_policy([ua.SecurityPolicyType.Basic256Sha256_SignAndEncrypt])
        await server.load_certificate(server_certificate)
        await server.load_private_key(server_key)
        index = await server.register_namespace(NAMESPACE)
        await server.nodes.objects.add_variable(ua.NodeId("Q1.Current", index), "Current", 1.5)
        await server.start()

        monkeypatch.setenv("OPCUA_TEST_PASSWORD", "s3cret")
        block = {
            "url": url,
            "timeout_s": 30.0,
            "security": {
                "policy": "basic256sha256",
                "mode": "sign_and_encrypt",
                "certificate": certificate,
                "private_key": key,
                "server_certificate": server_certificate,
            },
            "auth": {"username": "osprey", "password_env": "OPCUA_TEST_PASSWORD"},
        }
        try:
            yield block
        finally:
            await server.stop()
            held.close()

    async def test_a_signed_and_encrypted_session_with_a_login_reads(self, secured):
        connector = OPCUAConnector()
        with (
            patch(f"{MODULE}.LimitsValidator.from_config", return_value=None),
            patch(f"{MODULE}.get_facility_timezone", return_value=UTC),
        ):
            await connector.connect(secured)
            try:
                reading = await connector.read_channel(CURRENT)
                # The session announces the URI its certificate carries.
                assert connector._session.application_uri == "urn:osprey:test:client"
            finally:
                await connector.disconnect()

        assert reading.value == pytest.approx(1.5)

    async def test_a_wrong_password_opens_no_session(self, secured, monkeypatch):
        monkeypatch.setenv("OPCUA_TEST_PASSWORD", "guess")
        with (
            patch(f"{MODULE}.LimitsValidator.from_config", return_value=None),
            pytest.raises(ConnectorUnavailableError, match="failed to open a session"),
        ):
            await OPCUAConnector().connect(secured)

    async def test_an_unsecured_session_is_not_taken_by_a_secured_server(self, secured):
        block = {"url": secured["url"], "security": NO_SECURITY, "timeout_s": 5.0}
        with (
            patch(f"{MODULE}.LimitsValidator.from_config", return_value=None),
            pytest.raises(ConnectorUnavailableError),
        ):
            await OPCUAConnector().connect(block)


# --------------------------------------------------------------------------------------
# Addresses
# --------------------------------------------------------------------------------------


class TestAddresses:
    @pytest.mark.parametrize(
        ("address", "namespace", "identifier"),
        [
            ("ns=2;s=Q1.Current", 2, "s=Q1.Current"),
            ("  ns=2;s=Q1.Current ", 2, "s=Q1.Current"),
            ("nsu=urn:plant:magnets;s=Q1.Current", "urn:plant:magnets", "s=Q1.Current"),
            ("i=2258", 0, "i=2258"),
            ("ns=3;i=1001", 3, "i=1001"),
            ("ns=2;s=Name;with;semicolons", 2, "s=Name;with;semicolons"),
            (
                "ns=2;g=09087e75-8e5e-499b-954f-f2a9603db28a",
                2,
                "g=09087e75-8e5e-499b-954f-f2a9603db28a",
            ),
        ],
    )
    def test_a_node_id_splits_into_namespace_and_identifier(self, address, namespace, identifier):
        assert _split_address(address) == (namespace, identifier)

    @pytest.mark.parametrize("address", ["", "Q1.Current", "ns=two;s=X", "ns=2;x=X", "ns=2;i=abc"])
    def test_what_is_not_a_node_id_is_refused(self, address):
        with pytest.raises(ValueError, match="Invalid OPC UA channel address"):
            _split_address(address)

    async def test_a_namespace_uri_and_its_index_name_one_channel(self, connector, plant):
        by_index = f"ns={plant.index};s=Q1.Current"
        assert connector.channel_key(CURRENT) == connector.channel_key(by_index)
        assert connector.channel_key(f"  {by_index} ") == connector.channel_key(by_index)

    async def test_an_address_that_cannot_be_resolved_keeps_its_spelling(self, connector):
        assert connector.channel_key(" not a node ") == "not a node"
        assert connector.channel_key("nsu=urn:nowhere;s=X") == "nsu=urn:nowhere;s=X"


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


class TestReading:
    async def test_a_reading_carries_value_time_and_a_healthy_status(self, connector):
        reading = await connector.read_channel(CURRENT)

        assert isinstance(reading, ChannelValue)
        assert reading.value == pytest.approx(1.5)
        assert reading.timestamp.tzinfo is UTC
        assert reading.metadata.alarm_status == "NO_ALARM"
        assert reading.metadata.alarm_severity == 0
        assert reading.metadata.raw_metadata["data_type"] == "Float"

    async def test_the_index_form_reads_the_same_node(self, connector, plant):
        reading = await connector.read_channel(f"ns={plant.index};s=Q1.Current")
        assert reading.value == pytest.approx(1.5)

    async def test_an_analog_item_reports_its_unit_and_range(self, connector):
        metadata = await connector.get_metadata(CURRENT)

        assert metadata.units == "A"
        assert (metadata.display_low, metadata.display_high) == (0.0, 200.0)
        assert metadata.writable is True

    async def test_a_plain_variable_reports_no_unit_and_no_range(self, connector):
        metadata = await connector.get_metadata(TEMPERATURE)

        assert metadata.units == ""
        assert metadata.display_low is None and metadata.display_high is None
        assert metadata.enum_labels is None
        assert metadata.writable is False

    async def test_a_node_with_states_reports_the_label_of_its_reading(self, connector):
        reading = await connector.read_channel(VALVE)

        assert reading.value == 0
        assert reading.metadata.enum_labels == ["Closed", "Open"]
        assert reading.metadata.enum_label == "Closed"

    async def test_an_array_reads_as_a_list(self, connector):
        assert (await connector.read_channel(WAVEFORM)).value == [1.0, 2.0, 3.0]

    async def test_a_node_the_server_does_not_have_is_unreachable(self, connector):
        with pytest.raises(ChannelUnreachableError, match="BadNodeIdUnknown") as raised:
            await connector.read_channel(MISSING)
        assert MISSING in str(raised.value)
        assert await connector.validate_channel(MISSING) is False

    async def test_a_namespace_the_server_does_not_have_is_unreachable(self, connector):
        with pytest.raises(ChannelUnreachableError, match="namespace"):
            await connector.read_channel("nsu=urn:nowhere;s=Q1.Current")

    async def test_an_address_that_is_no_node_id_is_a_value_error(self, connector):
        with pytest.raises(ValueError, match="Invalid OPC UA channel address"):
            await connector.read_channel("Q1.Current")

    async def test_a_batch_is_one_read_request_and_omits_what_failed(self, connector):
        requests = []
        read_attributes = connector._session.uaclient.read_attributes

        async def counted(node_ids, attribute):
            requests.append(len(node_ids))
            return await read_attributes(node_ids, attribute)

        # Described once, so the batch below is the value request alone.
        for address in (CURRENT, MODE, TEMPERATURE):
            await connector.read_channel(address)
        with patch.object(connector._session.uaclient, "read_attributes", counted):
            values = await connector.read_multiple_channels(
                [CURRENT, MODE, MISSING, "not a node", TEMPERATURE]
            )

        assert sorted(values) == sorted([CURRENT, MODE, TEMPERATURE])
        assert values[MODE].value == 2
        assert requests[0] == 4  # the three served nodes and the missing one, together

    async def test_a_read_that_outlives_its_bound_names_the_channel(self, connector):
        async def never(_node_ids):
            await asyncio.sleep(30)

        with (
            patch.object(connector, "_read_values", never),
            pytest.raises(TimeoutError, match="Q1.Current.*0.05s"),
        ):
            await connector.read_channel(CURRENT, timeout=0.05)

    async def test_a_reading_crosses_the_connector_host(self, connector):
        for address in (CURRENT, VALVE, WAVEFORM):
            reading = await connector.read_channel(address)
            decoded = frames.FrameReader().feed(frames.encode_result("req", reading))
            assert isinstance(decoded[0], frames.ResultFrame)
            assert decoded[0].value == reading


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------


class TestWriting:
    async def test_a_float_is_sent_as_the_nodes_32_bit_type_and_confirmed(self, connector, plant):
        result = await connector.write_channel(CURRENT, 2.7)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert result.observed_value == pytest.approx(2.7, rel=1e-6)
        assert result.alarm_severity == 0
        assert await plant.held(CURRENT) == pytest.approx(2.7, rel=1e-6)

    async def test_a_whole_number_reaches_an_integer_node_as_an_integer(self, connector, plant):
        result = await connector.write_channel(MODE, 5.0)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert await plant.held(MODE) == 5

    async def test_a_value_the_nodes_type_cannot_hold_is_not_sent(self, connector, plant):
        result = await connector.write_channel(MODE, 5.5)

        assert result.outcome is WriteOutcome.FAILED
        assert "Int16" in result.error_message
        assert await plant.held(MODE) == 2

    async def test_a_state_written_as_text_is_sent_as_its_index(self, connector, plant):
        result = await connector.write_channel(VALVE, "Open")

        assert result.outcome is WriteOutcome.CONFIRMED
        assert await plant.held(VALVE) == 1

    async def test_a_write_the_server_refuses_failed_and_says_why(self, connector, plant):
        result = await connector.write_channel(TEMPERATURE, 30.0)

        assert result.outcome is WriteOutcome.FAILED
        assert "BadUserAccessDenied" in result.error_message
        assert await plant.held(TEMPERATURE) == 21.5

    async def test_an_unconfirmed_write_by_request_reads_nothing_back(self, connector):
        with patch.object(connector, "read_channel") as read:
            result = await connector.write_channel(CURRENT, 3.0, confirm=False)

        assert result.outcome is WriteOutcome.UNREQUESTED
        read.assert_not_called()

    async def test_a_readback_that_differs_is_a_mismatch(self, connector, plant):
        async def clamped(_channel_address, _value):
            await plant.nodes[CURRENT].write_value(100.0, ua.VariantType.Float)

        with patch.object(connector, "_send", clamped):
            result = await connector.write_channel(CURRENT, 150.0)

        assert result.outcome is WriteOutcome.MISMATCH
        assert result.observed_value == pytest.approx(100.0)
        assert result.error_message is None

    async def test_a_send_that_outlives_its_bound_is_unconfirmed(self, connector):
        async def never(_channel_address, _value):
            await asyncio.sleep(30)

        with patch.object(connector, "_send", never):
            result = await connector.write_channel(CURRENT, 3.0, timeout=0.05)

        assert result.outcome is WriteOutcome.UNCONFIRMED
        assert "may still arrive" in result.notes

    async def test_an_address_that_is_no_node_id_is_refused_before_validation(self, connector):
        with pytest.raises(ValueError, match="Invalid OPC UA channel address"):
            await connector.write_channel("Q1.Current", 1.0)

    async def test_writes_off_refuses_and_sends_nothing(self, plant):
        with (
            patch(f"{MODULE}.get_facility_timezone", return_value=UTC),
            patch("osprey_connectors.config.get_config_value", return_value=None),
        ):
            opcua = await connected(plant)
            try:
                result = await opcua.write_channel(CURRENT, 9.0)
            finally:
                await opcua.disconnect()

        assert result.outcome is WriteOutcome.REFUSED
        assert await plant.held(CURRENT) == pytest.approx(1.5)

    @pytest.mark.parametrize(
        ("value", "type_name", "sent"),
        [
            (5.0, "Int32", 5),
            (True, "Int16", 1),
            (3, "Double", 3.0),
            (1, "Boolean", True),
            ("On", "Boolean", True),
            ("Open", "UInt16", 1),
            ("Open", "String", "Open"),
            ([1, 2.0], "Float", [1.0, 2.0]),
        ],
    )
    def test_a_value_is_shaped_to_the_nodes_type(self, value, type_name, sent):
        typed = _typed(value, type_name, ["Off", "On"] if value == "On" else ["Closed", "Open"])
        assert typed == sent and type(typed) is type(sent)

    @pytest.mark.parametrize(
        ("value", "type_name"),
        [(5.5, "Int32"), ("fast", "Double"), (2, "Boolean"), (True, "Float"), (1.0, "String")],
    )
    def test_a_value_that_would_change_is_not_shaped(self, value, type_name):
        with pytest.raises(TypeError, match=type_name):
            _typed(value, type_name, None)


def _validator(confirm: bool = True) -> MagicMock:
    validator = MagicMock()
    validator.validate.return_value = None
    validator.resolve_confirm.return_value = confirm
    return validator


class TestLimits:
    @pytest.fixture
    async def limited(self, plant):
        validator = _validator()
        with (
            patch(f"{MODULE}.get_facility_timezone", return_value=UTC),
            patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
        ):
            opcua = await connected(plant, validator=validator)
            yield opcua, validator
            await opcua.disconnect()

    async def test_the_step_check_reads_the_node_over_the_connectors_own_session(self, limited):
        opcua, validator = limited
        held = []

        def validate(channel_address, _value, *, read_current=None):
            held.append(read_current(channel_address))

        validator.validate.side_effect = validate
        result = await opcua.write_channel(CURRENT, 2.0)

        assert held == [pytest.approx(1.5)]
        assert result.outcome is WriteOutcome.CONFIRMED

    async def test_a_limits_violation_propagates_and_nothing_is_sent(self, limited, plant):
        opcua, validator = limited
        validator.validate.side_effect = ChannelLimitsViolationError(
            channel_address=CURRENT,
            value=999.0,
            violation_type="MAX_EXCEEDED",
            violation_reason="above max",
        )
        with pytest.raises(ChannelLimitsViolationError):
            await opcua.write_channel(CURRENT, 999.0)
        assert await plant.held(CURRENT) == pytest.approx(1.5)

    async def test_a_check_that_could_not_be_made_refuses_the_write(self, limited, plant):
        opcua, validator = limited
        validator.validate.side_effect = RuntimeError("limits database unreachable")

        result = await opcua.write_channel(CURRENT, 2.0)

        assert result.outcome is WriteOutcome.REFUSED
        assert "limits database unreachable" in result.error_message
        assert await plant.held(CURRENT) == pytest.approx(1.5)

    async def test_the_reader_fails_closed_on_the_event_loop_itself(self, limited):
        opcua, _ = limited
        assert opcua.current_value_reader()(CURRENT) is None

    async def test_the_confirm_policy_comes_from_the_limits_database(self, limited):
        opcua, validator = limited
        validator.resolve_confirm.return_value = False

        assert (await opcua.write_channel(CURRENT, 2.0)).outcome is WriteOutcome.UNREQUESTED
        assert (
            await opcua.write_channel(CURRENT, 2.5, confirm=True)
        ).outcome is WriteOutcome.CONFIRMED


# --------------------------------------------------------------------------------------
# Subscribing
# --------------------------------------------------------------------------------------


class TestSubscribing:
    async def test_the_first_callback_carries_the_current_value(self, connector):
        events: list[object] = []
        sub_id = await connector.subscribe(
            CURRENT, lambda value: events.append(value.value), on_connection=events.append
        )
        await _until(lambda: len(events) >= 2)

        assert events[0] is True  # connected, before the first value
        assert events[1] == pytest.approx(1.5)
        await connector.unsubscribe(sub_id)

    async def test_a_change_is_delivered_with_its_metadata(self, connector, plant):
        seen: list[ChannelValue] = []
        await connector.subscribe(CURRENT, seen.append)
        await _until(lambda: len(seen) >= 1)

        await plant.nodes[CURRENT].write_value(7.25, ua.VariantType.Float)
        await _until(lambda: len(seen) >= 2)

        assert seen[-1].value == pytest.approx(7.25)
        assert seen[-1].metadata.units == "A"
        assert seen[-1].metadata.alarm_severity == 0

    async def test_a_second_subscriber_to_a_node_is_handed_the_latest_value(self, connector):
        first: list[object] = []
        await connector.subscribe(CURRENT, lambda value: first.append(value.value))
        await _until(lambda: len(first) >= 1)

        second: list[object] = []
        await connector.subscribe(
            CURRENT, lambda value: second.append(value.value), on_connection=second.append
        )

        assert second == [True, pytest.approx(1.5)]
        assert len(connector._monitored) == 1  # one monitored item serves both

    async def test_an_unsubscribed_callback_hears_nothing_more(self, connector, plant):
        kept: list[object] = []
        dropped: list[object] = []
        await connector.subscribe(CURRENT, lambda value: kept.append(value.value))
        sub_id = await connector.subscribe(CURRENT, lambda value: dropped.append(value.value))
        await _until(lambda: len(kept) >= 1)
        heard = len(dropped)

        await connector.unsubscribe(sub_id)
        await plant.nodes[CURRENT].write_value(8.0, ua.VariantType.Float)
        await _until(lambda: kept[-1] == pytest.approx(8.0))

        assert len(dropped) == heard

    async def test_a_node_the_server_does_not_have_cannot_be_monitored(self, connector):
        with pytest.raises(ChannelUnreachableError):
            await connector.subscribe(MISSING, lambda value: None)
        assert not connector._monitored and not connector._subscription_nodes


# --------------------------------------------------------------------------------------
# A lost session
# --------------------------------------------------------------------------------------


class TestLostSession:
    async def test_a_lost_session_is_a_lost_connector_and_subscribers_are_told(
        self, connector, plant
    ):
        states: list[bool] = []
        await connector.subscribe(CURRENT, lambda value: None, on_connection=states.append)
        await _until(lambda: states == [True])

        await plant.stop()
        await _until(lambda: connector._lost_error is not None)

        assert states == [True, False]
        with pytest.raises(ConnectorUnavailableError, match="was lost"):
            await connector.read_channel(CURRENT)
        with pytest.raises(ConnectorUnavailableError, match="was lost"):
            await connector.write_channel(CURRENT, 2.0)

    async def test_wait_stale_raises_once_the_server_answers_again(
        self, connector, plant, monkeypatch
    ):
        monkeypatch.setattr(f"{MODULE}._STALE_PROBE_S", 0.05)
        stale = asyncio.ensure_future(connector.wait_stale())
        await asyncio.sleep(0.2)
        assert not stale.done()  # a healthy session is never stale

        await plant.stop()
        await _until(lambda: connector._lost_error is not None)
        await asyncio.sleep(0.3)
        assert not stale.done()  # lost, but the server is still down

        await plant.start()
        with pytest.raises(ConnectorUnavailableError, match="answers again"):
            await asyncio.wait_for(stale, 30.0)

    async def test_a_connector_that_never_connected_is_never_stale(self):
        stale = asyncio.ensure_future(OPCUAConnector().wait_stale())
        await asyncio.sleep(0.05)
        assert not stale.done()
        stale.cancel()


# --------------------------------------------------------------------------------------
# One node, several spellings, one limits record
# --------------------------------------------------------------------------------------


def _limits_for(address: str, *, mode: str) -> LimitsValidator:
    """A validator holding one record, for *address* as spelled, capped at 10."""
    return LimitsValidator(
        {
            address: ChannelLimitsConfig(
                channel_address=address, min_value=0.0, max_value=10.0, writable=True
            )
        },
        {"mode": mode},
    )


class TestLimitsUnderAnotherSpelling:
    """The record is found by the node: ``mode: optional`` writes an unlisted channel unlimited."""

    @pytest.fixture(autouse=True)
    def _writes_on(self):
        with (
            patch(f"{MODULE}.get_facility_timezone", return_value=UTC),
            patch("osprey_connectors.config.get_config_value", side_effect=writes_enabled_config),
        ):
            yield

    async def test_a_node_listed_by_uri_is_limited_when_written_by_index(self, plant):
        connector = await connected(plant, _limits_for(SETPOINT, mode="optional"))
        by_index = f"ns={plant.index};s=Q1.Setpoint"
        try:
            with pytest.raises(ChannelLimitsViolationError):
                await connector.write_channel(by_index, 50.0)
            allowed = await connector.write_channel(by_index, 5.0)
        finally:
            await connector.disconnect()

        assert allowed.outcome is WriteOutcome.CONFIRMED
        assert await plant.held(SETPOINT) == 5.0

    async def test_a_node_listed_by_index_is_limited_when_written_by_uri(self, plant):
        by_index = f"ns={plant.index};s=Q1.Setpoint"
        connector = await connected(plant, _limits_for(by_index, mode="optional"))
        try:
            with pytest.raises(ChannelLimitsViolationError):
                await connector.write_channel(SETPOINT, 50.0)
        finally:
            await connector.disconnect()

        assert await plant.held(SETPOINT) == 1.0

    async def test_a_batch_is_limited_under_the_other_spelling_too(self, plant):
        connector = await connected(plant, _limits_for(SETPOINT, mode="optional"))
        try:
            results = await connector.write_multiple_channels(
                [(f"ns={plant.index};s=Q1.Setpoint", 50.0)]
            )
        finally:
            await connector.disconnect()

        assert [(r.outcome, r.refusal_reason) for r in results] == [
            (WriteOutcome.REFUSED, "LIMITS")
        ]
        assert await plant.held(SETPOINT) == 1.0

    async def test_a_batch_is_sent_and_reported_under_the_name_it_was_given(self, plant):
        """The listed spelling is for the limits alone: an authorization names the given one."""
        connector = await connected(plant, _limits_for(SETPOINT, mode="optional"))
        by_index = f"ns={plant.index};s=Q1.Setpoint"
        try:
            with patch.object(connector, "_send_refusal", return_value=None) as judged_again:
                (result,) = await connector.write_multiple_channels([(by_index, 5.0)])
        finally:
            await connector.disconnect()

        assert (result.channel_address, result.outcome) == (by_index, WriteOutcome.CONFIRMED)
        judged_again.assert_called_once_with([(by_index, 5.0)])
        assert await plant.held(SETPOINT) == 5.0


class TestNumeralsAreNotLabels:
    def test_a_numeral_that_is_also_a_label_is_not_mapped_to_its_index(self):
        """The limits read "1" as the number 1; the index of a state named "1" is another value."""
        with pytest.raises(TypeError):
            _typed("1", "Int32", ["1", "2"])

    def test_a_label_that_is_no_numeral_is_its_index(self):
        assert _typed("Open", "Int32", ["Closed", "Open"]) == 1


class TestOneSpellingPerIdentifier:
    """Two texts of one node are one key, and so one limits record."""

    @pytest.mark.parametrize(
        ("spelled", "expected"),
        [
            ("ns=2;i=007", (2, "i=7")),
            ("ns=02;i=7", (2, "i=7")),
            (
                "ns=2;g=09087E75-8E5E-499B-954F-F2A9603DB28A",
                (2, "g=09087e75-8e5e-499b-954f-f2a9603db28a"),
            ),
            ("ns=2;b=0x6162", (2, "b=YWI=")),
            ("ns=2;b=YWI=", (2, "b=YWI=")),
            ("ns=2;b=0xd31d", (2, "b=0xd31d")),
            ("ns=2;s=Q1;ns=3", (2, "s=Q1;ns=3")),
        ],
    )
    def test_an_identifier_has_one_spelling(self, spelled, expected):
        assert _split_address(spelled) == expected

    @pytest.mark.parametrize(
        "spelled",
        [
            "ns=2;g=09087e75-8e5e-499b-954f-f2a9603db28a;ns=3",
            "ns=2;b=YWI=;ns=3",
            "ns=2;g=not-a-guid",
            "ns=2;b=not base64",
            "ns=2;b=0x0=",
        ],
    )
    def test_an_identifier_the_driver_would_read_otherwise_is_no_address(self, spelled):
        """The driver splits on ``;``: a trailing ``ns=3`` would move the node to namespace 3."""
        with pytest.raises(ValueError, match="Invalid OPC UA channel address"):
            _split_address(spelled)

    async def test_a_numeric_node_is_limited_under_a_padded_spelling(self, plant):
        connector = await connected(plant, _limits_for("ns=0;i=2258", mode="optional"))
        try:
            assert connector._limits_name("i=02258") == "ns=0;i=2258"
        finally:
            await connector.disconnect()
