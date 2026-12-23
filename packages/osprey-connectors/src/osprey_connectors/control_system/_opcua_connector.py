"""
OPC UA control system connector using asyncua.

Provides read/write access to the Variable nodes of one OPC UA server. A
channel address is a NodeId as OPC UA spells it: ``ns=2;s=Magnet.Q1.Current``,
or with the namespace named by its URI, ``nsu=urn:plant:magnets;s=Magnet.Q1.Current``.
A namespace index can change when a server restarts and its URI cannot, so the
URI form is the one to write into a limits database; both name the same
channel (:meth:`OPCUAConnector.channel_key`).

Only the Value attribute of Variable nodes is exposed. OPC UA *methods* (the
Call service) carry arbitrary payloads the limits database cannot bound, so
they have no seam in the connector contract — the same reason the TANGO
connector exposes no commands and the EPICS connector refuses PVA RPC.

asyncua is asyncio-native: every call runs on the event loop that connected,
over one session. A session that is lost is not rebuilt here. Every later call
raises :class:`~osprey_connectors.errors.ConnectorUnavailableError` and the
supervisor that owns the connector replaces it.
"""

import asyncio
import base64
import binascii
import enum
import os
import re
import secrets
import urllib.parse
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import Protocol, TypeVar

from typing_extensions import override

from osprey_connectors._contract_types import ContractAny
from osprey_connectors.call_timeout import DEFAULT_TIMEOUT_S, call_timeout_s
from osprey_connectors.config import get_facility_timezone
from osprey_connectors.connection import ENV_NAME_RE, read_connection_settings
from osprey_connectors.control_system._base import (
    ChannelMetadata,
    ChannelValue,
    ChannelWriteResult,
    ControlSystemConnector,
    WriteOutcome,
    _CheckNotMade,
    values_match,
)
from osprey_connectors.control_system._limits_validator import (
    CurrentValueReader,
    LimitsValidator,
)
from osprey_connectors.errors import ChannelUnreachableError, ConnectorUnavailableError
from osprey_connectors.logger import get_logger
from osprey_connectors.types import OPCUA

logger = get_logger("opcua_connector")

T = TypeVar("T")

_BLOCK = f"control_system.connector.{OPCUA}"
_ADDRESS_FORM = "ns=<index>;s=<name> or nsu=<namespace uri>;s=<name>"

#: ``security.policy`` as a config spells it -> asyncua's policy class name.
#: The deprecated Basic128Rsa15 and Basic256 policies are not offered.
_POLICY_CLASSES = {
    "basic256sha256": "SecurityPolicyBasic256Sha256",
    "aes128_sha256_rsaoaep": "SecurityPolicyAes128Sha256RsaOaep",
    "aes256_sha256_rsapss": "SecurityPolicyAes256Sha256RsaPss",
}
_POLICY_NONE = "none"
#: ``security.mode`` as a config spells it -> asyncua's ``MessageSecurityMode`` member.
_MODE_MEMBERS = {"sign": "Sign", "sign_and_encrypt": "SignAndEncrypt"}
_SECURITY_KEYS = frozenset(
    {
        "policy",
        "mode",
        "certificate",
        "private_key",
        "server_certificate",
        "private_key_password_env",
    }
)

#: Milliseconds between the server's publishes to this connector's subscription.
_PUBLISH_INTERVAL_MS = 100.0
#: Seconds between two knocks on a lost server's port (:meth:`OPCUAConnector.wait_stale`).
_STALE_PROBE_S = 5.0
#: How many nodes are described at once when a batch names nodes not seen before.
_DESCRIBE_CONCURRENCY = 16

#: Status codes that say the session or its channel is gone, not one node.
_SESSION_LOST_CODES = frozenset(
    {
        "BadSessionIdInvalid",
        "BadSessionClosed",
        "BadSessionNotActivated",
        "BadSecureChannelIdInvalid",
        "BadSecureChannelClosed",
        "BadConnectionClosed",
        "BadServerNotConnected",
        "BadServerHalted",
    }
)

_INTEGER_TYPES = frozenset(
    {"SByte", "Byte", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64"}
)
_FLOAT_TYPES = frozenset({"Float", "Double"})

_ADDRESS_RE = re.compile(
    r"\A(?:ns=(?P<index>\d+);|nsu=(?P<uri>[^;]+);)?"
    r"(?P<identifier>(?:i=\d+|s=.+|[gb]=[^;]+))\Z",
    re.DOTALL,
)


# -- The surface of asyncua the connector calls -------------------------------
#
# Protocols rather than asyncua's own types, as for doocs4py and PyTango: the
# driver is imported inside connect(), and the package type-checks without it.


class _StatusCode(Protocol):
    """An OPC UA ``StatusCode``."""

    @property
    def name(self) -> str: ...

    def is_good(self) -> bool: ...

    def is_bad(self) -> bool: ...


class _Variant(Protocol):
    """An OPC UA ``Variant``: a value and the built-in type it is sent as."""

    Value: object
    VariantType: object


class _DataValue(Protocol):
    """An OPC UA ``DataValue``: one reading of an attribute."""

    Value: _Variant | None
    StatusCode: _StatusCode | None
    SourceTimestamp: datetime | None
    ServerTimestamp: datetime | None


class _NodeId(Protocol):
    """An OPC UA ``NodeId``."""

    def to_string(self) -> str: ...


class _Reference(Protocol):
    """An OPC UA ``ReferenceDescription``: one neighbour of a node."""

    NodeId: _NodeId
    BrowseName: object


class _Node(Protocol):
    """An asyncua ``Node``."""

    nodeid: _NodeId

    async def read_attributes(self, attrs: Sequence[object]) -> list[_DataValue]: ...

    async def get_children_descriptions(self, refs: object) -> list[_Reference]: ...

    async def read_data_type_as_variant_type(self) -> object: ...


class _UaClient(Protocol):
    """asyncua's low-level client: the Read and Write services, one request per call."""

    async def read_attributes(self, nodeids: list[_NodeId], attr: object) -> list[_DataValue]: ...

    async def write_attributes(
        self, nodeids: list[_NodeId], datavalues: list[object]
    ) -> list[_StatusCode]: ...


class _Subscription(Protocol):
    """An asyncua ``Subscription``."""

    async def subscribe_data_change(self, nodes: _Node) -> int: ...

    async def unsubscribe(self, handle: int) -> None: ...

    async def delete(self) -> None: ...


class _Client(Protocol):
    """An asyncua ``Client``: one session to one server."""

    uaclient: _UaClient
    application_uri: str
    connection_lost_callback: Callable[[Exception], Awaitable[None]] | None

    def set_user(self, username: str) -> None: ...

    def set_password(self, pwd: str) -> None: ...

    async def set_security(
        self,
        policy: object,
        certificate: str,
        private_key: str,
        private_key_password: str | None,
        server_certificate: str | None,
        mode: object,
    ) -> None: ...

    async def connect(self) -> None: ...

    async def disconnect(self) -> None: ...

    def get_node(self, nodeid: _NodeId) -> _Node: ...

    async def get_namespace_array(self) -> list[str]: ...

    async def create_subscription(self, period: float, handler: object) -> _Subscription: ...


class _NodeIdFactory(Protocol):
    def from_string(self, string: str) -> _NodeId: ...


class _Ua(Protocol):
    """The surface of :mod:`asyncua.ua` the connector calls."""

    NodeId: _NodeIdFactory
    AttributeIds: object
    ObjectIds: object
    MessageSecurityMode: object
    UaStatusCodeError: type[Exception]

    def Variant(self, value: object, varianttype: object) -> _Variant: ...

    def DataValue(self, variant: _Variant) -> object: ...


class _Asyncua(Protocol):
    """The surface of :mod:`asyncua` the connector calls."""

    ua: _Ua

    def Client(self, url: str, timeout: float) -> _Client: ...


# -- Config -------------------------------------------------------------------


@dataclass(frozen=True)
class _Security:
    """The ``security`` block, read and checked. It names files and variables, never a secret."""

    policy: str
    mode: str | None = None
    certificate: Path | None = None
    private_key: Path | None = None
    server_certificate: Path | None = None
    private_key_password_env: str | None = None


def _read_security(value: object) -> _Security:
    """Read ``control_system.connector.opcua.security``. Pure: no file, no environment.

    The policy is stated, never defaulted: a session with no signing and no
    encryption is something a deployment writes down (``policy: none``), not
    something it gets by leaving a key out.

    Raises:
        ValueError: The block is missing or breaks its shape. The message
            starts with the key to fix.
    """
    key = f"`{_BLOCK}.security`"
    policies = ", ".join([_POLICY_NONE, *_POLICY_CLASSES])
    if value is None:
        raise ValueError(f"{key}.policy is required: one of {policies}")
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping")
    for name in value:
        if name not in _SECURITY_KEYS:
            raise ValueError(f"`{_BLOCK}.security.{name}` is not a security key")
    policy = value.get("policy")
    if not isinstance(policy, str) or policy not in (_POLICY_NONE, *_POLICY_CLASSES):
        raise ValueError(f"`{_BLOCK}.security.policy` must be one of {policies}")
    if policy == _POLICY_NONE:
        extra = sorted(name for name in value if name != "policy")
        if extra:
            raise ValueError(f"`{_BLOCK}.security.{extra[0]}` has no meaning under `policy: none`")
        return _Security(policy=policy)

    mode = value.get("mode")
    if not isinstance(mode, str) or mode not in _MODE_MEMBERS:
        raise ValueError(f"`{_BLOCK}.security.mode` must be one of {', '.join(_MODE_MEMBERS)}")
    paths: dict[str, Path | None] = {}
    for name, required in (
        ("certificate", True),
        ("private_key", True),
        ("server_certificate", True),
    ):
        path = value.get(name)
        if path is None and not required:
            paths[name] = None
            continue
        if path is None and name == "server_certificate":
            # Without it the session would be encrypted to whichever
            # certificate the endpoint presents, and so to anyone in between.
            raise ValueError(
                f"`{_BLOCK}.security.server_certificate` is required with a policy: "
                "the session is held to that one server certificate"
            )
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"`{_BLOCK}.security.{name}` must name a file")
        paths[name] = Path(path)
    password_env = value.get("private_key_password_env")
    if password_env is not None and (
        not isinstance(password_env, str) or not ENV_NAME_RE.match(password_env)
    ):
        raise ValueError(
            f"`{_BLOCK}.security.private_key_password_env` must name an environment variable"
        )
    return _Security(
        policy=policy,
        mode=mode,
        certificate=paths["certificate"],
        private_key=paths["private_key"],
        server_certificate=paths["server_certificate"],
        private_key_password_env=password_env,
    )


# -- Addresses ----------------------------------------------------------------


def _split_address(channel_address: str) -> tuple[int | str, str]:
    """Split a channel address into (namespace, identifier).

    The namespace is its index, or its URI when the address names it by
    ``nsu=``; an address with neither is in namespace 0, as OPC UA reads it.
    The identifier keeps its kind (``s=Magnet.Q1.Current``).

    Raises:
        ValueError: If the address is not a NodeId.
    """
    match = _ADDRESS_RE.match(channel_address.strip())
    if match is None:
        raise ValueError(
            f"Invalid OPC UA channel address '{channel_address}': expected {_ADDRESS_FORM}"
        )
    try:
        identifier = _one_spelling(match["identifier"])
    except ValueError:
        raise ValueError(
            f"Invalid OPC UA channel address '{channel_address}': expected {_ADDRESS_FORM}"
        ) from None
    uri = match["uri"]
    if uri is not None:
        return uri, identifier
    return int(match["index"] or 0), identifier


def _one_spelling(identifier: str) -> str:
    """The one spelling of an identifier, so that one node has one name.

    The limits and the write door know a node by its text, and the server by
    its value. ``i=007`` and ``i=7``, a GUID in either letter case, and a byte
    string in base64 or in hex are each one node, so each is brought to one
    text before anything compares it. A string identifier is its own text.

    Raises:
        ValueError: If a GUID or a byte string does not parse.
    """
    kind, _, text = identifier.partition("=")
    if kind == "i":
        return f"i={int(text)}"
    if kind == "g":
        return f"g={uuid.UUID(hex=text)}"
    if kind == "b":
        try:
            if text.startswith("0x"):
                data = bytes.fromhex(text[2:])
            else:
                data = base64.b64decode(text.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise ValueError(str(exc)) from None
        encoded = base64.b64encode(data).decode("ascii")
        # The driver reads a leading 0x as hex, so base64 that happens to
        # start with it is spelled as hex.
        return f"b=0x{data.hex()}" if encoded.startswith("0x") else f"b={encoded}"
    return identifier


# -- Readings -----------------------------------------------------------------


@dataclass
class _NodeFacts:
    """What a server says about a node beside its value, read once per node.

    Every field is optional: a plain PLC variable carries none of the
    properties, and a node without them is described by its value alone.
    """

    units: str = ""
    description: str | None = None
    display_low: float | None = None
    display_high: float | None = None
    enum_labels: list[str] | None = None
    writable: bool | None = None


@dataclass
class _Monitor:
    """One ``subscribe()`` call."""

    address: str
    callback: Callable[[ChannelValue], None]
    on_connection: Callable[[bool], None] | None
    connected: bool = False


@dataclass
class _MonitoredNode:
    """One monitored item on the server, and every subscriber it serves."""

    handle: int | None = None
    monitors: dict[str, _Monitor] = field(default_factory=dict)
    last: _DataValue | None = None


def _plain(value: object) -> object:
    """A reading's value as plain data.

    What a connector reads crosses the connector host, whose frames carry
    scalars, datetimes and lists. Localized text is reduced to its text, an
    enumeration to its integer, and a structure the contract has no shape for
    to its string.
    """
    if value is None or isinstance(value, bool | float | str | bytes | datetime):
        return value
    if isinstance(value, enum.Enum):
        member: object = value.value
        return member if isinstance(member, int | str) else str(value)
    if isinstance(value, int):
        return value
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, uuid.UUID):
        return str(value)
    text: object = getattr(value, "Text", None)
    if isinstance(text, str):
        return text
    return str(value)


def _status_fields(status: _StatusCode | None) -> tuple[str | None, int | None]:
    """Alarm name and severity for a reading's status code, or ``(None, None)``.

    Good is healthy (0), Uncertain is 1 and Bad is 2. ``None`` means "not
    reported", distinct from a reported healthy reading.
    """
    if status is None:
        return None, None
    name = status.name
    if status.is_good():
        return ("NO_ALARM" if name == "Good" else name), 0
    return name, 2 if status.is_bad() else 1


def _reading_timestamp(reading: _DataValue, tz: tzinfo) -> datetime:
    """The reading's source timestamp, else the server's, else now."""
    stamp = reading.SourceTimestamp or reading.ServerTimestamp
    if stamp is None:
        return datetime.now(tz)
    if stamp.tzinfo is None:  # OPC UA timestamps are UTC
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(tz)


def _enum_label_for(labels: list[str] | None, index: object) -> str | None:
    """The label this reading's index resolves to, or ``None``."""
    if not labels:
        return None
    if isinstance(index, bool):
        index = int(index)
    if isinstance(index, int) and 0 <= index < len(labels):
        return labels[index]
    return None


def _type_name(variant_type: object) -> str:
    name: object = getattr(variant_type, "name", None)
    return name if isinstance(name, str) else str(variant_type)


def _is_numeral(text: str) -> bool:
    """Whether *text* spells a number, as the limits validator would read it."""
    try:
        float(text)
    except ValueError:
        return False
    return True


def _typed(value: object, type_name: str, labels: list[str] | None) -> object:
    """*value* as the node's built-in type takes it.

    An OPC UA server refuses a value sent as another type than the node's
    (``BadTypeMismatch``), so the value is shaped here: a whole-numbered float
    becomes an integer for an integer node, an integer becomes a float for a
    float node, and a state written as text becomes its index on a node that
    reports its states.

    Raises:
        TypeError: The value cannot be sent as that type without changing it.
    """
    tolist: object = getattr(value, "tolist", None)
    if callable(tolist):  # a numpy scalar or array
        value = tolist()
    if isinstance(value, list | tuple):
        return [_typed(item, type_name, labels) for item in value]
    # A numeral is never a label: the limits read it as the number it spells,
    # so sending the index of a state that happens to be named "1" would send
    # a value the limits never saw.
    if (
        isinstance(value, str)
        and labels
        and value in labels
        and type_name != "String"
        and not _is_numeral(value)
    ):
        value = labels.index(value)

    if type_name == "Boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, int | float) and value in (0, 1):
            return bool(value)
    elif type_name in _INTEGER_TYPES:
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    elif type_name in _FLOAT_TYPES:
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    elif type_name == "String":
        if isinstance(value, str):
            return value
    else:
        return value
    raise TypeError(f"{value!r} cannot be sent as OPC UA {type_name}")


class _Notifications:
    """The handler asyncua calls with a subscription's notifications, on the event loop."""

    def __init__(self, connector: "OPCUAConnector") -> None:
        self._connector = connector

    def datachange_notification(self, node: _Node, _value: object, data: object) -> None:
        item: object = getattr(data, "monitored_item", None)
        reading: _DataValue | None = getattr(item, "Value", None)
        if reading is not None:
            self._connector._deliver(node.nodeid.to_string(), reading)

    def status_change_notification(self, status: object) -> None:
        logger.debug(f"OPC UA subscription status changed: {status}")


class OPCUAConnector(ControlSystemConnector):
    """
    OPC UA control system connector using asyncua.

    Provides read/write access to the Variable nodes of one server over one
    session. A read is a Read service call, so it is always fresh: there is no
    client-side cache for a confirming read to bypass.
    """

    def __init__(self) -> None:
        self._asyncua_module: _Asyncua | None = None
        self._client: _Client | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._url: str = ""
        self._timeout_s: float = DEFAULT_TIMEOUT_S
        self._namespaces: list[str] = []
        self._facts: dict[str, _NodeFacts] = {}
        self._variant_types: dict[str, object] = {}
        self._subscription: _Subscription | None = None
        self._monitored: dict[str, _MonitoredNode] = {}
        self._subscription_nodes: dict[str, str] = {}
        self._lost: asyncio.Event | None = None
        self._lost_error: Exception | None = None

    # -- Lifecycle ------------------------------------------------------------

    @override
    async def connect(self, config: dict[str, ContractAny]) -> None:
        """
        Import asyncua and open one session to the server.

        Args:
            config: The opcua block. ``url`` is the server's endpoint
                (``opc.tcp://host:4840``). ``security`` states the policy:
                ``policy: none``, or a policy with its ``mode``, the client's
                ``certificate`` and ``private_key`` and the
                ``server_certificate`` the session is held to. ``auth`` names a
                ``username`` and the ``password_env`` variable holding its
                password; without it the session is anonymous. ``timeout_s``
                is the seconds one call is given (default 5.0).

        Raises:
            ImportError: If asyncua is not installed.
            ValueError: If the block breaks its shape.
            ConnectorUnavailableError: If the server does not answer, refuses
                the session, or a named credential variable is unset.
        """
        # Import asyncua here and give a clear error if not installed. The
        # deferred import is what lets the type register unconditionally on
        # machines with no OPC UA client (same pattern as DOOCS and TANGO).
        try:
            import asyncua

            self._asyncua_module = asyncua  # type: ignore[assignment]  # read through the Protocols above
            logger.debug(
                f"OPC UA connector: asyncua {getattr(asyncua, '__version__', 'unknown')} loaded"
            )
        except ImportError:
            raise ImportError("asyncua is required for the OPC UA connector.") from None

        self._timeout_s = call_timeout_s(config, OPCUA)
        settings = read_connection_settings(
            {key: config[key] for key in ("url", "auth", "tls") if key in config},
            where=_BLOCK,
            logins=frozenset({"password"}),
            tls=False,
            unsupported_because=(
                "an OPC UA session logs in with `username` and `password_env`, and its "
                "channel is secured by the `security` block"
            ),
        )
        if settings.url is None:
            raise ValueError(
                f"`{_BLOCK}.url` is required: the server's endpoint, opc.tcp://host:4840"
            )
        if urllib.parse.urlsplit(settings.url).scheme != "opc.tcp":
            raise ValueError(f"`{_BLOCK}.url` must be an opc.tcp:// endpoint")
        security = _read_security(config.get("security"))
        self._url = settings.url

        # Initialize limits validator for automatic validation and confirm policy
        self._limits_validator = LimitsValidator.from_config(connector_type=self._connector_type)
        if self._limits_validator:
            logger.debug("OPC UA connector: limits validator initialized")

        client = self._asyncua.Client(self._url, timeout=self._timeout_s)
        try:
            credential = settings.resolve_credential()
            if credential is not None and credential.username is not None:
                client.set_user(credential.username)
                client.set_password(credential.secret)
            if security.policy != _POLICY_NONE:
                await self._apply_security(client, security)
            await asyncio.wait_for(client.connect(), self._timeout_s)
            self._namespaces = list(
                await asyncio.wait_for(client.get_namespace_array(), self._timeout_s)
            )
        except TimeoutError:
            await self._close(client)
            raise ConnectorUnavailableError(
                f"OPC UA connector: {self._url} did not answer within {self._timeout_s}s"
            ) from None
        except Exception as exc:
            await self._close(client)
            raise ConnectorUnavailableError(
                f"OPC UA connector failed to open a session to {self._url}: {exc}"
            ) from exc

        self._loop = asyncio.get_running_loop()
        self._lost = asyncio.Event()
        self._lost_error = None
        client.connection_lost_callback = self._on_connection_lost
        self._client = client
        logger.debug(f"OPC UA connector: session open to {self._url}")

    async def _apply_security(self, client: _Client, security: _Security) -> None:
        """Set the session's policy, mode and certificates from the ``security`` block."""
        from importlib import import_module

        policies = import_module("asyncua.crypto.security_policies")
        policy: object = getattr(policies, _POLICY_CLASSES[security.policy])
        mode: object = getattr(
            self._asyncua.ua.MessageSecurityMode, _MODE_MEMBERS[security.mode or ""]
        )
        password: str | None = None
        if security.private_key_password_env is not None:
            password = os.environ.get(security.private_key_password_env) or None
            if password is None:
                raise ConnectionError(
                    f"Environment variable '{security.private_key_password_env}' named by "
                    f"`{_BLOCK}.security.private_key_password_env` is not set."
                )
        await client.set_security(
            policy,
            str(security.certificate),
            str(security.private_key),
            password,
            str(security.server_certificate) if security.server_certificate else None,
            mode,
        )
        # A server holds a client to the application URI its certificate
        # carries, so the session announces that one.
        uri = await _certificate_uri(str(security.certificate))
        if uri is not None:
            client.application_uri = uri

    @staticmethod
    async def _close(client: _Client) -> None:
        """Close a client, whatever state it is in."""
        try:
            await asyncio.wait_for(client.disconnect(), DEFAULT_TIMEOUT_S)
        except Exception as exc:  # a dead server must not wedge shutdown
            logger.debug(f"OPC UA disconnect failed: {exc}")

    @override
    async def disconnect(self) -> None:
        """Delete the subscription and close the session."""
        client = self._client
        subscription = self._subscription
        self._client = None
        self._subscription = None
        self._monitored.clear()
        self._subscription_nodes.clear()
        self._facts.clear()
        self._variant_types.clear()
        if client is None:
            return
        client.connection_lost_callback = None
        if subscription is not None and self._lost_error is None:
            try:
                await asyncio.wait_for(subscription.delete(), self._timeout_s)
            except Exception as exc:
                logger.debug(f"OPC UA subscription delete failed during disconnect: {exc}")
        await self._close(client)
        logger.info("OPC UA connector disconnected")

    async def _on_connection_lost(self, error: Exception) -> None:
        """asyncua's supervisor found the session gone: nothing is served any more."""
        self._mark_lost(error)

    def _mark_lost(self, error: Exception) -> None:
        if self._lost_error is not None:
            return
        self._lost_error = error
        logger.warning(f"OPC UA session to {self._url} was lost: {error}")
        if self._lost is not None:
            self._lost.set()
        for monitored in self._monitored.values():
            for monitor in monitored.monitors.values():
                if monitor.connected:
                    monitor.connected = False
                    if monitor.on_connection is not None:
                        monitor.on_connection(False)

    @override
    async def wait_stale(self) -> None:
        """
        Raise once the session is lost and the server answers on its port again.

        A lost session is never rebuilt in this process, so from then on the
        server may serve every node while this connector serves none. The wait
        for the port is what keeps a server that stays down from being
        answered with one new connector after another.
        """
        lost = self._lost
        if lost is None:
            await super().wait_stale()
            return
        await lost.wait()
        parts = urllib.parse.urlsplit(self._url)
        while True:
            try:
                _, writer = await asyncio.wait_for(
                    asyncio.open_connection(parts.hostname, parts.port or 4840), self._timeout_s
                )
            except (OSError, TimeoutError):
                await asyncio.sleep(_STALE_PROBE_S)
                continue
            writer.close()
            break
        raise ConnectorUnavailableError(
            f"The OPC UA session to {self._url} was lost and the server answers again"
        )

    # -- The session ----------------------------------------------------------

    @property
    def _asyncua(self) -> _Asyncua:
        module = self._asyncua_module
        if module is None:
            raise ConnectorUnavailableError(
                "No OPC UA client: connect() imports asyncua for this connector."
            )
        return module

    @property
    def _session(self) -> _Client:
        """The open session.

        Raises:
            ConnectorUnavailableError: connect() has not run, or the session was lost.
        """
        if self._lost_error is not None:
            raise ConnectorUnavailableError(
                f"The OPC UA session to {self._url} was lost: {self._lost_error}"
            )
        client = self._client
        if client is None:
            raise ConnectorUnavailableError("No OPC UA session: connect() opens one.")
        return client

    def _bound(self, timeout: float | None) -> float:
        """The per-call ``timeout`` when one is given, else the block's ``timeout_s``."""
        return timeout if timeout is not None else self._timeout_s

    def _session_error(self, error: Exception) -> ConnectorUnavailableError | None:
        """The lost-connector error *error* amounts to, or ``None`` for a failure of one call."""
        lost = isinstance(error, ConnectionError | OSError) and not isinstance(error, TimeoutError)
        if not lost and isinstance(error, self._asyncua.ua.UaStatusCodeError):
            lost = _status_name(error) in _SESSION_LOST_CODES
        if not lost:
            return None
        self._mark_lost(error)
        return ConnectorUnavailableError(f"The OPC UA session to {self._url} was lost: {error}")

    async def _call(self, call: Awaitable[T]) -> T:
        """Await one request to the server; a lost session is raised as a lost connector."""
        try:
            return await call
        except ConnectorUnavailableError:
            raise
        except Exception as exc:
            unavailable = self._session_error(exc)
            if unavailable is not None:
                raise unavailable from exc
            raise

    def _node_id(self, channel_address: str) -> _NodeId:
        """The NodeId a channel address names on this server.

        Raises:
            ValueError: If the address is not a NodeId.
            ChannelUnreachableError: If it names a namespace this server does not have.
        """
        return self._asyncua.ua.NodeId.from_string(self._canonical(channel_address))

    def _canonical(self, channel_address: str) -> str:
        """The address with its namespace as this server's index."""
        namespace, identifier = _split_address(channel_address)
        if isinstance(namespace, str):
            try:
                namespace = self._namespaces.index(namespace)
            except ValueError:
                raise ChannelUnreachableError(
                    channel_address,
                    f"OPC UA node '{channel_address}' names a namespace the server at "
                    f"{self._url} does not have",
                ) from None
        return f"ns={namespace};{identifier}" if namespace else identifier

    @override
    def channel_key(self, address: str) -> str:
        """One name for a node however its namespace is spelled.

        ``nsu=<uri>;s=X`` and ``ns=<index>;s=X`` are one channel once the
        session has read the server's namespace table. An address that is not a
        NodeId, or names a namespace the server does not have, keeps its own
        spelling.
        """
        try:
            return self._canonical(address)
        except (ValueError, ChannelUnreachableError):
            return address.strip()

    def _limits_name(self, channel_address: str) -> str:
        """The name the limits database holds this node under.

        A node has several spellings (its namespace by index or by URI), and a
        limits database holds it under one. Asked under another, the database
        would answer that it has no record, which under ``mode: optional`` is
        permission to write with no limits. So the record is found by the
        node, not by the spelling; an address the database does not hold under
        any spelling keeps its own.
        """
        validator = self._limits_validator
        listed: object = getattr(validator, "limits", None) if validator else None
        if not isinstance(listed, Mapping) or channel_address in listed:
            return channel_address
        key = self.channel_key(channel_address)
        for name in listed:
            if isinstance(name, str) and self.channel_key(name) == key:
                return name
        return channel_address

    # -- Reading --------------------------------------------------------------

    async def _read_values(self, node_ids: list[_NodeId]) -> list[_DataValue]:
        """One Read request for the Value attribute of every node named."""
        session = self._session
        value_attribute: object = getattr(self._asyncua.ua.AttributeIds, "Value")  # noqa: B009
        return await self._call(session.uaclient.read_attributes(node_ids, value_attribute))

    async def _describe(self, key: str, node_id: _NodeId) -> _NodeFacts:
        """What the server says about a node beside its value, cached per node.

        Fails soft: the facts are an enrichment, never a precondition of a
        read. Only a lost session is raised.
        """
        facts = self._facts.get(key)
        if facts is not None:
            return facts
        facts = _NodeFacts()
        ua = self._asyncua.ua
        node = self._session.get_node(node_id)
        try:
            description, access = await self._call(
                node.read_attributes(
                    [
                        getattr(ua.AttributeIds, "Description"),  # noqa: B009
                        getattr(ua.AttributeIds, "UserAccessLevel"),  # noqa: B009
                    ]
                )
            )
            text = _plain(_reading_value(description))
            facts.description = text if isinstance(text, str) and text else None
            level = _reading_value(access)
            if isinstance(level, int):
                facts.writable = bool(level & 0x02)  # the CurrentWrite bit

            has_property: object = getattr(ua.ObjectIds, "HasProperty")  # noqa: B009
            references = await self._call(node.get_children_descriptions(refs=has_property))
            wanted = {
                str(getattr(reference.BrowseName, "Name", "")): reference.NodeId
                for reference in references
            }
            names = [
                name
                for name in (
                    "EURange",
                    "EngineeringUnits",
                    "EnumStrings",
                    "FalseState",
                    "TrueState",
                )
                if name in wanted
            ]
            if names:
                readings = await self._read_values([wanted[name] for name in names])
                properties = {
                    name: _reading_value(reading)
                    for name, reading in zip(names, readings, strict=True)
                }
                _apply_properties(facts, properties)
        except ConnectorUnavailableError:
            raise
        except Exception as exc:
            logger.debug(f"Could not describe OPC UA node '{key}': {exc}")
        self._facts[key] = facts
        return facts

    def _channel_value(
        self, channel_address: str, key: str, reading: _DataValue, facts: _NodeFacts
    ) -> ChannelValue:
        """A reading as the contract reports it.

        Raises:
            ChannelUnreachableError: The server answered with a bad status and no value.
        """
        status = reading.StatusCode
        variant = reading.Value
        raw: object = variant.Value if variant is not None else None
        if status is not None and status.is_bad() and raw is None:
            raise ChannelUnreachableError(
                channel_address,
                f"Failed to read OPC UA node '{channel_address}': {status.name}",
            )
        if variant is not None and raw is not None:
            self._variant_types.setdefault(key, variant.VariantType)

        value = _plain(raw)
        alarm_status, severity = _status_fields(status)
        timestamp = _reading_timestamp(reading, get_facility_timezone())
        metadata = ChannelMetadata(
            units=facts.units,
            alarm_status=alarm_status,
            alarm_severity=severity,
            timestamp=timestamp,
            description=facts.description,
            display_low=facts.display_low,
            display_high=facts.display_high,
            enum_labels=facts.enum_labels,
            enum_label=_enum_label_for(facts.enum_labels, value),
            writable=facts.writable,
            raw_metadata={
                "severity": severity,
                "status_code": status.name if status is not None else None,
                "data_type": _type_name(variant.VariantType) if variant is not None else None,
            },
        )
        return ChannelValue(value=value, timestamp=timestamp, metadata=metadata)

    async def _read(self, channel_address: str) -> ChannelValue:
        node_id = self._node_id(channel_address)
        key = node_id.to_string()
        (reading,) = await self._read_values([node_id])
        facts = await self._describe(key, node_id)
        return self._channel_value(channel_address, key, reading, facts)

    @override
    async def read_channel(
        self, channel_address: str, timeout: float | None = None
    ) -> ChannelValue:
        """
        Read the current value of an OPC UA variable.

        Args:
            channel_address: The node's id, ``ns=2;s=Name`` or ``nsu=<uri>;s=Name``
            timeout: Seconds the read is given; the block's ``timeout_s`` when omitted

        Returns:
            ChannelValue with value, source timestamp, status and what the node
            reports of units, range and state labels

        Raises:
            ChannelUnreachableError: If the server has no such node or cannot read it
            ConnectorUnavailableError: If the session is lost
            TimeoutError: If the read does not answer within its bound
            ValueError: If the address is not a NodeId
        """
        bound = self._bound(timeout)
        try:
            return await asyncio.wait_for(self._read(channel_address), bound)
        except TimeoutError:
            raise TimeoutError(
                f"OPC UA node '{channel_address}' did not answer within {bound}s"
            ) from None

    @override
    async def read_multiple_channels(
        self, channel_addresses: list[str], timeout: float | None = None
    ) -> dict[str, ChannelValue]:
        """Read multiple channels in one Read request, omitting the ones that failed."""
        named: list[tuple[str, _NodeId]] = []
        for address in channel_addresses:
            try:
                named.append((address, self._node_id(address)))
            except (ValueError, ChannelUnreachableError):
                continue
        if not named:
            return {}

        async def read_all() -> dict[str, ChannelValue]:
            readings = await self._read_values([node_id for _, node_id in named])
            gate = asyncio.Semaphore(_DESCRIBE_CONCURRENCY)

            async def described(node_id: _NodeId) -> _NodeFacts:
                async with gate:
                    return await self._describe(node_id.to_string(), node_id)

            facts = await asyncio.gather(*(described(node_id) for _, node_id in named))
            values: dict[str, ChannelValue] = {}
            for (address, node_id), reading, node_facts in zip(named, readings, facts, strict=True):
                try:
                    values[address] = self._channel_value(
                        address, node_id.to_string(), reading, node_facts
                    )
                except ChannelUnreachableError:
                    continue
            return values

        bound = self._bound(timeout)
        try:
            return await asyncio.wait_for(read_all(), bound)
        except TimeoutError:
            raise TimeoutError(
                f"OPC UA server at {self._url} did not answer a read of "
                f"{len(named)} nodes within {bound}s"
            ) from None

    @override
    def current_value_reader(self) -> CurrentValueReader:
        """The node's present value, read over this connector's own session.

        The limits validator calls this synchronously from a worker thread, so
        the read is run on the connector's event loop and waited for here. Any
        failure answers ``None``, which fails the step check closed. So does a
        call made on the event loop itself, which could not wait for its own
        loop.
        """

        def read_current(channel_address: str) -> object:
            loop = self._loop
            if loop is None:
                return None
            try:
                if asyncio.get_running_loop() is loop:
                    return None
            except RuntimeError:
                pass  # no loop in this thread: the worker thread the validator runs in
            future = asyncio.run_coroutine_threadsafe(self._current(channel_address), loop)
            try:
                return future.result(self._timeout_s + 1.0)
            except Exception as exc:
                future.cancel()
                logger.debug(f"max_step read of '{channel_address}' failed: {exc}")
                return None

        return read_current

    async def _current(self, channel_address: str) -> object:
        (reading,) = await asyncio.wait_for(
            self._read_values([self._node_id(channel_address)]), self._timeout_s
        )
        status = reading.StatusCode
        if status is not None and status.is_bad():
            return None
        return _plain(_reading_value(reading))

    # -- Writing --------------------------------------------------------------

    @override
    def _write_precheck(
        self, channel_address: str, value: object
    ) -> tuple[str, ChannelWriteResult | None]:
        """In a batch an address that is not a NodeId is a refusal."""
        try:
            _split_address(channel_address)
        except ValueError as exc:
            return channel_address, self._validation_refusal(channel_address, value, exc)
        return self._limits_name(channel_address), None

    async def _variant_type(self, key: str, node_id: _NodeId) -> object:
        """The built-in type the node's value is sent as, cached per node."""
        known = self._variant_types.get(key)
        if known is not None:
            return known
        (reading,) = await self._read_values([node_id])
        variant = reading.Value
        if variant is not None and variant.Value is not None:
            variant_type = variant.VariantType
        else:  # a node that holds no value yet is typed by its DataType attribute
            variant_type = await self._call(
                self._session.get_node(node_id).read_data_type_as_variant_type()
            )
        self._variant_types[key] = variant_type
        return variant_type

    async def _send(self, channel_address: str, value: object) -> None:
        """Send one value as the node's own type.

        Raises:
            ConnectorUnavailableError: If the session is lost.
            Exception: Whatever else kept the server from taking the value.
        """
        ua = self._asyncua.ua
        node_id = self._node_id(channel_address)
        key = node_id.to_string()
        variant_type = await self._variant_type(key, node_id)
        facts = await self._describe(key, node_id)
        typed = _typed(value, _type_name(variant_type), facts.enum_labels)
        data_value = ua.DataValue(ua.Variant(typed, variant_type))
        (status,) = await self._call(
            self._session.uaclient.write_attributes([node_id], [data_value])
        )
        if not status.is_good():
            raise RuntimeError(f"the server answered {status.name}")

    @override
    async def write_channel(
        self,
        channel_address: str,
        value: object,
        timeout: float | None = None,
        confirm: bool | None = None,
    ) -> ChannelWriteResult:
        """
        Write a value to an OPC UA variable, confirming it unless asked not to.

        The value is sent as the node's own data type. The server's answer to
        the Write says only that it took the value, so a confirmed write is
        the value sent followed by one fresh read of the same node, compared
        with :func:`~osprey_connectors.control_system.values_match`. On a node
        that reports its states a value written as text is compared against
        the readback's resolved label, exactly as on EPICS.

        Args:
            channel_address: The node's id, ``ns=2;s=Name`` or ``nsu=<uri>;s=Name``
            value: Value to write
            timeout: Seconds the limits check is given, then the send, then the
                confirming read; the block's ``timeout_s`` when omitted
            confirm: Whether to re-read the node and compare, or ``None`` to
                resolve the policy for this channel from the limits database

        Returns:
            ChannelWriteResult carrying the outcome and what the node was seen to hold

        Raises:
            ChannelLimitsViolationError: If limits validation fails (when enabled)
            ConnectorUnavailableError: If the session is lost
            ValueError: If the address is not a NodeId
        """
        # The address must parse before anything is validated or sent.
        _split_address(channel_address)

        # Import here to avoid circular dependency
        from osprey_connectors.errors import ChannelLimitsViolationError

        bound = self._bound(timeout)
        # The limits and the confirmation policy are asked under the name the
        # database holds this node by, whichever spelling the caller used.
        limits_name = self._limits_name(channel_address)

        # Step 1: Validate limits (FAIL CLOSED) in a worker thread, as every
        # connector does: the validator is synchronous, and its max_step check
        # reads the node through current_value_reader(), which needs this loop
        # free to answer. A limits violation propagates unchanged; any other
        # validation error means the check could not be made, and an unmade
        # check is not permission to write.
        validator = self._limits_validator
        if validator:

            def _validate() -> _CheckNotMade | None:
                try:
                    validator.validate(limits_name, value, read_current=self.current_value_reader())
                    logger.debug(f"✓ Limits validation passed: {channel_address}={value}")
                except ChannelLimitsViolationError:
                    raise  # limits refusal propagates unchanged (carries LIMITS semantics)
                except Exception as e:
                    return _CheckNotMade(e)  # nothing is sent
                return None

            try:
                unmade = await asyncio.wait_for(asyncio.to_thread(_validate), bound)
            except TimeoutError:
                unmade = _CheckNotMade(
                    TimeoutError(f"the limits check did not finish within {bound}s")
                )
            if unmade is not None:
                return self._validation_refusal(channel_address, value, unmade.error)

        # Step 2: Send. A send that outlives its bound is unconfirmed: the
        # request is on the wire and the value may still arrive.
        try:
            await asyncio.wait_for(self._send(channel_address, value), bound)
        except TimeoutError:
            logger.warning(f"OPC UA write of {channel_address} did not return within {bound}s")
            return ChannelWriteResult(
                channel_address=channel_address,
                value_written=value,
                outcome=WriteOutcome.UNCONFIRMED,
                error_message=(
                    f"Write to '{channel_address}' could not be confirmed — "
                    f"OPC UA did not return from the write within {bound}s"
                ),
                notes="The value may still arrive; what the node holds is unknown",
            )
        except ConnectorUnavailableError:
            raise
        except Exception as e:
            return ChannelWriteResult(
                channel_address=channel_address,
                value_written=value,
                outcome=WriteOutcome.FAILED,
                error_message=f"Failed to write to '{channel_address}': {e}",
                notes="OPC UA did not take the value",
            )

        # Step 3: Resolve the confirmation policy, now that the value is away.
        # An explicit confirm — False every bit as much as True — is an answer
        # and is taken as given; only an omitted one is resolved from the limits
        # database.
        if confirm is None:
            confirm = self._resolve_confirm(limits_name)

        if not confirm:
            logger.debug(f"OPC UA write (unconfirmed by request): {channel_address} = {value}")
            return ChannelWriteResult(
                channel_address=channel_address,
                value_written=value,
                outcome=WriteOutcome.UNREQUESTED,
                notes="No confirmation requested",
            )

        # Step 4: Confirm with one fresh read
        try:
            readback = await self.read_channel(channel_address, timeout=timeout)
        except Exception as e:
            logger.warning(f"OPC UA confirming read failed for {channel_address}: {e}")
            return ChannelWriteResult(
                channel_address=channel_address,
                value_written=value,
                outcome=WriteOutcome.UNCONFIRMED,
                error_message=f"Confirming read of '{channel_address}' failed: {e}",
                notes="The value was sent; what the node holds is unknown",
            )

        observed: object = readback.value
        confirmed = values_match(value, observed, enum_label=readback.metadata.enum_label)

        logger.debug(
            f"OPC UA write ({'confirmed' if confirmed else 'mismatch'}): "
            f"{channel_address} = {value!r}, observed {observed!r}"
        )

        return ChannelWriteResult(
            channel_address=channel_address,
            value_written=value,
            outcome=WriteOutcome.CONFIRMED if confirmed else WriteOutcome.MISMATCH,
            observed_value=observed,
            alarm_status=readback.metadata.alarm_status,
            alarm_severity=readback.metadata.alarm_severity,
            notes=(
                f"Observed {observed!r}" if confirmed else f"Observed {observed!r}, sent {value!r}"
            ),
        )

    # -- Subscribing ----------------------------------------------------------

    def _deliver(self, key: str, reading: _DataValue) -> None:
        """Hand one notification to every subscriber of its node."""
        monitored = self._monitored.get(key)
        if monitored is None:
            return
        monitored.last = reading
        for monitor in list(monitored.monitors.values()):
            self._deliver_to(monitor, key, reading)

    def _deliver_to(self, monitor: _Monitor, key: str, reading: _DataValue) -> None:
        try:
            value = self._channel_value(
                monitor.address, key, reading, self._facts.get(key) or _NodeFacts()
            )
        except ChannelUnreachableError as exc:
            logger.debug(f"OPC UA notification without a value: {exc}")
            return
        self._announce(monitor)
        monitor.callback(value)

    @staticmethod
    def _announce(monitor: _Monitor) -> None:
        """Tell a subscriber its channel connected, once per connection."""
        if not monitor.connected:
            monitor.connected = True
            if monitor.on_connection is not None:
                monitor.on_connection(True)

    @override
    async def subscribe(
        self,
        channel_address: str,
        callback: Callable[[ChannelValue], None],
        *,
        on_connection: Callable[[bool], None] | None = None,
    ) -> str:
        """
        Subscribe to a variable's value changes.

        The node becomes a monitored item on this connector's one
        subscription. The server sends the node's current value when the item
        is created, and each change after it.

        Args:
            channel_address: The node's id
            callback: Function called with each value
            on_connection: Told ``True`` before the first value and ``False``
                when the session is lost

        Returns:
            Subscription ID for later unsubscription

        Raises:
            ChannelUnreachableError: If the server has no such node or cannot monitor it
            ConnectorUnavailableError: If the session is lost
            ValueError: If the address is not a NodeId
        """
        session = self._session
        node_id = self._node_id(channel_address)
        key = node_id.to_string()
        await self._describe(key, node_id)

        sub_id = f"{channel_address}_{secrets.token_hex(8)}"
        monitor = _Monitor(channel_address, callback, on_connection)
        monitored = self._monitored.get(key)
        if monitored is not None:
            # The item exists: its first value was sent to an earlier
            # subscriber, so this one is handed the latest.
            monitored.monitors[sub_id] = monitor
            self._subscription_nodes[sub_id] = key
            if monitored.last is not None:
                self._deliver_to(monitor, key, monitored.last)
            else:
                self._announce(monitor)
            return sub_id

        # Registered before the item is created: the server's first
        # notification can arrive before the request that created it returns.
        monitored = _MonitoredNode(monitors={sub_id: monitor})
        self._monitored[key] = monitored
        self._subscription_nodes[sub_id] = key
        try:
            if self._subscription is None:
                self._subscription = await self._call(
                    session.create_subscription(_PUBLISH_INTERVAL_MS, _Notifications(self))
                )
            monitored.handle = await self._call(
                self._subscription.subscribe_data_change(session.get_node(node_id))
            )
        except ConnectorUnavailableError:
            self._forget(sub_id)
            raise
        except Exception as exc:
            self._forget(sub_id)
            raise ChannelUnreachableError(
                channel_address, f"Failed to monitor OPC UA node '{channel_address}': {exc}"
            ) from exc
        self._announce(monitor)
        logger.debug(f"OPC UA subscription created: {sub_id}")
        return sub_id

    def _forget(self, subscription_id: str) -> _MonitoredNode | None:
        """Drop one subscriber; the node it left without any, or ``None``."""
        key = self._subscription_nodes.pop(subscription_id, None)
        monitored = self._monitored.get(key) if key is not None else None
        if key is None or monitored is None:
            return None
        monitored.monitors.pop(subscription_id, None)
        if monitored.monitors:
            return None
        del self._monitored[key]
        return monitored

    @override
    async def unsubscribe(self, subscription_id: str) -> None:
        """Unsubscribe; the monitored item goes with its last subscriber."""
        emptied = self._forget(subscription_id)
        subscription = self._subscription
        if emptied is None or emptied.handle is None or subscription is None:
            return
        if self._lost_error is not None:
            return  # the server dropped the item with the session
        try:
            await asyncio.wait_for(subscription.unsubscribe(emptied.handle), self._timeout_s)
        except Exception as exc:
            logger.debug(f"OPC UA unsubscribe of {subscription_id} failed: {exc}")
        logger.debug(f"OPC UA subscription removed: {subscription_id}")

    # -- Describing -----------------------------------------------------------

    @override
    async def get_metadata(self, channel_address: str) -> ChannelMetadata:
        """Get metadata for a channel: its reading's, with what the node reports of itself."""
        channel_value = await self.read_channel(channel_address)
        return channel_value.metadata

    @override
    async def validate_channel(self, channel_address: str) -> bool:
        """
        Check if the node exists and is readable.

        Args:
            channel_address: The node's id

        Returns:
            True if the channel can be read
        """
        try:
            await self.read_channel(channel_address)
            return True
        except Exception as e:
            logger.debug(f"OPC UA channel validation failed for {channel_address}: {e}")
            return False


async def _certificate_uri(path: str) -> str | None:
    """The application URI a certificate carries in its subject alternative name, or ``None``."""
    from importlib import import_module

    try:
        load: Callable[[str], Awaitable[object]] = import_module(
            "asyncua.crypto.uacrypto"
        ).load_certificate
        x509 = import_module("cryptography.x509")
        extensions: object = getattr(await load(path), "extensions", None)
        names: object = getattr(extensions, "get_extension_for_class")(  # noqa: B009
            x509.SubjectAlternativeName
        ).value
        uris: object = getattr(names, "get_values_for_type")(  # noqa: B009
            x509.UniformResourceIdentifier
        )
    except Exception as exc:
        logger.debug(f"OPC UA client certificate {path} names no application URI: {exc}")
        return None
    if isinstance(uris, list) and uris and isinstance(uris[0], str):
        return uris[0]
    return None


def _reading_value(reading: _DataValue) -> object:
    """The value a reading carries, or ``None``."""
    variant = reading.Value
    return variant.Value if variant is not None else None


def _status_name(error: Exception) -> str | None:
    """The status-code name an asyncua status error carries, or ``None``."""
    code: object = getattr(error, "code", None)
    if not isinstance(code, int):
        return None
    try:
        from importlib import import_module

        status_code: Callable[[int], _StatusCode] = import_module("asyncua.ua").StatusCode
        return status_code(code).name
    except Exception:
        return None


def _apply_properties(facts: _NodeFacts, properties: Mapping[str, object]) -> None:
    """Fill a node's facts from the standard properties it carries."""
    eu_range = properties.get("EURange")
    low: object = getattr(eu_range, "Low", None)
    high: object = getattr(eu_range, "High", None)
    if isinstance(low, int | float) and isinstance(high, int | float):
        facts.display_low, facts.display_high = float(low), float(high)

    units = _plain(getattr(properties.get("EngineeringUnits"), "DisplayName", None))
    if isinstance(units, str):
        facts.units = units

    labels = _plain(properties.get("EnumStrings"))
    if isinstance(labels, list) and labels:
        facts.enum_labels = [str(label) for label in labels]
    else:
        false_state = _plain(properties.get("FalseState"))
        true_state = _plain(properties.get("TrueState"))
        if isinstance(false_state, str) and isinstance(true_state, str):
            facts.enum_labels = [false_state, true_state]
