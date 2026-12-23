"""The alarm tree a Phoebus alarm server keeps, followed on its Kafka topic.

These points were read in the source of Phoebus and of aiokafka:

- The topic is named after the tree and holds, for each path, the last
  ``config:<path>`` and ``state:<path>``. A message without a value deletes its
  path. It has one partition, so its messages have one order.
- Only the alarm server writes a ``state:``. When no alarm changes it repeats the
  root's, every ``idle_timeout`` seconds, 10 unless a facility changes it, and its
  own clients call it dead after three times that. The broker answers all the
  same, so only a ``state:`` shows that the server is alive.
- An item is a PV when its configuration has a ``description``. Deleting an item
  first says who deletes it, in a configuration without one.
- A state can outlive its PV, when the server was down as the PV was deleted. So
  the configurations say what the tree holds.
- ``enabled``, ``latching``, ``guidance`` and ``displays`` are written only when
  they are not true, true and empty. ``enabled`` can be the time a disabled alarm
  is to come back.
- A slash inside a name is escaped with a backslash.
- A broker may create a topic that a client merely asks about, so the list of
  topics is read before this one is named.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self, TypeVar

from pydantic import Field, ValidationError, model_validator
from typing_extensions import override

from osprey_connectors.v2.alarm_log import AlarmConfig, AlarmDetail
from osprey_connectors.v2.alarm_tree import Alarm, AlarmState, AlarmTree
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple, Record
from osprey_connectors.v2.service import CaBundle, EnvName, Unavailable, read_secret, tls_context

__all__ = ["KafkaLogin", "PhoebusAlarmServer", "follow_phoebus_alarm_tree"]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

#: Seconds before a topic that could not be read is tried again.
_RETRY = 5.0

#: The most messages read before the event loop gets a turn.
_BATCH = 200


class KafkaLogin(Record):
    """A user and password, sent as SASL."""

    username: Annotated[str, Field(min_length=1)]
    password_env: EnvName
    mechanism: Literal["PLAIN", "SCRAM-SHA-256", "SCRAM-SHA-512"]


class PhoebusAlarmServer(Record):
    """Where a Phoebus alarm server publishes the alarm tree *tree*.

    ``brokers`` are ``host:port``. ``tls`` is stated, never assumed: without it a
    login crosses the network in the clear. ``idle_timeout`` is the server's own
    setting of that name.
    """

    brokers: Annotated[FrozenTuple[str], Field(min_length=1)]
    tree: Annotated[str, Field(min_length=1)]
    tls: bool
    auth: KafkaLogin | None = None
    ca_bundle: CaBundle | None = None
    idle_timeout: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 10.0

    @model_validator(mode="after")
    def _ca_is_for_tls(self) -> Self:
        if self.ca_bundle is not None and not self.tls:
            raise ValueError("ca_bundle is for tls, which is off")
        return self


class _Time(ForeignRecord):
    seconds: int
    nano: int


class _State(ForeignRecord):
    severity: str
    message: str
    time: _Time
    current_severity: str
    current_message: str


class _Detail(ForeignRecord):
    title: str
    details: str


class _Config(ForeignRecord):
    user: str | None = None
    description: str | None = None
    enabled: bool | str = True
    latching: bool = True
    guidance: FrozenTuple[_Detail] = ()
    displays: FrozenTuple[_Detail] = ()


_BodyT = TypeVar("_BodyT", bound=ForeignRecord)


@asynccontextmanager
async def follow_phoebus_alarm_tree(server: PhoebusAlarmServer) -> AsyncIterator[AlarmTree]:
    """The alarm tree of *server*, followed for as long as the block runs.

    It joins no consumer group and writes nothing. A broker out of reach is tried
    again until it answers; the tree is :class:`Unavailable` meanwhile. An answer
    needs a message sent after the topic was opened, so the first can take the
    server's ``idle_timeout``.

    Raises:
        ImportError: The ``alarm-state`` extra is not installed.
        ValueError: The login's variable holds no secret, or the CA file cannot be
            loaded.
    """
    tree = _PhoebusAlarmTree(server)
    task = asyncio.create_task(tree.follow(), name=f"alarm-tree-{server.tree}")
    try:
        yield tree
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        tree.lose("the alarm tree is no longer followed")


class _PhoebusAlarmTree(AlarmTree):
    def __init__(self, server: PhoebusAlarmServer) -> None:
        import aiokafka

        self._kafka = aiokafka
        self._tree = server.tree
        self._options = _connection(server)
        self._patience = 3 * server.idle_timeout
        #: Set once a first answer is known, be it that there is none.
        self._settled = asyncio.Event()
        self._forget()

    def _forget(self) -> None:
        self._configs: dict[str, AlarmConfig | Unavailable] = {}
        self._states: dict[str, AlarmState | Unavailable] = {}
        #: When the server last spoke: by its own clock, and by ours once it was live.
        self._spoke_at: datetime | None = None
        self._heard: float | None = None
        self._fault: str | None = None

    def lose(self, fault: str) -> None:
        """Answer nothing but *fault* until the topic is read again."""
        self._fault = fault
        self._settled.set()

    @override
    async def alarms(self, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        return await self._no_answer(deadline) or self._at(sorted(self._configs))

    @override
    async def alarms_of(self, channel: str, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        leaf = "/" + channel.replace("/", "\\/")
        return await self._no_answer(deadline) or self._at(
            sorted(
                path
                for path in self._configs
                if path.endswith(leaf) and not path.endswith("\\" + leaf)
            )
        )

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        return await self._no_answer(deadline) or (
            f"the alarm server of {self._tree} spoke at {self._spoke_at}; "
            f"its tree holds {len(self._configs)} alarms"
        )

    def _at(self, paths: list[str]) -> tuple[Alarm, ...]:
        return tuple(
            Alarm(path=path, config=self._configs[path], state=self._states.get(path))
            for path in paths
        )

    async def _no_answer(self, deadline: float) -> Unavailable | None:
        """Why there is no answer after at most *deadline* seconds, or ``None`` when there is."""
        with suppress(TimeoutError):
            async with asyncio.timeout(deadline):
                await self._settled.wait()
        if self._fault is not None:
            return Unavailable(reason=self._fault)
        if not self._silent():
            return None
        since = "yet" if self._spoke_at is None else f"since {self._spoke_at}"
        return Unavailable(reason=f"no message from the alarm server {since}")

    def _silent(self) -> bool:
        return self._heard is None or _now() - self._heard > self._patience

    async def follow(self) -> None:
        """Read the topic for ever, from its beginning each time it was lost."""
        while True:
            try:
                await self._read_topic()
            except Exception as e:
                self.lose(f"cannot read the alarm topic: {str(e) or type(e).__name__}")
                await asyncio.sleep(_RETRY)

    async def _read_topic(self) -> None:
        """Read the topic from its beginning, until the server speaks after a silence.

        A deletion made during a silence may be gone from the topic, so what was
        read before it no longer holds.
        """
        topic = self._kafka.TopicPartition(self._tree, 0)
        consumer = self._kafka.AIOKafkaConsumer(
            group_id=None, auto_offset_reset="none", **self._options
        )
        try:
            await consumer.start()
            if self._tree not in await consumer.topics():
                raise LookupError(f"the broker has no topic {self._tree}")
            consumer.assign([topic])
            end = (await consumer.end_offsets([topic]))[topic]
            if consumer.partitions_for_topic(self._tree) != {0}:
                raise LookupError(f"the topic {self._tree} has more than one partition")
            await consumer.seek_to_beginning(topic)
            self._forget()
            received = _now()
            while True:
                batches = await consumer.getmany(timeout_ms=1000, max_records=_BATCH)
                # A backlog comes without a pause of its own.
                await asyncio.sleep(0)
                for message in batches.get(topic, ()):
                    received = _now()
                    at = datetime.fromtimestamp(message.timestamp / 1000, UTC)
                    if not self._take(message.key, message.value, at):
                        continue
                    if self._heard is not None and self._silent():
                        return
                    self._spoke_at = at
                    # What was there before the topic was opened may be old.
                    if message.offset >= end:
                        self._heard = received
                        self._settled.set()
                if _now() - received > self._patience:
                    self._settled.set()
        finally:
            await consumer.stop()

    def _take(self, key: bytes | None, value: bytes | None, at: datetime) -> bool:
        """Take in one message, sent *at*; whether the alarm server sent it."""
        kind, _, path = (key or b"").decode(errors="replace").partition(":")
        if kind == "state":
            if value is None:
                self._states.pop(path, None)
            else:
                self._states[path] = _state(value)
            return True
        if kind == "config":
            config = None if value is None else _config(path, value, at)
            if config is None:
                self._configs.pop(path, None)
            else:
                self._configs[path] = config
        return False


def _now() -> float:
    return time.monotonic()


def _connection(server: PhoebusAlarmServer) -> dict[str, object]:
    """The options that take a Kafka client to *server*."""
    security = ("SASL_" if server.auth else "") + ("SSL" if server.tls else "PLAINTEXT")
    options: dict[str, object] = {
        "bootstrap_servers": list(server.brokers),
        "security_protocol": security,
    }
    if server.tls:
        options["ssl_context"] = tls_context(server.ca_bundle)
    if server.auth is not None:
        options["sasl_mechanism"] = server.auth.mechanism
        options["sasl_plain_username"] = server.auth.username
        options["sasl_plain_password"] = read_secret(server.auth.password_env)
    return options


def _read(body: type[_BodyT], value: bytes) -> _BodyT | Unavailable:
    try:
        return body.model_validate_json(value)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(map(str, first["loc"])) or "the message"
        return Unavailable(reason=f"malformed message: {where}: {first['msg']}")


def _state(value: bytes) -> AlarmState | Unavailable:
    """The state of a PV. The state of any other item is not one, and nothing asks for it."""
    body = _read(_State, value)
    if isinstance(body, Unavailable):
        return body
    try:
        at = _EPOCH + timedelta(seconds=body.time.seconds, microseconds=body.time.nano // 1000)
    except OverflowError:
        return Unavailable(reason="malformed message: time: outside the years a datetime holds")
    return AlarmState(
        at=at,
        severity=body.severity.removesuffix("_ACK"),
        message=body.message,
        acknowledged=body.severity.endswith("_ACK"),
        current_severity=body.current_severity,
        current_message=body.current_message,
    )


def _config(path: str, value: bytes, at: datetime) -> AlarmConfig | Unavailable | None:
    """The configuration of a PV, or ``None`` for an item that is not one."""
    body = _read(_Config, value)
    if isinstance(body, Unavailable):
        return body
    if body.description is None:
        return None
    return AlarmConfig(
        at=at,
        user=body.user,
        path=path,
        description=body.description,
        enabled=body.enabled is True,
        disabled_until=body.enabled if isinstance(body.enabled, str) else None,
        latching=body.latching,
        guidance=_details(body.guidance),
        displays=_details(body.displays),
    )


def _details(entries: tuple[_Detail, ...]) -> tuple[AlarmDetail, ...]:
    return tuple(AlarmDetail(title=entry.title, details=entry.details) for entry in entries)
