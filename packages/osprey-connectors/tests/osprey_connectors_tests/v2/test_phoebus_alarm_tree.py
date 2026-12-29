"""``osprey_connectors.v2.phoebus_alarm_tree``, against a topic a Phoebus alarm server wrote.

The messages are what Phoebus's own server and importer sent to a Kafka broker.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from pydantic import ValidationError

from osprey_connectors.v2 import phoebus_alarm_tree
from osprey_connectors.v2.alarm_log import AlarmConfig, AlarmDetail
from osprey_connectors.v2.alarm_tree import Alarm, AlarmState
from osprey_connectors.v2.phoebus_alarm_tree import (
    KafkaLogin,
    PhoebusAlarmServer,
    follow_phoebus_alarm_tree,
)
from osprey_connectors.v2.service import Unavailable

SENT = datetime(2026, 12, 23, 19, 22, 24, 199000, tzinfo=UTC)
SERVER = PhoebusAlarmServer(brokers=["kafka:9092"], tree="Demo", tls=False)

SINE = "sim://sine(-10,10,0.5)"
SINE_PATH = r"/Demo/RF/sim:\/\/sine(-10,10,0.5)"
SINE_CONFIG = (
    '{"user":"root","host":"5a81b24c63c2","description":"Sine","annunciating":false,'
    '"guidance":[{"title":"Do","details":"Check it"}],'
    '"displays":[{"title":"Panel","details":"rf.bob"}]}'
)
SINE_STATE = (
    '{"severity":"MAJOR","message":"HIHI","value":"9.510565162951536",'
    '"time":{"seconds":1798053760,"nano":47311649},'
    '"current_severity":"OK","current_message":"None"}'
)
PV = "NO:SUCH:PV"
PV_PATH = f"/Demo/RF/{PV}"
PV_CONFIG = '{"user":"root","host":"5a81b24c63c2","description":"Gone","annunciating":false}'
NODE_CONFIG = (
    '{"user":"root","host":"5a81b24c63c2","guidance":[{"title":"Area","details":"call RF"}]}'
)
DELETING = '{"user":"root","host":"5a81b24c63c2","delete":"Deleting"}'


class Partition(NamedTuple):
    topic: str
    partition: int


@dataclass
class Broker:
    """One topic, and what a client does to it."""

    log: list[SimpleNamespace] = field(default_factory=list)
    topics: dict[str, set[int]] = field(default_factory=lambda: {"Demo": {0}})
    fault: Exception | None = None
    options: dict[str, object] = field(default_factory=dict)
    opened: int = 0
    closed: int = 0
    asked: list[object] = field(default_factory=list)
    #: The clock the reader looks at.
    now: float = 1000.0

    def send(self, key: str | None, value: str | None) -> None:
        self.log.append(
            SimpleNamespace(
                offset=len(self.log),
                key=None if key is None else key.encode(),
                value=None if value is None else value.encode(),
                timestamp=int(SENT.timestamp() * 1000),
            )
        )

    def config(self, path: str, value: str | None) -> None:
        self.send(f"config:{path}", value)

    def state(self, path: str, value: str | None) -> None:
        self.send(f"state:{path}", value)

    def idle(self) -> None:
        self.state("/Demo", '{"severity":"OK"}')

    async def spoken(self) -> None:
        """Once the reader is up to date, the server repeats the root's state and is heard."""
        await _turns()
        self.idle()
        await _turns()


async def _turns() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


@pytest.fixture
def broker(monkeypatch) -> Broker:
    broker = Broker()

    class Consumer:
        def __init__(self, **options: object) -> None:
            broker.options = options
            self.at: int | None = None

        async def start(self) -> None:
            broker.opened += 1
            if broker.fault is not None:
                raise broker.fault

        async def stop(self) -> None:
            broker.closed += 1

        async def topics(self) -> set[str]:
            return set(broker.topics)

        def assign(self, partitions: list[Partition]) -> None:
            broker.asked += partitions

        def partitions_for_topic(self, topic: str) -> set[int]:
            return broker.topics[topic]

        async def end_offsets(self, partitions: list[Partition]) -> dict[Partition, int]:
            return dict.fromkeys(partitions, len(broker.log))

        async def seek_to_beginning(self, *_partitions: Partition) -> None:
            self.at = 0

        async def getmany(self, *, max_records: int, **_wait: int) -> dict[Partition, list]:
            if broker.fault is not None:
                raise broker.fault
            assert self.at is not None
            batch = broker.log[self.at :][:max_records]
            self.at += len(batch)
            return {Partition("Demo", 0): batch} if batch else {}

    module = SimpleNamespace(AIOKafkaConsumer=Consumer, TopicPartition=Partition)
    monkeypatch.setitem(sys.modules, "aiokafka", module)
    monkeypatch.setattr(phoebus_alarm_tree, "_now", lambda: broker.now)
    monkeypatch.setattr(phoebus_alarm_tree, "_RETRY", 0.0)
    return broker


# --- what the tree says ---------------------------------------------------------------


async def test_an_alarm_is_its_configuration_and_its_state(broker):
    broker.config("/Demo/RF", NODE_CONFIG)
    broker.config(SINE_PATH, SINE_CONFIG)
    broker.state(SINE_PATH, SINE_STATE)
    alarm = Alarm(
        path=SINE_PATH,
        config=AlarmConfig(
            at=SENT,
            user="root",
            path=SINE_PATH,
            description="Sine",
            enabled=True,
            latching=True,
            guidance=(AlarmDetail(title="Do", details="Check it"),),
            displays=(AlarmDetail(title="Panel", details="rf.bob"),),
        ),
        state=AlarmState(
            at=datetime(2026, 12, 23, 19, 22, 40, 47311, tzinfo=UTC),
            severity="MAJOR",
            message="HIHI",
            acknowledged=False,
            current_severity="OK",
            current_message="None",
        ),
    )
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert await tree.alarms(deadline=1.0) == (alarm,)
        assert await tree.alarms_of(SINE, deadline=1.0) == (alarm,)


async def test_an_acknowledged_alarm_keeps_its_severity(broker):
    broker.config(SINE_PATH, SINE_CONFIG)
    broker.state(SINE_PATH, SINE_STATE.replace('"MAJOR"', '"MAJOR_ACK"'))
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        [alarm] = await tree.alarms_of(SINE, deadline=1.0)
        assert (alarm.state.severity, alarm.state.acknowledged) == ("MAJOR", True)


async def test_every_place_that_holds_the_channel_is_an_answer(broker):
    for path in (f"/Demo/VAC/{PV}", PV_PATH):
        broker.config(path, PV_CONFIG)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        found = await tree.alarms_of(PV, deadline=1.0)
        assert await tree.alarms(deadline=1.0) == found
        assert [(alarm.path, alarm.state) for alarm in found] == [
            (PV_PATH, None),
            (f"/Demo/VAC/{PV}", None),
        ]


@pytest.mark.parametrize("name", ["sine(-10,10,0.5)", "/sine(-10,10,0.5)", SINE.upper(), "RF", ""])
async def test_a_name_the_tree_does_not_hold_has_no_alarm(broker, name):
    broker.config("/Demo/RF", NODE_CONFIG)
    broker.config(SINE_PATH, SINE_CONFIG)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert await tree.alarms_of(name, deadline=1.0) == ()


@pytest.mark.parametrize(
    ("written", "enabled", "until"),
    [("false", False, None), ('"2030-01-02T03:04:05"', False, "2030-01-02T03:04:05")],
)
async def test_a_disabled_alarm_says_so_and_until_when(broker, written, enabled, until):
    broker.config(PV_PATH, PV_CONFIG[:-1] + f',"enabled":{written},"latching":false}}')
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        [alarm] = await tree.alarms_of(PV, deadline=1.0)
        assert (alarm.config.enabled, alarm.config.disabled_until) == (enabled, until)
        assert alarm.config.latching is False


@pytest.mark.parametrize("told_first", [True, False], ids=["with who did it", "tombstone alone"])
async def test_a_deleted_alarm_is_gone_though_its_state_stays(broker, told_first):
    broker.config(PV_PATH, PV_CONFIG)
    broker.state(PV_PATH, SINE_STATE)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert len(await tree.alarms(deadline=1.0)) == 1
        if told_first:
            broker.config(PV_PATH, DELETING)
        broker.config(PV_PATH, None)
        await broker.spoken()
        assert await tree.alarms(deadline=1.0) == ()


async def test_a_deleted_state_is_none(broker):
    broker.config(PV_PATH, PV_CONFIG)
    broker.state(PV_PATH, SINE_STATE)
    broker.state(PV_PATH, None)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert [alarm.state for alarm in await tree.alarms(deadline=1.0)] == [None]


@pytest.mark.parametrize(
    ("config", "state", "reason"),
    [
        (PV_CONFIG, "not json", "the message"),
        (PV_CONFIG, '{"severity":"MAJOR"}', "message: Field required"),
        (PV_CONFIG, SINE_STATE.replace("1798053760", "99999999999999"), "time: outside"),
        ('{"description":3}', SINE_STATE, "description"),
        ("not json", SINE_STATE, "the message"),
    ],
)
async def test_what_cannot_be_read_replaces_what_was_known(broker, config, state, reason):
    broker.config(PV_PATH, PV_CONFIG)
    broker.state(PV_PATH, SINE_STATE)
    broker.config(PV_PATH, config)
    broker.state(PV_PATH, state)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        [alarm] = await tree.alarms_of(PV, deadline=1.0)
        unread = [part for part in (alarm.config, alarm.state) if isinstance(part, Unavailable)]
        assert len(unread) == 1
        assert reason in unread[0].reason


async def test_other_messages_say_nothing(broker):
    broker.config(PV_PATH, PV_CONFIG)
    for key in (None, "nonsense", f"command:{PV_PATH}", f"talk:{PV_PATH}"):
        broker.send(key, "{}")
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert len(await tree.alarms(deadline=1.0)) == 1


# --- when there is an answer ------------------------------------------------------------


async def _reason(answer) -> str:
    said = await answer
    assert isinstance(said, Unavailable), said
    return said.reason


async def test_what_the_topic_held_already_does_not_show_the_server_alive(broker):
    broker.config(PV_PATH, PV_CONFIG)
    broker.idle()
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await _turns()
        for ask in (
            tree.alarms(deadline=0.01),
            tree.alarms_of(PV, deadline=0.01),
            tree.probe(0.01),
        ):
            assert await _reason(ask) == f"no message from the alarm server since {SENT}"


async def test_an_edit_does_not_show_the_server_alive(broker):
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await _turns()
        broker.config(PV_PATH, PV_CONFIG)
        await _turns()
        assert await _reason(tree.probe(0.01)) == "no message from the alarm server yet"


async def test_a_read_waits_for_the_server_to_speak(broker):
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        asked = asyncio.create_task(tree.alarms(deadline=5.0))
        await _turns()
        assert not asked.done()
        await broker.spoken()
        assert await asked == ()


async def test_a_dead_server_is_known_at_once_after_three_missed_messages(broker):
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await _turns()
        broker.now += 30.1
        await _turns()
        async with asyncio.timeout(1.0):
            assert "no message" in await _reason(tree.alarms(deadline=60.0))


async def test_a_server_that_falls_silent_gives_no_answer(broker):
    broker.config(PV_PATH, PV_CONFIG)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        broker.now += 29.9
        assert "its tree holds 1 alarms" in await tree.probe(1.0)
        broker.now += 0.2
        assert await _reason(tree.alarms(deadline=1.0)) == (
            f"no message from the alarm server since {SENT}"
        )


async def test_the_silence_allowed_follows_the_idle_timeout(broker):
    async with follow_phoebus_alarm_tree(SERVER.model_copy(update={"idle_timeout": 2.0})) as tree:
        await broker.spoken()
        broker.now += 6.1
        assert "no message" in await _reason(tree.probe(1.0))


async def test_after_a_silence_the_topic_is_read_again(broker):
    broker.config(PV_PATH, PV_CONFIG)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert len(await tree.alarms(deadline=1.0)) == 1
        # Deleted during the silence, and compacted: no message says so any more.
        broker.now += 60.0
        broker.log[0].key = None
        await broker.spoken()
        await broker.spoken()
        assert await tree.alarms(deadline=1.0) == ()
        assert (broker.opened, broker.closed) == (2, 1)


async def test_a_lost_broker_is_the_answer_until_it_is_back(broker):
    broker.config(PV_PATH, PV_CONFIG)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        broker.fault = ConnectionError("gone")
        await _turns()
        assert await _reason(tree.alarms(deadline=1.0)) == "cannot read the alarm topic: gone"
        broker.fault = None
        await _turns()
        await broker.spoken()
        assert len(await tree.alarms(deadline=1.0)) == 1
    assert broker.opened == broker.closed


@pytest.mark.parametrize(
    ("topics", "reason"),
    [({"Other": {0}}, "the broker has no topic Demo"), ({"Demo": {0, 1}}, "more than one")],
)
async def test_a_topic_that_is_not_an_alarm_server_s_is_refused(broker, topics, reason):
    broker.topics = topics
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        assert reason in await _reason(tree.probe(1.0))


async def test_a_missing_topic_is_never_named_to_the_broker(broker):
    broker.topics = {}
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await tree.probe(1.0)
    assert broker.asked == []


async def test_a_backlog_leaves_the_event_loop_its_turns(broker):
    for n in range(2000):
        broker.config(f"/Demo/RF/PV:{n}", PV_CONFIG)
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert 0 < len(tree._configs) < 2000


async def test_after_the_block_there_is_no_answer(broker):
    async with follow_phoebus_alarm_tree(SERVER) as tree:
        await broker.spoken()
        assert await tree.alarms(deadline=1.0) == ()
    assert "no longer followed" in await _reason(tree.alarms(deadline=1.0))
    assert (broker.opened, broker.closed) == (1, 1)


# --- the way to the broker --------------------------------------------------------------


async def _options(server: PhoebusAlarmServer, broker: Broker) -> dict[str, object]:
    async with follow_phoebus_alarm_tree(server):
        await _turns()
    return broker.options


async def test_the_reader_joins_no_group(broker):
    assert await _options(SERVER, broker) == {
        "group_id": None,
        "auto_offset_reset": "none",
        "bootstrap_servers": ["kafka:9092"],
        "security_protocol": "PLAINTEXT",
    }


@pytest.mark.parametrize(
    ("tls", "login", "protocol"),
    [(True, False, "SSL"), (True, True, "SASL_SSL"), (False, True, "SASL_PLAINTEXT")],
)
async def test_tls_and_a_login_are_sent_as_stated(broker, monkeypatch, tls, login, protocol):
    monkeypatch.setenv("ALARM_PW", "sesame")
    auth = KafkaLogin(username="reader", password_env="ALARM_PW", mechanism="SCRAM-SHA-512")
    server = SERVER.model_copy(update={"tls": tls, "auth": auth if login else None})
    options = await _options(server, broker)
    assert options["security_protocol"] == protocol
    assert ("ssl_context" in options) == tls
    sent = {name: value for name, value in options.items() if name.startswith("sasl")}
    assert sent == (
        {
            "sasl_mechanism": "SCRAM-SHA-512",
            "sasl_plain_username": "reader",
            "sasl_plain_password": "sesame",
        }
        if login
        else {}
    )


@pytest.mark.usefixtures("broker")
async def test_a_login_without_its_secret_fails_when_opened(monkeypatch):
    monkeypatch.delenv("ALARM_PW", raising=False)
    auth = KafkaLogin(username="reader", password_env="ALARM_PW", mechanism="PLAIN")
    with pytest.raises(ValueError, match="ALARM_PW is not set"):
        async with follow_phoebus_alarm_tree(SERVER.model_copy(update={"auth": auth})):
            pass


async def test_a_missing_kafka_client_fails_when_opened(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiokafka", None)
    with pytest.raises(ImportError):
        async with follow_phoebus_alarm_tree(SERVER):
            pass


@pytest.mark.parametrize(
    "change",
    [
        lambda given: given.pop("tls"),
        lambda given: given.update(brokers=[]),
        lambda given: given.update(tree=""),
        lambda given: given.update(ca_bundle="/ca.pem"),
        lambda given: given.update(idle_timeout=0.0),
        lambda given: given.update(auth={"username": "reader", "password_env": "PW"}),
    ],
    ids=["tls unstated", "no broker", "no tree", "ca without tls", "no patience", "no mechanism"],
)
def test_a_server_is_stated_in_full(change: Callable[[dict[str, object]], object]):
    given: dict[str, object] = {"brokers": ["kafka:9092"], "tree": "Demo", "tls": False}
    PhoebusAlarmServer.model_validate(given)
    change(given)
    with pytest.raises(ValidationError):
        PhoebusAlarmServer.model_validate(given)
