"""``ControlSystemConnector``: the V1 contract of subclassing the control-system base.

A facility writes its own connector by subclassing the public base and
implementing its public abstract methods (:class:`~.facility.FacilityConnector`).
Pinned here, as V1 has it:

* no abstract method beyond the nine V1 names: a subclass implementing those
  instantiates, and is used through the base's public calls;
* a ``subscribe()`` written before ``on_connection`` existed is adapted by the
  base: it is wrapped with one :class:`DeprecationWarning`, takes the keyword,
  and reports the channel up once, before its first value. V1 announces the
  adapter's removal in osprey-connectors 2027.3.0; this test goes with it then;
* ``write_channel_checked`` passes ``confirm`` and ``timeout`` straight through to
  the subclass's ``write_channel``;
* ``write_multiple_channels`` is the base's batch on a subclass that does not
  define one: every write sent through the subclass's ``write_channel``, in order,
  each given the batch's ``timeout`` and an explicit ``confirm``, one result per
  write in the same order.

The writing tests use a factory-built instance in an armed deployment
(:mod:`.deployment`): only the factory names the machine a connector writes to.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from osprey_connectors.control_system import (
    ChannelMetadata,
    ChannelValue,
    ControlSystemConnector,
    WriteOutcome,
)
from osprey_connectors.factory import ConnectorFactory

from .deployment import Deployment, deployment
from .facility import FIRST, SECOND, FacilityConnector, signature_of

#: The abstract methods a V1 subclass implements.
V1_ABSTRACT = {
    "connect",
    "disconnect",
    "read_channel",
    "write_channel",
    "read_multiple_channels",
    "subscribe",
    "unsubscribe",
    "get_metadata",
    "validate_channel",
}

DOTTED = f"{FacilityConnector.__module__}.{FacilityConnector.__qualname__}"


@pytest.fixture
def armed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """A deployment whose control system is the facility connector, its ``live`` switch on."""
    section = {"type": DOTTED, "writes": "allowed", "connector": {DOTTED: {}}}
    with deployment(tmp_path / "deployment", monkeypatch, section) as dep:
        dep.arm("live")
        yield dep


async def _built(dep: Deployment) -> FacilityConnector:
    connector = await ConnectorFactory.create_control_system_connector(
        dep.section, control_target="live"
    )
    assert isinstance(connector, FacilityConnector)
    return connector


# -- the subclassing contract --------------------------------------------------------


def test_no_abstract_method_beyond_the_nine_a_v1_subclass_implements() -> None:
    assert ControlSystemConnector.__abstractmethods__ <= V1_ABSTRACT


def test_the_v1_signatures_of_the_calls_the_base_provides() -> None:
    assert signature_of(ControlSystemConnector.write_multiple_channels) == [
        ("self", "POSITIONAL_OR_KEYWORD", "-"),
        ("operations", "POSITIONAL_OR_KEYWORD", "-"),
        ("timeout", "POSITIONAL_OR_KEYWORD", None),
        ("confirm", "POSITIONAL_OR_KEYWORD", None),
    ]
    assert signature_of(ControlSystemConnector.write_channel_checked) == [
        ("self", "POSITIONAL_OR_KEYWORD", "-"),
        ("channel_address", "POSITIONAL_OR_KEYWORD", "-"),
        ("value", "POSITIONAL_OR_KEYWORD", "-"),
        ("kwargs", "VAR_KEYWORD", "-"),
    ]


async def test_a_subclass_of_the_v1_methods_instantiates_and_is_used_through_the_base() -> None:
    connector: ControlSystemConnector = FacilityConnector()
    seen: list[ChannelValue] = []

    await connector.connect({"endpoint": "facility.example:1234"})
    value = await connector.read_channel(FIRST)
    values = await connector.read_multiple_channels([FIRST, SECOND])
    metadata = await connector.get_metadata(FIRST)
    subscription = await connector.subscribe(FIRST, seen.append, on_connection=lambda _up: None)
    await connector.unsubscribe(subscription)

    assert value.value == 1.0
    assert {address: reading.value for address, reading in values.items()} == {
        FIRST: 1.0,
        SECOND: 2.0,
    }
    assert isinstance(metadata, ChannelMetadata)
    assert metadata.units == "A"
    assert await connector.validate_channel(FIRST) is True
    assert await connector.validate_channel("CV1:NOT:A:CHANNEL") is False
    assert subscription == FIRST
    await connector.disconnect()


# -- the subscribe() adapter ---------------------------------------------------------


async def test_a_subscribe_written_before_on_connection_is_adapted_by_the_base() -> None:
    with pytest.warns(DeprecationWarning):

        class OldStyle(FacilityConnector):
            """A facility connector whose ``subscribe`` predates ``on_connection``."""

            def __init__(self) -> None:
                super().__init__()
                self.callbacks: dict[str, Callable[[ChannelValue], None]] = {}

            async def subscribe(  # type: ignore[override]
                self, channel_address: str, callback: Callable[[ChannelValue], None]
            ) -> str:
                self.callbacks[channel_address] = callback
                return f"old:{channel_address}"

    connector = OldStyle()
    values: list[object] = []
    states: list[bool] = []

    subscription = await connector.subscribe(
        FIRST, lambda reading: values.append(reading.value), on_connection=states.append
    )
    assert subscription == f"old:{FIRST}"
    assert states == []
    for sample in (1.5, 2.5):
        connector.callbacks[FIRST](ChannelValue(value=sample, timestamp=datetime.now(UTC)))

    assert values == [1.5, 2.5]
    assert states == [True]

    plain: list[object] = []
    await connector.subscribe(SECOND, lambda reading: plain.append(reading.value))
    connector.callbacks[SECOND](ChannelValue(value=9.0, timestamp=datetime.now(UTC)))
    assert plain == [9.0]
    assert "on_connection" in inspect.signature(OldStyle.subscribe).parameters


# -- the calls the base provides, on a subclass ----------------------------------


async def test_write_channel_checked_passes_confirm_and_timeout_through(armed: Deployment) -> None:
    connector = await _built(armed)

    unrequested = await connector.write_channel_checked(FIRST, 4.5, confirm=False, timeout=7.5)
    confirmed = await connector.write_channel_checked(SECOND, 6.5, timeout=3.25)

    assert unrequested.outcome is WriteOutcome.UNREQUESTED
    assert confirmed.outcome is WriteOutcome.CONFIRMED
    assert connector.puts == [(FIRST, 4.5, False), (SECOND, 6.5, None)]
    assert connector.timeouts == [7.5, 3.25]


async def test_write_multiple_channels_is_the_base_batch_through_the_subclass_write(
    armed: Deployment,
) -> None:
    connector = await _built(armed)

    results = await connector.write_multiple_channels(
        [(SECOND, 8.0), (FIRST, 7.0)], timeout=2.5, confirm=True
    )

    assert [(r.channel_address, r.value_written, r.outcome) for r in results] == [
        (SECOND, 8.0, WriteOutcome.CONFIRMED),
        (FIRST, 7.0, WriteOutcome.CONFIRMED),
    ]
    assert connector.puts == [(SECOND, 8.0, True), (FIRST, 7.0, True)]
    assert connector.timeouts == [2.5, 2.5]
    assert connector.held[FIRST] == 7.0
    assert connector.held[SECOND] == 8.0
    assert await connector.write_multiple_channels([]) == []
