"""``no_archiver``: the archiver of a deployment that keeps no history.

A deployment states it has no archive with ``archiver.type: no_archiver``. The
type is built like any other, dials nothing, and answers every question of the
archiver contract with nothing: the empty frame, no channel archived, an empty
store. It serves no control target, so a reader that asks first is told there is
no archive, and the pairing rule has nothing to refuse, because nothing is
invented.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from osprey_connectors.archive_targets import archive_targets, archive_withheld
from osprey_connectors.archiver._no_archiver_connector import (
    NO_HISTORY_REASON,
    NoArchiverConnector,
)
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors
from osprey_connectors.honesty import (
    pairing_for_target,
    pairing_in_profile,
    pairing_in_rendered_config,
)
from osprey_connectors.types import (
    CONTROL_TARGETS,
    NO_ARCHIVER,
    archiver_settings_errors,
    resolve_archiver_type,
)

START = datetime(2026, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 2, tzinfo=UTC)
CHANNELS = ["SR:CURRENT:RB", "SR:LIFETIME:RB"]
LONG_COLUMNS = ["timestamp", "channel", "value"]


def served(archiver: object, *, baseline: str = "virtual_accelerator") -> dict:
    """A deployment that built a simulator and a stand-in, with *archiver*."""
    return {
        "control_system": {"type": baseline},
        "services": {"virtual_accelerator": {"port": 5064}, "live_standin": {"port": 5074}},
        "archiver": archiver,
    }


async def built() -> NoArchiverConnector:
    register_builtin_connectors()
    connector = await ConnectorFactory.create_archiver_connector({"type": NO_ARCHIVER})
    assert isinstance(connector, NoArchiverConnector)
    return connector


# -- the type --------------------------------------------------------------------


def test_the_type_is_spelled_like_its_siblings() -> None:
    assert NO_ARCHIVER == "no_archiver"
    assert resolve_archiver_type({"type": NO_ARCHIVER}) == NO_ARCHIVER


def test_it_is_explicit_an_absent_type_is_still_the_mock() -> None:
    assert resolve_archiver_type({}) != NO_ARCHIVER
    assert resolve_archiver_type(None) != NO_ARCHIVER


def test_the_factory_builds_it_from_the_type_alone() -> None:
    register_builtin_connectors()

    assert NO_ARCHIVER in ConnectorFactory.list_archivers()


def test_its_section_is_a_runnable_one() -> None:
    assert archiver_settings_errors({"type": NO_ARCHIVER}) == []


# -- the connector ---------------------------------------------------------------


async def test_a_read_is_the_empty_frame_of_the_contract() -> None:
    connector = await built()

    frame = await connector.get_data(CHANNELS, START, END)

    assert frame.empty
    assert list(frame.columns) == LONG_COLUMNS
    assert str(frame["timestamp"].dtype) == "datetime64[ns, UTC]"


@pytest.mark.parametrize("processing", ["raw", "mean", "min", "max", "median", "std", "count"])
async def test_every_processing_mode_reads_nothing(processing: str) -> None:
    connector = await built()

    frame = await connector.get_data(CHANNELS, START, END, 60_000, processing=processing)

    assert frame.empty


async def test_a_read_still_refuses_what_the_contract_refuses() -> None:
    connector = await built()

    with pytest.raises(ValueError, match="processing"):
        await connector.get_data(CHANNELS, START, END, processing="mode")
    with pytest.raises(TypeError):
        await connector.get_data(CHANNELS, "yesterday", END)  # type: ignore[arg-type]


async def test_no_channel_is_archived_and_the_metadata_says_why() -> None:
    connector = await built()

    assert await connector.check_availability(CHANNELS) == dict.fromkeys(CHANNELS, False)
    metadata = await connector.get_metadata(CHANNELS[0])
    assert metadata.channel == CHANNELS[0]
    assert metadata.is_archived is False
    assert metadata.archival_start is None and metadata.archival_end is None
    assert metadata.description == NO_HISTORY_REASON == "this control system keeps no history"


async def test_the_store_is_empty_and_says_why() -> None:
    connector = await built()

    extent = await connector.store_extent()

    assert extent.channels == frozenset()
    assert extent.oldest is None and extent.newest is None
    assert extent.reason == NO_HISTORY_REASON


async def test_it_takes_any_settings_and_reads_none() -> None:
    connector = NoArchiverConnector()

    await connector.connect({"url": "https://archiver.example.org", "timeout_s": 5})

    assert (await connector.get_data(CHANNELS, START, END)).empty


async def test_a_disconnected_one_answers_nothing() -> None:
    connector = await built()
    await connector.disconnect()

    with pytest.raises(RuntimeError, match="not connected"):
        await connector.get_data(CHANNELS, START, END)
    with pytest.raises(RuntimeError, match="not connected"):
        await connector.get_metadata(CHANNELS[0])


# -- whose past it holds: nobody's ------------------------------------------------


@pytest.mark.parametrize("baseline", ["virtual_accelerator", "live_standin", "epics"])
@pytest.mark.parametrize(
    "archiver",
    [
        {"type": NO_ARCHIVER},
        {"type": NO_ARCHIVER, "settings": {"url": "https://archiver.example.org"}},
        {"type": NO_ARCHIVER, NO_ARCHIVER: {"url": "https://archiver.example.org"}},
    ],
    ids=["bare", "settings-url", "own-name-url"],
)
def test_it_serves_no_target_and_every_target_is_told_so(archiver: dict, baseline: str) -> None:
    """Whatever its block holds: a url under it is not an archive it reads."""
    config = served(archiver, baseline=baseline)

    assert archive_targets(config) == frozenset()
    assert all(archive_withheld(config, target) for target in CONTROL_TARGETS)


# -- the pairing rule: nothing is invented ----------------------------------------


@pytest.mark.parametrize("machine", ["virtual_accelerator", "live_standin"])
def test_a_profile_pairing_a_simulated_machine_with_it_is_honest(machine: str) -> None:
    flat = {"control_system.type": machine, "archiver.type": NO_ARCHIVER}
    nested = {"control_system": {"type": machine}, "archiver": {"type": NO_ARCHIVER}}

    assert not pairing_in_profile(flat).is_invented_history
    assert not pairing_in_profile(nested).is_invented_history
    assert pairing_in_profile(flat).archiver_phrase == repr(NO_ARCHIVER)


@pytest.mark.parametrize("machine", ["virtual_accelerator", "live_standin"])
def test_a_rendered_config_pairing_a_simulated_machine_with_it_is_honest(machine: str) -> None:
    config = {"control_system": {"type": machine}, "archiver": {"type": NO_ARCHIVER}}

    assert not pairing_in_rendered_config(config).is_invented_history


@pytest.mark.parametrize("target", ["va", "standin"])
def test_a_session_may_switch_to_a_simulated_target_beside_it(target: str) -> None:
    config = {"control_system": {"type": "epics"}, "archiver": {"type": NO_ARCHIVER}}

    assert not pairing_for_target(config, target).is_invented_history


def test_a_profile_that_also_spells_the_mock_still_fails_closed() -> None:
    config = {"archiver.type": NO_ARCHIVER, "archiver": {"type": "mock_archiver"}}
    config["control_system.type"] = "virtual_accelerator"

    assert pairing_in_profile(config).is_invented_history
