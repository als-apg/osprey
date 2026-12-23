"""The control-target vocabulary: target kinds, venues and the default target.

The old spellings are refused, never aliased. A config value a deployment could
still write (``serving: served``) fails with a message that names the new one;
a Python name that was renamed is gone.
"""

from __future__ import annotations

import importlib

import pytest

from osprey_connectors import refusals, types, write_target
from osprey_connectors.control_system import _va_in_process_connector
from osprey_connectors.types import (
    CONTAINER,
    IN_PROCESS,
    SERVING_MODES,
    TARGET_LIVE,
    TARGET_STANDIN,
    TARGET_VA,
    VIRTUAL_ACCELERATOR,
    published_target_kind,
    resolve_serving,
    target_kind_by_name,
)

KINDS = {"real", "rehearsal", "virtual"}


def _va_section(serving: object) -> dict[str, object]:
    return {
        "type": VIRTUAL_ACCELERATOR,
        "connector": {VIRTUAL_ACCELERATOR: {"serving": serving}},
    }


# -- venues -----------------------------------------------------------------


def test_the_venues_are_container_and_in_process() -> None:
    assert (CONTAINER, IN_PROCESS) == ("container", "in_process")
    assert SERVING_MODES == (CONTAINER, IN_PROCESS)


@pytest.mark.parametrize("serving", [CONTAINER, IN_PROCESS])
def test_a_stated_venue_resolves_to_itself(serving: str) -> None:
    assert resolve_serving(_va_section(serving)) == serving


def test_a_simulator_with_no_venue_runs_in_its_container() -> None:
    assert resolve_serving({"type": VIRTUAL_ACCELERATOR}) == CONTAINER


def test_the_retired_served_value_is_refused_naming_container() -> None:
    with pytest.raises(ValueError, match="'container'") as raised:
        resolve_serving(_va_section("served"))
    assert "served" in str(raised.value)


def test_the_in_process_journal_and_log_records_say_in_process() -> None:
    assert _va_in_process_connector.JOURNAL_DIR == "in_process"


# -- target kinds -----------------------------------------------------------


def test_va_is_virtual_by_its_name() -> None:
    assert target_kind_by_name({"type": VIRTUAL_ACCELERATOR}, TARGET_VA) == "virtual"
    assert published_target_kind(TARGET_VA, state_dir=None) == "virtual"


def test_every_kind_has_a_banner_and_refusal_words() -> None:
    assert set(write_target.KIND_BANNERS) == KINDS
    assert set(refusals.KIND_WORDS) == KINDS
    assert write_target.KIND_BANNERS["virtual"].startswith("Virtual")


def test_no_refusal_word_calls_a_simulator_target_a_machine() -> None:
    assert "machine" not in refusals.KIND_WORDS["virtual"]
    assert "machine" not in refusals.KIND_WORDS["rehearsal"]


# -- retired Python names ---------------------------------------------------


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("osprey_connectors.types", "baseline_target"),
        ("osprey_connectors.types", "SERVED"),
    ],
)
def test_a_retired_name_is_gone(module: str, name: str) -> None:
    assert not hasattr(importlib.import_module(module), name)
    assert name not in importlib.import_module(module).__all__


def test_the_default_target_is_the_name_for_the_deployments_own() -> None:
    assert types.default_target({"type": VIRTUAL_ACCELERATOR}) == TARGET_VA
    assert types.default_target({"type": "standin"}) == TARGET_STANDIN
    assert types.default_target({"type": "epics"}) == TARGET_LIVE


# -- the stand-in's connector type ------------------------------------------


def test_the_stand_ins_connector_type_is_the_targets_name() -> None:
    assert types.STANDIN == "standin" == TARGET_STANDIN
    assert types.resolve_target({"type": "epics"}, TARGET_STANDIN) == "standin"
    assert not hasattr(types, "LIVE_STANDIN")


def test_the_retired_stand_in_type_names_the_new_one() -> None:
    message = types.retired_type_message("live_standin")
    assert message.startswith("`live_standin` is retired")
    assert "`control_system.type: standin`" in message
    assert "`control_system.connector.standin`" in message
    assert "`services.standin`" in message
    assert "osprey init --revalidate" in message


def test_a_deployment_stating_the_retired_stand_in_type_is_refused() -> None:
    from osprey_connectors.factory import ConnectorFactory

    with pytest.raises(ValueError, match="the stand-in's connector type is `standin`"):
        ConnectorFactory.build_control_system_connector({"type": "live_standin"})


@pytest.mark.parametrize("target", [TARGET_LIVE, TARGET_VA, TARGET_STANDIN])
def test_a_retired_stand_in_block_is_refused_whatever_the_target(target: str) -> None:
    section = {"type": "epics", "connector": {"live_standin": {"gateways": {}}}}
    with pytest.raises(ValueError, match="`control_system.connector.standin`"):
        types.resolve_target(section, target)
