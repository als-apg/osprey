"""A login's own start: one ordinary switch request, filed when its record opens.

``control_system.target_switch.start`` in a login file names the target that
login's sessions start on. The runtime half is one question asked by whichever
process opens the login's control-context record: has this login ever been
switched? When it has not (no record yet, or generation 0) and the start is
somewhere else, the opener files a switch request exactly as any surface does,
and the record's owner answers it through the one switch gate. Nothing else
moves: the deployment default stays the home the login comes back to.

The owner-side answer is pinned in the web terminal's suite
(``tests/interfaces/web_terminal/test_login_start_seed.py``); this suite pins the
request itself and the controls server's claim that files it.
"""

from __future__ import annotations

import os

import pytest

from osprey.mcp_server.control_system import login_start, server_context, target_state
from osprey_connectors import control_context
from osprey_connectors.control_context import ControlContext
from osprey_connectors.types import CONTROL_TARGETS
from tests.mcp_server._report_root import state_root as state_root

#: Every target configured: the simulator, the stand-in and the facility's machine.
_CONNECTORS = {
    "virtual_accelerator": {"gateways": {"read_only": {"address": "localhost", "port": 5074}}},
    "live_standin": {"gateways": {"read_only": {"address": "127.0.0.1", "port": 5094}}},
    "epics": {"gateways": {"read_only": {"address": "gw.example.org", "port": 5064}}},
}


def _config(start: object = None, *, connectors: dict | None = None) -> dict:
    """A rendered config on the simulator, with the login's start when given."""
    section: dict = {
        "type": "virtual_accelerator",
        "connector": dict(_CONNECTORS if connectors is None else connectors),
    }
    if start is not None:
        section["target_switch"] = {"start": start}
    return {"control_system": section}


def _requests() -> list[dict]:
    """Every switch request on disk, as its body."""
    paths = sorted(target_state.state_dir().glob(target_state.REQUEST_FILE_GLOB))
    return [body for body in (target_state.read_file(path) for path in paths) if body]


@pytest.fixture(autouse=True)
def _forget_the_parsed_record():
    control_context.invalidate_cache()
    yield
    control_context.invalidate_cache()


# -- the key ------------------------------------------------------------------


def test_the_key_is_one_leaf_of_the_target_switch_block():
    assert login_start.START_KEY == "control_system.target_switch.start"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_config("live"), "live"),
        (_config(" standin "), "standin"),
        (_config(), None),
        (_config(""), None),
        ({"control_system.target_switch.start": "live"}, "live"),
        ({}, None),
        (None, None),
    ],
    ids=["nested", "padded", "unstated", "blank", "dotted", "empty", "unreadable"],
)
def test_the_start_is_read_from_the_render(config, expected):
    assert login_start.login_start(config) == expected


# -- the request --------------------------------------------------------------


def test_an_unswitched_record_files_one_request_for_the_start():
    record = ControlContext(target="va", generation=0)

    request_id = login_start.request_login_start(record, _config("live"))

    assert request_id is not None
    [body] = _requests()
    assert body["request_id"] == request_id
    assert body["target"] == "live"
    assert body["requested_by_pid"] == os.getpid()


@pytest.mark.parametrize(
    ("record", "config"),
    [
        # The login has been switched: its record is its own answer.
        (ControlContext(target="va", generation=3), _config("live")),
        (ControlContext(target="live", generation=1), _config("live")),
        # Already where the login starts.
        (ControlContext(target="live", generation=0), _config("live")),
        # No start in the render.
        (ControlContext(target="va", generation=0), _config()),
        # A target this render does not configure.
        (
            ControlContext(target="va", generation=0),
            _config(
                "standin", connectors={"virtual_accelerator": _CONNECTORS["virtual_accelerator"]}
            ),
        ),
        # A word that is no target.
        (ControlContext(target="va", generation=0), _config("epics")),
        # No record to start from.
        (None, _config("live")),
    ],
    ids=[
        "switched",
        "switched-onto-the-start",
        "already-there",
        "no-start",
        "unconfigured",
        "not-a-target",
        "no-record",
    ],
)
def test_nothing_is_filed_otherwise(record, config):
    assert login_start.request_login_start(record, config) is None
    assert _requests() == []


def test_an_unwritable_directory_files_nothing_and_does_not_raise(monkeypatch):
    def refuse(_record):
        raise OSError("read-only file system")

    monkeypatch.setattr(target_state, "write_request", refuse)

    assert login_start.request_login_start(ControlContext("va", 0), _config("live")) is None


# -- the controls server's claim ------------------------------------------------


class TestTheServerClaimFilesTheStart:
    """A controls server that opens the record files the start; a follower does not."""

    @pytest.mark.usefixtures("control_context_root")
    def test_a_claim_of_an_absent_record_files_the_start(self):
        claimed = server_context.claim_control_context(
            baseline="va", targets=CONTROL_TARGETS, config=_config("standin")
        )

        assert claimed is not None and (claimed.target, claimed.generation) == ("va", 0)
        assert [body["target"] for body in _requests()] == ["standin"]

    def test_a_claim_of_a_switched_record_files_nothing(
        self, control_context_root, write_control_context
    ):
        write_control_context(control_context_root, target="va", generation=2, owned_by=None)

        server_context.claim_control_context(
            baseline="va", targets=CONTROL_TARGETS, config=_config("standin")
        )

        assert _requests() == []

    def test_a_follower_files_nothing(self, control_context_root, write_control_context):
        from osprey_connectors_tests._harness import owner as make_owner

        write_control_context(
            control_context_root,
            target="va",
            generation=0,
            owned_by=make_owner(control_context.OWNER_WEB_TERMINAL, pid=os.getpid(), port=8080),
        )

        server_context.claim_control_context(
            baseline="va", targets=CONTROL_TARGETS, config=_config("standin")
        )

        assert _requests() == []
