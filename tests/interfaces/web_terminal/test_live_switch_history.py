"""``GET /api/live-switches/history``: the admin's own switch moves, named by their words.

The history is served only by the admin's own terminal process (the one
``web.config_panel.enabled`` marks); any other process answers an empty list.
Each entry names its switch by the manifest word, never by the switch's id, and
an expiry reads as the check coming back on by itself.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    HISTORY_NAME,
    STORE_ROOT_ENV,
    SWITCHABLE,
    WATCHDOG_SWITCH,
)
from osprey.interfaces.live_switches.store import Move, apply_move, expire_due
from osprey.interfaces.web_terminal.routes.live_switches import router
from osprey.interfaces.web_terminal.safety_switches import (
    MemoryStore,
    SafetySwitches,
    ServiceStore,
)
from osprey.settings_registry import registry

from .conftest import bare_route_app

URL = "/api/live-switches/history"


def _words() -> dict:
    for section in registry().sections:
        if section.id == "checks":
            return section.copy["live_switches"]
    raise AssertionError("the manifest has no checks section")


WORDS = _words()
HISTORY_WORDS = WORDS["history"]
SWITCH_WORDS = WORDS["switches"]


@pytest.fixture(autouse=True)
def _no_env_root(monkeypatch):
    monkeypatch.delenv(STORE_ROOT_ENV, raising=False)


def _registry(store) -> SafetySwitches:
    switches = SafetySwitches(store)
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    switches.register(CODE_REVIEW_SWITCH, "Code review")
    return switches


def _client(switches: SafetySwitches | None, *, admin: bool) -> TestClient:
    app = bare_route_app(router, safety_switches=switches, config_panel_enabled=admin)
    return TestClient(app)


def _login_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "live_switches" / "carol"
    directory.mkdir(parents=True)
    return directory


def _entries(client: TestClient) -> list[dict]:
    response = client.get(URL)
    assert response.status_code == 200
    return response.json()["entries"]


def _assert_no_switch_id(payload: object) -> None:
    """No key or value of *payload* is a switch id, and no entry carries ``name``."""
    text = json.dumps(payload)
    assert CODE_REVIEW_SWITCH not in text

    def walk(node: object) -> None:
        if isinstance(node, dict):
            assert "name" not in node
            for key, value in node.items():
                assert key not in SWITCHABLE
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        else:
            assert node not in SWITCHABLE

    walk(payload)


# ---- who is served ---- #


def test_a_non_admin_process_answers_an_empty_history():
    store = MemoryStore()
    switches = _registry(store)
    switches.set(WATCHDOG_SWITCH, on=False, by="carol", reason="tuning")

    with _client(switches, admin=False) as client:
        assert _entries(client) == []


def test_a_non_admin_process_never_reads_the_service_store(tmp_path):
    directory = _login_dir(tmp_path)
    apply_move(directory, Move(name=WATCHDOG_SWITCH, state="off"), by="carol", now=time.time())

    with _client(_registry(ServiceStore(directory)), admin=False) as client:
        assert _entries(client) == []


def test_no_registry_answers_an_empty_history():
    with _client(None, admin=True) as client:
        assert _entries(client) == []


def test_an_admin_with_no_moves_answers_an_empty_history():
    with _client(_registry(MemoryStore()), admin=True) as client:
        assert _entries(client) == []


# ---- the memory backend ---- #


def test_a_memory_move_carries_the_label_and_no_switch_id():
    switches = _registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by="carol", reason="long notebook run")
    switches.set(CODE_REVIEW_SWITCH, on=True, by="carol")

    with _client(switches, admin=True) as client:
        response = client.get(URL)
    entries = response.json()["entries"]

    assert [e["label"] for e in entries] == [SWITCH_WORDS[CODE_REVIEW_SWITCH]] * 2
    assert [e["says"] for e in entries] == [HISTORY_WORDS["turned_off"], HISTORY_WORDS["turned_on"]]
    assert entries[0]["by"] == "carol"
    assert entries[0]["reason"] == "long notebook run"
    assert entries[1]["reason"] is None
    _assert_no_switch_id(response.json())


def test_a_temporary_off_serves_its_end_time_as_an_epoch():
    switches = _registry(MemoryStore())
    before = time.time()
    switches.set(WATCHDOG_SWITCH, on=False, by="carol", until=before + 3600)

    with _client(switches, admin=True) as client:
        (entry,) = _entries(client)

    assert entry["label"] == SWITCH_WORDS[WATCHDOG_SWITCH]
    assert entry["until"] == pytest.approx(before + 3600)
    assert entry["at"] >= before


# ---- the service store ---- #


def test_service_history_names_switches_by_their_words(tmp_path):
    directory = _login_dir(tmp_path)
    now = time.time()
    apply_move(directory, Move(name=WATCHDOG_SWITCH, state="off"), by="carol", now=now)
    apply_move(
        directory,
        Move(name=CODE_REVIEW_SWITCH, state="off", reason="benchmarks"),
        by="carol",
        now=now + 1,
    )

    with _client(_registry(ServiceStore(directory)), admin=True) as client:
        response = client.get(URL)
    entries = response.json()["entries"]

    assert [e["label"] for e in entries] == [
        SWITCH_WORDS[WATCHDOG_SWITCH],
        SWITCH_WORDS[CODE_REVIEW_SWITCH],
    ]
    assert entries[1]["reason"] == "benchmarks"
    assert all(e["says"] == HISTORY_WORDS["turned_off"] for e in entries)
    _assert_no_switch_id(response.json())


def test_an_expiry_reads_as_came_back_on_by_itself(tmp_path):
    directory = _login_dir(tmp_path)
    now = time.time()
    apply_move(directory, Move(name=WATCHDOG_SWITCH, state="off", hours=1), by="carol", now=now)
    expire_due(directory, now=now + 7200)

    with _client(_registry(ServiceStore(directory)), admin=True) as client:
        response = client.get(URL)
    off, expiry = response.json()["entries"]

    assert off["kind"] == "move"
    assert off["says"] == HISTORY_WORDS["turned_off"]
    assert expiry["kind"] == "expiry"
    assert expiry["says"] == HISTORY_WORDS["came_back"]
    assert expiry["label"] == SWITCH_WORDS[WATCHDOG_SWITCH]
    # No one moved it: the entry names no mover.
    assert expiry["by"] is None
    assert expiry["at"] == pytest.approx(now + 3600)
    _assert_no_switch_id(response.json())


def test_an_unreadable_history_answers_empty(tmp_path):
    with _client(_registry(ServiceStore(tmp_path / "missing")), admin=True) as client:
        assert _entries(client) == []


def test_an_entry_for_a_switch_with_no_word_is_left_out(tmp_path):
    directory = _login_dir(tmp_path)
    (directory / HISTORY_NAME).write_text(
        json.dumps({"kind": "move", "name": "limits", "state": "off", "by": "x", "at": 1.0})
        + "\n"
        + json.dumps(
            {"kind": "move", "name": WATCHDOG_SWITCH, "state": "off", "by": "x", "at": 2.0}
        )
        + "\n"
        + json.dumps(["not", "an", "entry"])
        + "\n",
        encoding="utf-8",
    )

    with _client(_registry(ServiceStore(directory)), admin=True) as client:
        response = client.get(URL)
    entries = response.json()["entries"]

    assert [e["label"] for e in entries] == [SWITCH_WORDS[WATCHDOG_SWITCH]]
    assert "limits" not in json.dumps(response.json())
