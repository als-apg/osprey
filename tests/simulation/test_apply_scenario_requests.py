"""Seeded requests (D19): a scenario's ``requests`` written once, on first start.

``activate_default_scenarios`` on the history target is the one path that
seeds, and only when Requests are on for the roster. Each event lands in the
spool of the login that authored it, back-dated against the persisted anchor,
with a stable entry id; the ``filed`` event carries ``seeded`` and no subject
key. A request that names a login off the roster, or an outcome by someone who
may not give it, is skipped whole. A second start and ``osprey sim apply``
write and remove nothing.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_record import contract as c
from osprey.deployment.compose_generator import spool_identity_dir
from osprey.requests import state as st
from osprey.requests.seeding import ORIGIN_SCENARIO, seed_scenario_requests, seeded_entry_id
from osprey.simulation.apply import activate_default_scenarios, apply_scenarios
from osprey_connectors.config import get_facility_timezone
from osprey_connectors.simulation.state import read_active_state
from osprey_connectors.workspace import resolve_simulation_state_dir
from tests._simulator_view import write_scenarios_view

HOST = "deployer"
ALICE = "alice"  # a person
BOB = "bob"  # a person
CAROL = "carol"  # a receiver

SCENARIO = "requests-demo"


def _when(days_ago: int, time: str) -> dict[str, Any]:
    return {"days_ago": days_ago, "time": time}


#: A waiting request with a thread, an accepted-then-live one, a declined one,
#: a withdrawn one and a Notice from a receiver.
REQUESTS: list[dict[str, Any]] = [
    {
        "kind": "machine_data",
        "title": "Archive the RF cavity temperatures",
        "text": "Please add the cavity temperatures to the archiver.",
        "sender": ALICE,
        "when": _when(3, "14:20:00"),
        "facts": {"channel": "SR:RF:TEMP"},
        "origin": "limits",
        "thread": [
            {"author": CAROL, "when": _when(2, "08:05:00"), "text": "Which cavities?"},
            {"author": ALICE, "when": _when(2, "09:00:00"), "text": "All four."},
        ],
    },
    {
        "kind": "access",
        "title": "Write the corrector setpoints",
        "text": "For the orbit study on Friday.",
        "sender": BOB,
        "when": _when(4, "10:00:00"),
        "outcome": {"state": "live", "by": CAROL, "when": _when(3, "11:00:00")},
    },
    {
        "kind": "environment",
        "title": "Install a plotting package",
        "text": "I need a newer plotting library.",
        "sender": ALICE,
        "when": _when(5, "16:00:00"),
        "outcome": {"state": "declined", "by": CAROL, "reason": "Already installed."},
    },
    {
        "kind": "publish",
        "title": "Publish the tune scan notebook",
        "text": "For the shift crew.",
        "sender": BOB,
        "when": _when(1, "13:00:00"),
        "outcome": {"state": "withdrawn", "by": BOB, "when": _when(1, "15:00:00")},
    },
    {
        "kind": "notice",
        "title": "Archiver maintenance Thursday",
        "text": "The archiver is read-only from 08:00 to 10:00.",
        "sender": CAROL,
        "when": _when(1, "17:00:00"),
    },
]


def _roster() -> dict[str, Any]:
    return {
        "enabled": True,
        "default_tier": "readonly",
        "users": [
            {"name": ALICE, "index": 0, "tier": "readwrite"},
            {"name": BOB, "index": 1, "tier": "readonly"},
            {"name": CAROL, "index": 2, "tier": "admin"},
        ],
    }


def _standing() -> dict[str, Any]:
    return {
        ALICE: {"person": True, "request_receiver": False},
        BOB: {"person": True, "request_receiver": False},
        CAROL: {"person": True, "request_receiver": True},
    }


def _config(*, requests_on: bool = True, roster: bool = True) -> dict[str, Any]:
    config: dict[str, Any] = {
        "deployment": {"host_identity": HOST, "request_standing": _standing()},
        "simulation": {"default_scenarios": [SCENARIO]},
        "requests": {"enabled": requests_on},
    }
    if roster:
        config["modules"] = {"web_terminals": _roster()}
    return config


def _project(root: Path, config: dict[str, Any], requests: list[dict[str, Any]]) -> Path:
    write_scenarios_view(root, {"nominal": {}, SCENARIO: {"requests": requests}})
    (root / "config.yml").write_text(yaml.safe_dump(config))
    return root


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)


def _lines(project: Path) -> dict[str, list[dict[str, Any]]]:
    """Every spool line under *project*, by the login whose spool holds it."""
    out: dict[str, list[dict[str, Any]]] = {}
    root = spool_identity_dir(project, ALICE).parent
    if not root.is_dir():
        return out
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        found = [
            json.loads(raw)
            for path in sorted(directory.iterdir())
            if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX)
            for raw in path.read_text().splitlines()
            if raw
        ]
        if found:
            out[directory.name] = found
    return out


def _all_lines(project: Path) -> list[dict[str, Any]]:
    return [line for lines in _lines(project).values() for line in lines]


def _fold(project: Path) -> dict[str, st.Request]:
    """The requests the written lines fold to, stamped as the record stamps them."""
    standing = {ALICE: st.STANDING_PERSON, BOB: st.STANDING_PERSON, CAROL: st.STANDING_RECEIVER}
    standing[HOST] = st.STANDING_HOST
    entries = []
    for order, (identity, line) in enumerate(
        sorted(
            ((identity, line) for identity, lines in _lines(project).items() for line in lines),
            key=lambda item: item[1]["ts"],
        )
    ):
        ts = datetime.fromisoformat(line["ts"])
        entries.append(
            c.Entry(
                key=c.spool_key(identity, line["entry_id"]),
                kind=line["kind"],
                ts=ts,
                identity=identity,
                body={**line["body"], c.STANDING_FIELD: standing[identity]},
                inserted_at=ts + timedelta(microseconds=order),
            )
        )
    return st.fold(entries, now=datetime.now(UTC))


def _anchor(config: dict[str, Any], project: Path) -> datetime:
    _, epoch = read_active_state(resolve_simulation_state_dir(config, project))
    assert epoch is not None
    return datetime.fromtimestamp(epoch, UTC).astimezone(get_facility_timezone())


def _first_start(tmp_path: Path, requests=REQUESTS, **config_kw) -> tuple[Path, dict]:
    config = _config(**config_kw)
    project = _project(tmp_path, config, requests)
    assert activate_default_scenarios(config, project) == ("nominal", SCENARIO)
    return project, config


# ---------------------------------------------------------------------------
# First start
# ---------------------------------------------------------------------------


def test_first_start_writes_each_event_into_its_authors_spool(tmp_path):
    project, _ = _first_start(tmp_path)

    by_login = {
        login: [line["body"][c.REQUEST_EVENT_FIELD] for line in lines]
        for login, lines in _lines(project).items()
    }
    assert sorted(by_login[ALICE]) == sorted(["filed", "reply", "filed"])
    assert sorted(by_login[BOB]) == sorted(["filed", "filed", "withdrawn"])
    assert sorted(by_login[CAROL]) == sorted(["reply", "accepted", "live", "declined", "filed"])
    assert HOST not in by_login
    assert all(line["kind"] == c.KIND_REQUEST for line in _all_lines(project))


def test_first_start_folds_to_the_scenarios_states(tmp_path):
    project, _ = _first_start(tmp_path)

    requests = {r.title: r for r in _fold(project).values()}
    assert len(requests) == len(REQUESTS)
    waiting = requests["Archive the RF cavity temperatures"]
    assert waiting.state == st.STATE_WAITING
    assert [(m.author, m.text) for m in waiting.thread] == [
        (CAROL, "Which cavities?"),
        (ALICE, "All four."),
    ]
    assert waiting.facts == {"channel": "SR:RF:TEMP"}
    assert waiting.origin == "limits"
    assert requests["Write the corrector setpoints"].state == st.STATE_LIVE
    assert requests["Write the corrector setpoints"].decided_by == CAROL
    declined = requests["Install a plotting package"]
    assert declined.state == st.STATE_DECLINED
    assert declined.reason == "Already installed."
    assert declined.origin == ORIGIN_SCENARIO
    assert requests["Publish the tune scan notebook"].state == st.STATE_WITHDRAWN
    notice = requests["Archiver maintenance Thursday"]
    assert notice.kind == st.KIND_NOTICE
    assert notice.sender == CAROL
    assert all(r.seeded for r in requests.values())
    assert all(r.subject_key is None for r in requests.values())


def test_first_start_marks_only_the_filed_event_seeded_and_sets_no_subject_key(tmp_path):
    project, _ = _first_start(tmp_path)

    for line in _all_lines(project):
        body = line["body"]
        if body[c.REQUEST_EVENT_FIELD] == "filed":
            assert body[c.REQUEST_SEEDED_FIELD] is True
            assert c.REQUEST_SUBJECT_KEY_FIELD not in body
        else:
            assert c.REQUEST_SEEDED_FIELD not in body


def test_first_start_back_dates_against_the_persisted_anchor(tmp_path):
    project, config = _first_start(tmp_path)
    anchor = _anchor(config, project)

    filed = {
        line["body"]["title"]: datetime.fromisoformat(line["ts"])
        for line in _all_lines(project)
        if line["body"][c.REQUEST_EVENT_FIELD] == "filed"
    }
    expected = datetime.combine(
        (anchor - timedelta(days=3)).date(),
        datetime.strptime("14:20:00", "%H:%M:%S").time(),
        tzinfo=anchor.tzinfo,
    )
    assert filed["Archive the RF cavity temperatures"] == expected
    for ts in filed.values():
        assert ts.tzinfo is not None
        assert ts <= anchor


def test_first_start_gives_an_untimed_outcome_a_time_after_the_request(tmp_path):
    project, _ = _first_start(tmp_path)
    lines = _all_lines(project)
    (declined,) = [ln for ln in lines if ln["body"][c.REQUEST_EVENT_FIELD] == "declined"]
    request_id = declined["body"][c.REQUEST_ID_FIELD]
    (filed,) = [
        ln
        for ln in lines
        if ln["body"][c.REQUEST_EVENT_FIELD] == "filed"
        and c.spool_key(ALICE, ln["entry_id"]) == request_id
    ]
    assert datetime.fromisoformat(declined["ts"]) > datetime.fromisoformat(filed["ts"])


def test_first_start_uses_stable_entry_ids(tmp_path):
    project, _ = _first_start(tmp_path)

    ids = {line["entry_id"] for line in _all_lines(project)}
    assert seeded_entry_id(SCENARIO, 0, "filed") in ids
    assert seeded_entry_id(SCENARIO, 0, "reply/1") in ids
    assert seeded_entry_id(SCENARIO, 1, "live") in ids
    assert all(c.is_token(i) for i in ids)
    assert len(ids) == len(_all_lines(project))

    again = tmp_path / "again"
    again.mkdir()
    project_two, _ = _first_start(again)
    assert {line["entry_id"] for line in _all_lines(project_two)} == ids


def test_a_reply_references_the_filed_entry_of_its_sender(tmp_path):
    project, _ = _first_start(tmp_path)
    lines = _all_lines(project)
    expected = c.spool_key(ALICE, seeded_entry_id(SCENARIO, 0, "filed"))
    replies = [ln for ln in lines if ln["body"][c.REQUEST_EVENT_FIELD] == "reply"]
    assert {r["body"][c.REQUEST_ID_FIELD] for r in replies} == {expected}


def test_an_event_by_the_host_goes_through_its_spool_with_via_host(tmp_path):
    requests = [
        {
            "kind": "access",
            "title": "Read the archive",
            "text": "For the lifetime study.",
            "sender": ALICE,
            "when": _when(2, "10:00:00"),
            "outcome": {"state": "accepted", "by": HOST},
        }
    ]
    project, _ = _first_start(tmp_path, requests)

    (accepted,) = _lines(project)[HOST]
    assert accepted["body"][c.REQUEST_EVENT_FIELD] == "accepted"
    assert accepted["body"][c.REQUEST_VIA_FIELD] == "host"


# ---------------------------------------------------------------------------
# Skipped requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"sender": "mallory"}, id="sender-off-the-roster"),
        pytest.param(
            {"thread": [{"author": "mallory", "when": _when(1, "09:00:00"), "text": "Hi."}]},
            id="thread-author-off-the-roster",
        ),
        pytest.param({"outcome": {"state": "accepted", "by": BOB}}, id="outcome-by-a-non-receiver"),
        pytest.param(
            {"outcome": {"state": "withdrawn", "by": CAROL}}, id="withdrawn-not-by-its-sender"
        ),
        pytest.param({"kind": "notice", "sender": BOB}, id="notice-from-a-non-receiver"),
    ],
)
def test_a_request_that_cannot_be_seeded_is_skipped_whole(tmp_path, caplog, bad):
    broken = {
        "kind": "access",
        "title": "Broken request",
        "text": "Never written.",
        "sender": ALICE,
        "when": _when(2, "10:00:00"),
        "thread": [{"author": CAROL, "when": _when(1, "08:00:00"), "text": "Seen."}],
        **bad,
    }
    good = REQUESTS[4]
    with caplog.at_level(logging.WARNING):
        project, _ = _first_start(tmp_path, [broken, good])

    lines = _all_lines(project)
    titles = {
        ln["body"].get("title") for ln in lines if ln["body"][c.REQUEST_EVENT_FIELD] == "filed"
    }
    assert titles == {good["title"]}
    assert all(ln["entry_id"] != seeded_entry_id(SCENARIO, 0, "filed") for ln in lines)
    assert all(ln["entry_id"] != seeded_entry_id(SCENARIO, 0, "reply/0") for ln in lines)
    skipped = [r for r in caplog.records if "Broken request" in r.getMessage()]
    assert len(skipped) == 1


# ---------------------------------------------------------------------------
# What writes nothing
# ---------------------------------------------------------------------------


def test_second_start_writes_and_removes_nothing(tmp_path):
    project, config = _first_start(tmp_path)
    before = _lines(project)

    assert activate_default_scenarios(config, project) == ()
    assert _lines(project) == before


def test_sim_apply_writes_and_removes_nothing(tmp_path):
    project, _ = _first_start(tmp_path)
    before = _lines(project)

    apply_scenarios(project, ["nominal", SCENARIO], seed_logbook=False, seed_archive=False)
    assert _lines(project) == before


def test_sim_apply_on_a_fresh_project_seeds_nothing(tmp_path):
    config = _config()
    project = _project(tmp_path, config, REQUESTS)

    apply_scenarios(project, [SCENARIO], seed_logbook=False, seed_archive=False)
    assert _lines(project) == {}


def test_requests_off_seeds_nothing(tmp_path):
    project, _ = _first_start(tmp_path, requests_on=False)
    assert _lines(project) == {}


def test_no_roster_seeds_nothing(tmp_path):
    project, _ = _first_start(tmp_path, roster=False)
    assert _lines(project) == {}


def test_record_off_seeds_nothing_and_still_activates(tmp_path, monkeypatch):
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    project, _ = _first_start(tmp_path)
    assert _all_lines(project) == []


def test_a_failing_seeder_never_stops_activation(tmp_path, monkeypatch):
    def _boom(*_a, **_kw):
        raise RuntimeError("seeder exploded")

    monkeypatch.setattr("osprey.requests.seeding.seed_scenario_requests", _boom)
    project, _ = _first_start(tmp_path)
    assert _lines(project) == {}


def test_the_seeder_never_raises_on_a_naive_anchor(tmp_path):
    config = _config()
    project = _project(tmp_path, config, REQUESTS)
    assert seed_scenario_requests(config, project, [SCENARIO], datetime(2026, 12, 1, 9)) == []
    assert _lines(project) == {}


def test_a_malformed_block_seeds_nothing_and_still_activates(tmp_path):
    project, _ = _first_start(tmp_path, [{"kind": "access"}])
    assert _lines(project) == {}
