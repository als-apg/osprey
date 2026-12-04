"""A scenario's ``requests`` as the seeder reads them from the built simulator view.

The view writer carries the block verbatim (pinned in ``test_simulator_view``);
here the read side: :func:`osprey.simulation.apply.view_scenarios` hands the
block back as plain lists and dicts, and the facility's parser takes it whole.
"""

from __future__ import annotations

from pathlib import Path

from osprey.simulation.apply import view_scenarios
from osprey_facility.scenario_requests import parse_requests
from tests._simulator_view import write_scenarios_view

REQUESTS = [
    {
        "kind": "access",
        "title": "Write the corrector setpoints",
        "text": "For the orbit study on Friday.",
        "sender": "bob",
        "when": {"days_ago": 4, "time": "10:00:00"},
        "facts": {"channel": "SR:HCM1:SP", "points": 3},
        "thread": [
            {"author": "carol", "when": {"days_ago": 3, "time": "09:00:00"}, "text": "Which?"}
        ],
        "outcome": {"state": "declined", "by": "carol", "reason": "Not this week."},
    },
    {
        "kind": "notice",
        "title": "Archiver maintenance Thursday",
        "text": "Read-only from 08:00 to 10:00.",
        "sender": "carol",
        "when": {"days_ago": 1, "time": "17:00:00"},
    },
]


def test_the_view_hands_back_a_scenarios_requests_as_plain_data(tmp_path: Path) -> None:
    write_scenarios_view(tmp_path, {"nominal": {}, "with-requests": {"requests": REQUESTS}})

    scenarios = view_scenarios(tmp_path)

    assert scenarios is not None
    raw = scenarios["with-requests"]["requests"]
    assert raw == REQUESTS
    assert isinstance(raw, list)
    assert all(isinstance(item, dict) for item in raw)
    assert "requests" not in scenarios["nominal"]


def test_the_viewed_block_parses_into_the_requests_the_scenario_states(tmp_path: Path) -> None:
    write_scenarios_view(tmp_path, {"nominal": {}, "with-requests": {"requests": REQUESTS}})

    raw = (view_scenarios(tmp_path) or {})["with-requests"]["requests"]
    parsed = parse_requests(raw, prefix="with-requests.requests")

    assert [r.title for r in parsed] == [item["title"] for item in REQUESTS]
    declined, notice = parsed
    assert declined.facts == {"channel": "SR:HCM1:SP", "points": 3}
    assert [m.author for m in declined.thread] == ["carol"]
    assert declined.outcome is not None
    assert (declined.outcome.state, declined.outcome.reason) == ("declined", "Not this week.")
    assert notice.kind == "notice"
    assert notice.outcome is None
