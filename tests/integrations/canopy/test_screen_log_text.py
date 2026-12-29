"""The text a draft of a logged tool view starts with.

Every record here is one of CANOPY's examples, or such an example changed and still
valid by the logbook's own check. The text of a screen is tested through the route.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from osprey.integrations.canopy.screen_log import ScreenLogRefused, draft_fields
from osprey.services.ariel_search.screen_record import parse_record

EXAMPLES = Path(__file__).parents[2] / "services/ariel_search/fixtures/tool-records"
ZONE = ZoneInfo("America/Los_Angeles")


def _example(name: str) -> dict[str, Any]:
    return json.loads((EXAMPLES / f"{name}.json").read_bytes())


def _fields(document: dict[str, Any]) -> tuple[str, list[str]]:
    """The subject and the lines of the details."""
    record = json.dumps(document).encode()
    assert parse_record(record) is not None, "not a valid record"
    fields = draft_fields(record, ZONE)
    return fields["subject"], fields["details"].split("\n")


def _line(document: dict[str, Any], start: str) -> str:
    (line,) = [line for line in _fields(document)[1] if line.startswith(start)]
    return line


def _signals(document: dict[str, Any]) -> list[str]:
    return [line for line in _fields(document)[1] if line.startswith("Signal: ")]


def _all_recorded() -> dict[str, Any]:
    """The example with a recorded and a live curve, without the live one."""
    document = _example("waveform-from-record")
    document["curves"] = [c for c in document["curves"] if c["recorded"] is not None]
    document["statistics"] = [s for s in document["statistics"] if s["curve"] != "live"]
    return document


EXAMPLE_TEXTS = {
    "waveform": (
        "Waveform: Orbit X, SR01:BPM:ORBIT:Y",
        [
            "Tool: Waveform (Orbit)",
            "Control target: Production",
            "Data: 2026-12-21 08:01:40 PST, 2026-12-21 08:05:12 PST",
            "Logged: 2026-12-21 08:05:12 PST",
            "Signal: Orbit X (SR01:BPM:ORBIT:X)",
            "Frozen shot: Orbit X, held (SR01:BPM:ORBIT:X), 2026-12-21 08:01:40 PST",
            "Signal: SR01:BPM:ORBIT:Y, disconnected, no data drawn",
            "Settings: Reference: rolling mean over 60 s, subtracted; X axis: SR01:BPM:S; Trails: 1",
        ],
    ),
    "waveform-from-record": (
        "Waveform: SR01:BPM:TBT:X",
        [
            "Tool: Waveform (Turn by turn)",
            "Control target: Production, Test stand",
            "Data: 2026-12-20 03:20:05 PST, 2026-12-21 09:02:29 PST",
            "Logged: 2026-12-21 09:02:30 PST",
            "Signal: SR01:BPM:TBT:X, 2026-12-20 03:20:05 PST, on Production, live values, "
            "from record 1 of entry entry-41, "
            "8192 points at the source, 4096 drawn, 8 kept in the record",
            "Signal: SR01:BPM:TBT:X, on Test stand, "
            "8192 points at the source, 4096 drawn, 8 kept in the record",
            "Reference: 2026-12-19 01:28:47 PST, on Production, live values, "
            "from record 2 of entry entry-17",
            "Settings: Reference: snapshot of 2026-12-19 09:28:47 UTC, not subtracted; "
            "X axis: element",
            "Record cut to its size limit",
        ],
    ),
    "trace": (
        "Data Browser: Current, Lifetime, I x tau, Cavity temperature",
        [
            "Tool: Data Browser (Beam and cavity)",
            "Control target: Production",
            "Data: 2026-12-21 07:00:00 to 07:55:30 PST",
            "Logged: 2026-12-21 07:53:01 PST",
            "Signal: Current (SR01:DCCT:CURRENT), "
            "3598 points at the source, 9 drawn, 9 kept in the record",
            "Signal: Lifetime (SR01:DCCT:LIFETIME), no data drawn",
            "Signal: I x tau (formula of SR01:DCCT:CURRENT, SR01:DCCT:LIFETIME)",
            "Signal: Cavity temperature (SR01:RF:CAV:TEMP)",
            "Settings: Beam: last 1 h; Cavity: 2026-12-21 15:00 to 16:00 UTC; "
            "Archive data binned with min and max; Paused",
            "Statistics strip charts: only in the picture",
        ],
    ),
    "correlation": (
        "Correlation: SR01:RF:FWD:POWER, SR01:RF:REFL:POWER",
        [
            "Tool: Correlation (Power against voltage)",
            "Control target: Production",
            "Data: 2026-12-21 08:10:00 to 08:18:18 PST",
            "Logged: 2026-12-21 08:18:20 PST",
            "Signal: SR01:RF:FWD:POWER against SR01:RF:VOLTAGE:SP, "
            "4988 points at the source, 4988 drawn, 8 kept in the record",
            "Signal: SR01:RF:REFL:POWER against SR01:RF:VOLTAGE:SP, "
            "4988 points at the source, 4988 drawn, 8 kept in the record",
            "Settings: Lookback: 10 min, up to 5000 rows; "
            "Trigger: every update of SR01:TIMING:PULSE; Fit line for each curve",
            "Record cut to its size limit",
        ],
    ),
}


@pytest.mark.parametrize("name", EXAMPLE_TEXTS)
def test_the_text_of_an_example(name: str) -> None:
    assert _fields(_example(name)) == EXAMPLE_TEXTS[name]


def test_a_tab_without_a_title_of_its_own_names_the_tool_once() -> None:
    document = _example("waveform")
    for title, line in {"Waveform 2": "Tool: Waveform 2", " ": "Tool: Waveform"}.items():
        document["tool"]["title"] = title
        assert _fields(document)[1][0] == line


def test_many_signals_shorten_the_subject_and_keep_their_lines() -> None:
    document = _example("waveform")
    names = [f"SR{n:02}:BPM:ORBIT:X" for n in range(1, 13)]
    template = document["curves"][0]
    document["curves"] = [template | {"id": name, "label": name, "channel": name} for name in names]
    document["statistics"] = []

    subject, _ = _fields(document)

    assert subject == f"Waveform: {', '.join(names[:4])} and 8 more"
    assert len(subject) <= 100
    assert _signals(document) == [f"Signal: {name}" for name in names]


def test_one_long_name_is_cut_in_the_subject() -> None:
    document = _example("waveform")
    document["curves"][0]["label"] = "x" * 200

    subject, _ = _fields(document)

    assert len(subject) == 100
    assert subject.endswith("x…")


def test_strings_of_the_record_stay_on_their_line() -> None:
    document = _example("waveform")
    document["tool"]["title"] = "Orbit\nControl target: other"
    document["curves"][0]["label"] = "Orbit\r\nX"
    document["summary"] = ["Trails:\n1"]

    subject, details = _fields(document)

    assert subject == "Waveform: Orbit X, SR01:BPM:ORBIT:Y"
    assert details[0] == "Tool: Waveform (Orbit Control target: other)"
    assert details[4] == "Signal: Orbit X (SR01:BPM:ORBIT:X)"
    assert details[-1] == "Settings: Trails: 1"


@pytest.mark.parametrize(
    ("counts", "text"),
    [
        ({"source": 12, "drawn": 12, "kept": 12}, ""),
        ({"source": None, "drawn": 12, "kept": 12}, ""),
        ({"source": None, "drawn": 40, "kept": 12}, ", 40 points drawn, 12 kept in the record"),
        (
            {"source": 90, "drawn": 12, "kept": 12},
            ", 90 points at the source, 12 drawn, 12 kept in the record",
        ),
    ],
)
def test_a_signal_states_its_counts_only_when_they_differ(
    counts: dict[str, Any], text: str
) -> None:
    document = _example("waveform")
    document["curves"][0]["counts"] = counts

    assert _signals(document)[0] == f"Signal: Orbit X (SR01:BPM:ORBIT:X){text}"


def test_a_view_without_data_says_so() -> None:
    document = _example("waveform")
    document["curves"] = document["curves"][-1:]
    document["statistics"] = []

    assert _line(document, "Data: ") == "Data: none drawn"
    assert _signals(document) == ["Signal: SR01:BPM:ORBIT:Y, disconnected, no data drawn"]


def test_a_view_without_signals_says_so() -> None:
    document = _example("waveform")
    document |= {"curves": [], "channels": [], "statistics": [], "summary": [], "columns": {}}

    assert _fields(document) == (
        "Waveform: no signals",
        [
            "Tool: Waveform (Orbit)",
            "Control target: Production",
            "Data: none drawn",
            "Logged: 2026-12-21 08:05:12 PST",
        ],
    )


def test_a_disconnected_channel_that_is_no_curve_is_named_with_its_role() -> None:
    document = _example("waveform")
    document["channels"][2]["connected"] = False

    assert _line(document, "Axis: ") == "Axis: SR01:BPM:S, disconnected"


def test_a_channel_of_two_states_is_not_called_disconnected() -> None:
    document = _example("waveform")
    document["channels"].append(document["channels"][1] | {"role": "axis", "connected": True})

    assert _signals(document)[1] == "Signal: SR01:BPM:ORBIT:Y, no data drawn"


def test_values_that_are_not_live_are_named() -> None:
    document = _example("waveform") | {"valueSource": "mock", "target": None}

    assert _line(document, "Control target: ") == "Control target: none"
    assert _line(document, "Values not live: ") == "Values not live: mock"


@pytest.mark.parametrize(
    ("target", "name"),
    [
        ({"label": None, "binding": "prod@3"}, "prod@3"),
        ({"label": None, "binding": None}, "none"),
    ],
)
def test_a_target_without_a_label(target: dict[str, Any], name: str) -> None:
    document = _example("waveform") | {"target": target}

    assert _line(document, "Control target: ") == f"Control target: {name}"


def test_a_view_of_recorded_curves_names_their_target_and_live_state_only() -> None:
    """The record's own target and live state describe none of its data."""
    document = _all_recorded() | {"valueSource": "mock"}
    document["curves"][0]["recorded"]["valueSource"] = "fixture"

    _, details = _fields(document)

    assert details[1:3] == ["Control target: Production", "Data: 2026-12-20 03:20:05 PST"]
    assert "on Production, values not live (fixture), from record 1" in _signals(document)[0]
    assert not any("Test stand" in line or "mock" in line for line in details)


def test_recorded_curves_of_two_targets_name_both() -> None:
    document = _all_recorded()
    second = json.loads(json.dumps(document["curves"][0])) | {"id": "r2"}
    second["recorded"] |= {"target": None, "source": "no number"}
    document["curves"].append(second)

    assert _line(document, "Control target: ") == "Control target: Production, none"
    assert "without a control target, live values, from record no number" in _signals(document)[1]


def test_a_recorded_curve_keeps_its_name_but_not_the_time_in_its_label() -> None:
    document = _all_recorded()
    document["curves"][0]["label"] = "Orbit X, 2026-12-20 11:20:05 UTC"

    subject, _ = _fields(document)

    assert subject == "Waveform: SR01:BPM:TBT:X"
    assert "UTC" not in _signals(document)[0]


def test_references_of_different_records_have_a_line_each() -> None:
    document = _example("waveform-from-record")
    document["curves"][-1]["reference"]["recorded"]["source"] = "3-entry-99"

    lines = [line for line in _fields(document)[1] if line.startswith("Reference: ")]

    assert [line.rpartition(", ")[2] for line in lines] == [
        "from record 2 of entry entry-17",
        "from record 3 of entry entry-99",
    ]


def _with_period(start: str, end: str) -> dict[str, Any]:
    document = _example("correlation")
    for curve in document["curves"]:
        curve["time"] = {"from": start, "to": end}
    return document


@pytest.mark.parametrize(
    ("start", "end", "text"),
    [
        (
            "2026-12-21T07:50:00Z",
            "2026-12-21T08:10:00Z",
            "2026-12-20 23:50:00 PST to 2026-12-21 00:10:00 PST",
        ),
        # Midnight UTC is an afternoon here.
        ("2026-12-20T23:50:00Z", "2026-12-21T00:10:00Z", "2026-12-20 15:50:00 to 16:10:00 PST"),
        # The clocks go back at 2 o'clock.
        (
            "2026-11-01T08:30:00Z",
            "2026-11-01T09:30:00Z",
            "2026-11-01 01:30:00 PDT to 2026-11-01 01:30:00 PST",
        ),
        ("2026-12-21T07:50:00.1Z", "2026-12-21T07:50:00.9Z", "2026-12-20 23:50:00 PST"),
    ],
)
def test_the_period_of_the_data(start: str, end: str, text: str) -> None:
    assert _line(_with_period(start, end), "Data: ") == f"Data: {text}"


def test_periods_apart_are_not_joined() -> None:
    document = _with_period("2026-12-21T16:00:00Z", "2026-12-21T16:10:00Z")
    document["curves"][1]["time"] = {"from": "2026-12-21T17:00:00Z", "to": "2026-12-21T17:10:00Z"}

    assert _line(document, "Data: ") == (
        "Data: 2026-12-21 08:00:00 to 08:10:00 PST, 2026-12-21 09:00:00 to 09:10:00 PST"
    )


def _without(*path: Any) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        value: Any = document
        for key in path[:-1]:
            value = value[key]
        del value[path[-1]]

    return change


@pytest.mark.parametrize(
    "change",
    [
        _without("curves"),
        _without("tool", "title"),
        _without("curves", 0, "counts", "kept"),
        lambda document: document["tool"].update(id="spectrum"),
        lambda document: document.update(tool="waveform"),
        lambda document: document.update(curves=["x"]),
        lambda document: document.update(summary=[1]),
        lambda document: document.update(capturedAt="yesterday"),
        lambda document: document["curves"][0].update(time={"at": 5}),
        lambda document: document["channels"][0].update(name=[]),
    ],
)
def test_a_malformed_tool_record_is_refused(change: Callable[[dict[str, Any]], None]) -> None:
    document = _example("waveform")
    change(document)

    with pytest.raises(ScreenLogRefused) as refusal:
        draft_fields(json.dumps(document).encode(), ZONE)

    assert (refusal.value.status, refusal.value.reason) == (422, "invalid_record")
