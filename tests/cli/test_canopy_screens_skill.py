"""The ``canopy-screens`` skill: a build-time guide to the project's CANOPY screen library.

The guide is read from the library the deployment ships, so every library screen is
in it under its ``ref``, and each screen lists the devices it draws or binds by their
labels. The demo build renders it; a project without the CANOPY panel
renders none.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from osprey.integrations.canopy.screen_guide import (
    _guide_facility,
    build_screen_guide,
    compress,
    screen_guide_context,
)
from tests._builds import BuiltProject
from tests._facility_file import FACILITY_V6, write_facility_document, write_facility_v4

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "src/osprey/templates/apps/demo/web/canopy/library"
SKILL = Path(".claude/skills/canopy-screens/SKILL.md")
_RUN = re.compile(r"^(?P<stem>.*?)(?P<first>\d+)–(?P<last>\d+)$")


def _labels(screen, system: str) -> list[str]:
    """The labels a guide screen lists under ``system``."""
    return [label for name, labels in screen.devices if name == system for label in labels]


def _expand(labels: list[str]) -> set[str]:
    """The labels a compressed list stands for."""
    out = set()
    for label in labels:
        match = _RUN.match(label)
        if match is None:
            out.add(label)
            continue
        width = len(match["first"])
        out |= {
            f"{match['stem']}{n:0{width}d}"
            for n in range(int(match["first"]), int(match["last"]) + 1)
        }
    return out


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (["BPM 39", "BPM 37", "BPM 38"], ["BPM 37–39"]),
        (["EPU7", "EPU8"], ["EPU7", "EPU8"]),
        ([f"BPM {n:02d}" for n in range(1, 73)], ["BPM 01–72"]),
        (["QF 13", "QF 14", "SEK", "IG ST07A"], ["IG ST07A", "QF 13", "QF 14", "SEK"]),
        (["U1", "U14", "U9", "U10", "U11"], ["U1", "U9", "U10", "U11", "U14"]),
    ],
)
def test_compress_writes_numbered_runs_first_to_last(labels, expected) -> None:
    assert compress(labels) == expected


def test_the_guide_holds_every_library_screen_and_what_it_opens(
    built_demo: BuiltProject,
) -> None:
    guide = build_screen_guide(LIBRARY, built_demo.facility)
    files = sorted((LIBRARY / "screens").rglob("*.screen.json"))
    refs = [f"library/{p.relative_to(LIBRARY / 'screens').as_posix()[:-12]}" for p in files]
    assert [s.ref for s in guide.screens] == refs
    assert not guide.warnings
    by_ref = {s.ref: s for s in guide.screens}
    assert {f"library/storage-ring/sectors/sector-{n:02d}" for n in range(1, 13)} <= set(
        by_ref["library/facility/overview"].opens
    )
    assert by_ref["library/storage-ring/sectors/sector-07"].opens == (
        "library/storage-ring/orbit-feedback",
        "library/storage-ring/sectors/_absorbers-07",
        "library/storage-ring/sectors/_vacuum-07",
    )
    assert by_ref["library/storage-ring/sectors/_vacuum-07"].is_sub_screen
    assert [system for system, _ in by_ref["library/facility/overview"].devices] == [
        "BR",
        "BTS",
        "GTL",
        "LN",
        "LTB",
        "SR",
    ]


def test_each_sector_lists_its_bpms_pumps_gauges_valves_and_insertion_devices(
    built_demo: BuiltProject,
) -> None:
    """Every such device the records place in a sector is on that sector's screen, by label."""
    facility = built_demo.facility
    guide = {s.ref: s for s in build_screen_guide(LIBRARY, facility).screens}
    classes = {"BeamPositionMonitor", "Pump", "InsertionDevice", "Gauge", "Valve"}
    for n in range(1, 13):
        placed = {
            d["label"].split(" (")[0]
            for d in facility["devices"]
            if d.get("place") == f"SR/SECT{n}" and d.get("class") in classes
        }
        assert placed, n
        shown = _expand(_labels(guide[f"library/storage-ring/sectors/sector-{n:02d}"], "SR"))
        assert placed <= shown, (n, sorted(placed - shown))
    assert {"EPU7", "EPU8", "BPM 37", "ION-PUMP 38"} <= _expand(
        _labels(guide["library/storage-ring/sectors/sector-07"], "SR")
    )


def test_the_build_renders_the_skill_from_the_library(
    built_demo: BuiltProject,
) -> None:
    text = (built_demo.build_dir / SKILL).read_text(encoding="utf-8")
    assert text.startswith("---\nname: canopy-screens\n")
    for path in sorted((LIBRARY / "screens").rglob("*.screen.json")):
        ref = f"library/{path.relative_to(LIBRARY / 'screens').as_posix()[:-12]}"
        assert f"`{ref}`" in text, ref
    sector = text.split("— `library/storage-ring/sectors/sector-07`", 1)[1].split("\n### ", 1)[0]
    assert "- SR: " in sector and "EPU7" in sector and "ION-PUMP 37–42" in sector
    # The bare tools open empty; each seeded view is a collection member's own query.
    assert "`open_tool` with `tool: waveform`" not in text
    assert "Collection **Demo**" in text
    assert "Septum pulse (waveform on `pv=SR:MAG:SEPTUM:01:CURRENT:WAVEFORM&persist=10`)" in text


def test_a_project_without_the_canopy_panel_gets_no_guide(tmp_path: Path) -> None:
    assert screen_guide_context({"web": {"panels": {}}}, tmp_path) is None
    assert (
        screen_guide_context({"web": {"panels": {"canopy": {"enabled": False}}}}, tmp_path) is None
    )


# --- the facility file the guide labels devices from --------------------------------

_GUIDE_LOGGER = "osprey.integrations.canopy.screen_guide"


@pytest.mark.foreign_header
def test_a_v3_facility_file_is_not_used_and_the_warning_names_the_rebuild(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_facility_document(
        tmp_path, {"devices": [{"id": "SR/BPM1"}]}, schema="osprey.facility.facility/3"
    )

    with caplog.at_level(logging.WARNING, logger=_GUIDE_LOGGER):
        assert _guide_facility(path) is None

    [record] = [r for r in caplog.records if r.name == _GUIDE_LOGGER]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "canopy screen guide: the facility file is not used: "
        f"{path} is osprey.facility.facility/3; this reader reads {FACILITY_V6} "
        "-- rebuild with osprey build"
    )


@pytest.mark.foreign_header
def test_a_header_less_or_non_object_facility_file_is_not_used(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for payload, schema in (({"devices": []}, None), ([1, 2], FACILITY_V6)):
        path = write_facility_document(tmp_path, payload, schema=schema)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=_GUIDE_LOGGER):
            assert _guide_facility(path) is None
        assert ["rebuild with osprey build" in r.getMessage() for r in caplog.records] == [True]


def test_an_unparsable_facility_file_is_not_used_and_the_warning_names_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "facility.json"
    path.write_text("{", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=_GUIDE_LOGGER):
        assert _guide_facility(path) is None

    [record] = [r for r in caplog.records if r.name == _GUIDE_LOGGER]
    assert record.getMessage().startswith(
        f"canopy screen guide: the facility file is not used: {path}: "
    )


def test_a_missing_facility_file_is_none_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=_GUIDE_LOGGER):
        assert _guide_facility(tmp_path / "facility.json") is None

    assert [r for r in caplog.records if r.name == _GUIDE_LOGGER] == []


def test_a_v4_facility_file_is_read_as_before(tmp_path: Path) -> None:
    document = {"devices": [{"id": "SR/BPM1"}]}
    path = write_facility_v4(tmp_path, document)

    assert _guide_facility(path) == {**document, "schema": FACILITY_V6}
