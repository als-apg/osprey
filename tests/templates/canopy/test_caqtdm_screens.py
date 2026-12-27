"""The demo template's converted caQtDM display, ``storage-ring/vacuum-caqtdm/storage-ring-vacuum``.

``web/canopy/sources/storage-ring/vacuum-caqtdm`` holds two caQtDM files: the
storage-ring vacuum display and the sector row it includes twelve times, once per
sector. ``web/canopy/library/screens/storage-ring/vacuum-caqtdm`` holds what the PyDM
converter makes of them.

Converting the committed sources with the installed converter, which the contract
runs at the pinned commit, has to give the committed screens byte for byte. The
converter writes what it could not carry into a node's ``warnings``; both screens
have none. Importing PyDMConverter at module level carries the ``canopy`` mark.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from canopy_mcp import screens
from canopy_mcp.check.semantic import check_semantic
from canopy_mcp.store import DraftStore
from pydmconverter.react import convert_folder

from osprey import repo_layout

ROOT = Path(__file__).resolve().parents[3]
DEMO_TEMPLATE = ROOT / "src" / "osprey" / "templates" / "apps" / "demo"
LIBRARY = repo_layout.child_path(
    DEMO_TEMPLATE / repo_layout.entry("web").path, "web", "canopy-library"
)
SOURCES = LIBRARY.parent / "sources"
FOLDER = "storage-ring/vacuum-caqtdm"
EXAMPLE = ROOT / "src" / "osprey" / "templates" / "facilities" / "example"
TOP = f"{FOLDER}/storage-ring-vacuum"
EMBEDDED = f"{FOLDER}/_sector"

SECTORS = range(1, 13)
VALVE = "SR:VAC:VALVE:03"
# The display's limit for a high pressure: the simulated sector 3 gauge's warning limit.
HIGH_TORR = 2e-9
# The only finding: the valve's check box writes, and this server relays no writes.
WRITE_NOT_RELAYED = "write_not_relayed"


def _load(screen_id: str) -> dict:
    path = LIBRARY / "screens" / f"{screen_id}.screen.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _nodes(node: dict):
    yield node
    for child in node.get("children", []):
        yield from _nodes(child)


@pytest.fixture(scope="module")
def converted(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The caQtDM sources converted now, laid out as the library's ``screens/``."""
    out = tmp_path_factory.mktemp("converted")
    assert convert_folder(SOURCES, out, suffixes=[".ui"]) == (2, [])
    return out


def test_every_source_is_a_caqtdm_display() -> None:
    sources = sorted(p.relative_to(SOURCES).as_posix() for p in (SOURCES / FOLDER).rglob("*"))
    assert sources == [f"{EMBEDDED}.ui", f"{TOP}.ui"]
    for name in sources:
        classes = {w.get("class") for w in ET.parse(SOURCES / name).getroot().iter("widget")}
        assert classes - {"QWidget"}, name
        assert all(cls.startswith("ca") for cls in classes - {"QWidget"}), name


def test_converting_the_sources_gives_the_committed_screens(converted: Path) -> None:
    made = sorted(p.relative_to(converted).as_posix() for p in converted.rglob("*") if p.is_file())
    committed = sorted(
        p.relative_to(LIBRARY / "screens").as_posix()
        for p in (LIBRARY / "screens" / FOLDER).rglob("*")
        if p.is_file()
    )
    assert made == committed
    for name in made:
        assert (converted / name).read_bytes() == (LIBRARY / "screens" / name).read_bytes(), name


@pytest.mark.parametrize("screen_id", [TOP, EMBEDDED])
def test_the_converter_left_no_warning_and_the_semantic_check_passes(screen_id: str) -> None:
    doc = _load(screen_id)
    assert doc["metadata"]["source"] == {
        "type": "caqtdm-converter",
        "sourceFile": f"{screen_id}.ui",
    }
    assert {n["id"]: n["warnings"] for n in _nodes(doc["root"]) if n.get("warnings")} == {}
    assert {f.code for f in check_semantic(doc)} <= {WRITE_NOT_RELAYED}


def test_a_source_the_converter_cannot_carry_does_leave_a_warning(tmp_path: Path) -> None:
    """The ``warnings`` the test above reads is where the converter puts them."""
    edited = tmp_path / "sources"
    edited.mkdir()
    text = (SOURCES / f"{EMBEDDED}.ui").read_text(encoding="utf-8")
    assert text.count("C=1||") == 1
    (edited / "_sector.ui").write_text(text.replace("C=1||", "C%2||"), encoding="utf-8")
    assert convert_folder(edited, tmp_path / "out", suffixes=[".ui"]) == (1, [])
    doc = json.loads((tmp_path / "out" / "_sector.screen.json").read_text(encoding="utf-8"))
    assert [n["id"] for n in _nodes(doc["root"]) if n.get("warnings")]


def test_it_reads_the_demo_facilitys_own_channels() -> None:
    pvs = screens.expanded_pvs(_load(TOP), DraftStore(LIBRARY), TOP)
    expected = {"SR:DIAG:DCCT:01:CURRENT:RB"}
    for n in SECTORS:
        gauge = f"SR:VAC:GAUGE:SR{n:02d}"
        expected |= {f"{gauge}:PRESSURE:RB", f"{gauge}:STATUS:VALID", f"{gauge}:STATUS:TRIP"}
        expected |= {f"SR:VAC:VALVE:{v:02d}:POSITION:OPEN" for v in (n, n + 12)}
    expected |= {
        f"{VALVE}:{signal}"
        for signal in (
            "OPEN:SP",
            "POSITION:CLOSED",
            "STATUS:FAULT",
            "STATUS:MOVING",
            "STATUS:READY",
        )
    }
    assert set(pvs) == expected
    records = yaml.safe_load((EXAMPLE / "records" / "channels.yaml").read_text(encoding="utf-8"))
    channels = {record["id"]: record for record in records}
    assert expected - set(channels) == set()
    assert channels[f"{VALVE}:OPEN:SP"]["role"] == "setpoint"


def test_the_sector_row_is_included_once_per_sector() -> None:
    embedded = [n["props"] for n in _nodes(_load(TOP)["root"]) if n["type"] == "embedded-display"]
    assert [(e["file"], e["macros"]) for e in embedded] == [
        ("_sector.screen.json", {"S": f"{n:02d}", "V1": f"{n:02d}", "V2": f"{n + 12:02d}"})
        for n in SECTORS
    ]


def test_the_status_blinks_on_a_pressure_above_the_gauges_warning_limit() -> None:
    formulas = {f["name"]: f for f in _load(TOP)["formulas"]}
    assert formulas["vac_blink"]["periodMs"] == 1000
    watched = []
    for n in (1, 2, 3):
        formula = formulas[f"vac_high_{n}"]
        assert formula["expression"].count(f"> {HIGH_TORR}") == len(formula["bindings"]) == 4
        watched += formula["bindings"].values()
    assert watched == [f"SR:VAC:GAUGE:SR{n:02d}:PRESSURE:RB" for n in SECTORS]
    behaviours = yaml.safe_load(
        (EXAMPLE / "simulation" / "behaviours.yaml").read_text(encoding="utf-8")
    )
    limits = behaviours["SR:VAC:GAUGE:SR03:PRESSURE:RB"]["alarm_limits"]
    assert float(limits["warning"][1]) == HIGH_TORR


def test_the_gate_valve_is_the_only_control() -> None:
    [control] = [n for n in _nodes(_load(TOP)["root"]) if n["type"] == "pv-checkbox"]
    assert control["props"]["pv"] == f"{VALVE}:OPEN:SP"
    assert (control["props"]["onValue"], control["props"]["offValue"]) == (1, 0)
