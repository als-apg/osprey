"""The demo template's converted Phoebus display, ``storage-ring/rf-phoebus/rf``.

``web/canopy/sources/storage-ring/rf-phoebus`` holds two Phoebus Display Builder
files: the storage-ring RF display and the cavity block it embeds twice, once per
cavity. ``web/canopy/library/screens/storage-ring/rf-phoebus`` holds what the PyDM
converter makes of them. The sources sit beside the library, not in it: a library
admits screens, images and a folder's channel index only.

The converter titles a screen after its file name. The display then gets its
proper title, ``Storage ring RF (Phoebus)``, as the one step after conversion.
Converting the committed sources with the installed converter, which the contract
runs at the pinned commit, and taking that step has to give the committed screens
byte for byte. So an edit to a source without a new conversion fails here, and so
does a converter that converts them differently. Importing PyDMConverter at module
level carries the ``canopy`` mark.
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
FOLDER = "storage-ring/rf-phoebus"
EXAMPLE_CHANNELS = (
    ROOT / "src" / "osprey" / "templates" / "facilities" / "example" / "records" / "channels.yaml"
)
TOP = "storage-ring/rf-phoebus/rf"
TITLE = "Storage ring RF (Phoebus)"
EMBEDDED = "storage-ring/rf-phoebus/_cavity"

CAVITY_SIGNALS = (
    "POWER:FWD",
    "POWER:REV",
    "STATUS:FAULT",
    "STATUS:INTERLOCK",
    "STATUS:READY",
    "TEMPERATURE:RB",
    "TUNER:RB",
    "TUNER:SP",
    "VOLTAGE:RB",
    "VOLTAGE:SP",
)
DCCT = ("CURRENT:RB", "LIFETIME:RB", "STATUS:VALID")
# The only warning: a text entry writes, and this server relays no writes.
WRITE_NOT_RELAYED = "write_not_relayed"


def _screen(screen_id: str) -> Path:
    return LIBRARY / "screens" / f"{screen_id}.screen.json"


def _nodes(node: dict):
    yield node
    for child in node.get("children", []):
        yield from _nodes(child)


@pytest.fixture(scope="module")
def converted(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The sources converted now, laid out as the library's ``screens/``."""
    out = tmp_path_factory.mktemp("converted")
    found, failed = convert_folder(SOURCES, out, suffixes=[".bob"])
    assert failed == []
    assert found == len(list(SOURCES.rglob("*.bob")))
    top = out / f"{TOP}.screen.json"
    text = top.read_text(encoding="utf-8")
    assert '"title": "rf",' in text
    top.write_text(text.replace('"title": "rf",', f'"title": "{TITLE}",', 1), encoding="utf-8")
    return out


def test_every_source_is_a_phoebus_display() -> None:
    sources = sorted(p.relative_to(SOURCES).as_posix() for p in SOURCES.rglob("*") if p.is_file())
    assert sources == [f"{FOLDER}/_cavity.bob", f"{FOLDER}/rf.bob"]
    for name in sources:
        root = ET.parse(SOURCES / name).getroot()
        assert (root.tag, root.get("version")) == ("display", "2.0.0"), name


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


def test_an_edited_source_no_longer_gives_the_committed_screen(tmp_path: Path) -> None:
    edited = tmp_path / "sources" / FOLDER
    edited.mkdir(parents=True)
    for source in (SOURCES / FOLDER).iterdir():
        text = source.read_text(encoding="utf-8")
        (edited / source.name).write_text(
            text.replace("Voltage readback", "Voltage"), encoding="utf-8"
        )
    found, failed = convert_folder(tmp_path / "sources", tmp_path / "out", suffixes=[".bob"])
    assert (found, failed) == (2, [])
    name = f"{FOLDER}/_cavity.screen.json"
    assert (tmp_path / "out" / name).read_bytes() != (LIBRARY / "screens" / name).read_bytes()


@pytest.mark.parametrize("screen_id", [TOP, EMBEDDED])
def test_the_converter_left_no_warning_and_the_semantic_check_passes(screen_id: str) -> None:
    doc = json.loads(_screen(screen_id).read_text(encoding="utf-8"))
    assert doc["metadata"]["source"] == {"type": "bob-converter"}
    assert [n["id"] for n in _nodes(doc["root"]) if n.get("meta")] == []
    findings = check_semantic(doc)
    assert [f for f in findings if f.severity == "error"] == []
    assert {f.code for f in findings} <= {WRITE_NOT_RELAYED}


def test_it_reads_the_demo_facilitys_own_channels() -> None:
    doc = json.loads(_screen(TOP).read_text(encoding="utf-8"))
    pvs = screens.expanded_pvs(doc, DraftStore(LIBRARY), TOP)
    expected = [f"SR:DIAG:DCCT:01:{signal}" for signal in DCCT] + [
        f"SR:RF:CAVITY:{n:02d}:{signal}" for n in (1, 2) for signal in CAVITY_SIGNALS
    ]
    assert sorted(pvs) == sorted(expected)
    records = yaml.safe_load(EXAMPLE_CHANNELS.read_text(encoding="utf-8"))
    channels = {record["id"]: record for record in records}
    assert [name for name in pvs if name not in channels] == []
    setpoints = [name for name in pvs if name.endswith(":SP")]
    assert all(channels[name].get("role") == "setpoint" for name in setpoints)


def test_the_cavity_block_is_embedded_once_per_cavity_and_opened_by_the_button() -> None:
    doc = json.loads(_screen(TOP).read_text(encoding="utf-8"))
    nodes = list(_nodes(doc["root"]))
    embedded = [n["props"] for n in nodes if n["type"] == "embedded-display"]
    assert [(e["file"], e["macros"]) for e in embedded] == [
        ("_cavity.screen.json", {"DEV": f"Cavity {n}", "P": f"SR:RF:CAVITY:{n:02d}"})
        for n in (1, 2)
    ]
    [button] = [n["props"] for n in nodes if n["props"].get("actions")]
    [action] = button["actions"]
    assert (action["type"], action["file"]) == ("open_display", "_cavity.screen.json")
    assert action["macros"] == embedded[0]["macros"]


def test_every_readback_shows_its_unit() -> None:
    for screen_id in (TOP, EMBEDDED):
        doc = json.loads(_screen(screen_id).read_text(encoding="utf-8"))
        fields = [n for n in _nodes(doc["root"]) if n["type"] in ("pv-label", "pv-text-input")]
        assert fields, screen_id
        assert all(n["props"].get("showUnits") is True for n in fields), screen_id
