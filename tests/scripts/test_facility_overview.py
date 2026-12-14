"""The facility-overview generator reproduces the committed screens and refuses what it cannot draw.

``scripts/facility_demo/facility_overview.py`` renders the demo
library's ``facility/overview``, ``injector/booster/booster``, the twelve ``storage-ring/sectors/sector-NN``
screens and their vacuum and absorber details from the example facility's
channel and device records. A re-run must write the committed bytes, ``check`` must say so, and a
record set the drawing cannot hold must stop the run with a named error before
anything is written.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from osprey import repo_layout

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "facility_demo" / "facility_overview.py"
_SPEC = importlib.util.spec_from_file_location("facility_overview", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
gen = importlib.util.module_from_spec(_SPEC)
# import-time required because scripts/ is not a package: the generator is loaded
# by path and registered before exec so its dataclasses resolve their module.
sys.modules[_SPEC.name] = gen
_SPEC.loader.exec_module(gen)

LIBRARY = repo_layout.child_path(
    REPO_ROOT / "src" / "osprey" / "templates" / "apps" / "demo" / repo_layout.entry("web").path,
    "web",
    "canopy-library",
)
# The straights whose absorbers carry thermocouples, each with an absorber detail.
ABSORBER_STRAIGHTS = (2, 4, 5, 6, 7, 8, 9, 10, 11, 12)
GENERATED = (
    "screens/facility/overview.screen.json",
    "screens/injector/booster/booster.screen.json",
    *(f"screens/storage-ring/sectors/sector-{n:02d}.screen.json" for n in range(1, 13)),
    *(f"screens/storage-ring/sectors/_vacuum-{n:02d}.screen.json" for n in range(1, 13)),
    *(f"screens/storage-ring/sectors/_absorbers-{n:02d}.screen.json" for n in ABSORBER_STRAIGHTS),
)
DEVICES = gen.EXAMPLE_RECORDS.with_name(gen.DEVICES_FILE)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return gen._safe_load(gen.EXAMPLE_RECORDS.read_text(encoding="utf-8"))


@functools.cache
def _device_rows() -> list[dict]:
    return gen._safe_load(DEVICES.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def devices() -> dict[str, dict]:
    return {row["id"]: row for row in _device_rows()}


def _records(rows: list[dict], drop=lambda name: False, devices=None) -> object:
    if devices is None:
        devices = {row["id"]: row for row in _device_rows()}
    return gen.Records({row["id"]: row for row in rows if not drop(row["id"])}, devices)


@pytest.fixture(scope="module")
def rendered(rows) -> dict[str, str]:
    """One render of the example records into the committed library; tests only read it."""
    return gen.render(_records(rows), LIBRARY)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=120
    )


def test_a_rerun_reproduces_the_committed_bytes(rendered):
    files = rendered
    assert sorted(files) == sorted(GENERATED)
    for rel, text in files.items():
        assert (LIBRARY / rel).read_bytes() == text.encode("utf-8"), rel


def test_check_passes_on_the_committed_library():
    result = _run("check", "--library", str(LIBRARY))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""


def test_check_names_a_stale_file_and_writes_nothing(tmp_path):
    copy = tmp_path / "library"
    shutil.copytree(LIBRARY, copy)
    target = copy / GENERATED[0]
    target.write_bytes(target.read_bytes() + b"\n")
    before = target.read_bytes()
    result = _run("check", "--library", str(copy))
    assert result.returncode == 1
    assert f"stale: {GENERATED[0]}" in result.stderr
    assert f"stale: {GENERATED[1]}" not in result.stderr
    assert target.read_bytes() == before


def test_write_restores_the_committed_bytes(tmp_path):
    copy = tmp_path / "library"
    shutil.copytree(LIBRARY, copy)
    for rel in GENERATED:
        (copy / rel).unlink()
    result = _run("write", "--library", str(copy))
    assert result.returncode == 0, result.stderr
    for rel in GENERATED:
        assert (copy / rel).read_bytes() == (LIBRARY / rel).read_bytes(), rel


def test_the_output_is_deterministic_ascii_json(rows, rendered):
    first = rendered
    assert first == gen.render(_records(list(reversed(rows))), LIBRARY)
    for text in first.values():
        assert text.isascii()
        assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=True) + "\n"


def _ids(node: dict, widgets: list[str], rules: list[str]) -> None:
    widgets.append(node["id"])
    rules.extend(rule["id"] for rule in node.get("rules", []))
    for child in node.get("children", []):
        _ids(child, widgets, rules)


def test_widget_and_rule_ids_are_sequential(rendered):
    for text in rendered.values():
        widgets: list[str] = []
        rules: list[str] = []
        _ids(json.loads(text)["root"], widgets, rules)
        assert sorted(widgets) == [f"w-{i:03d}" for i in range(1, len(widgets) + 1)]
        assert sorted(rules) == [f"r-{i:03d}" for i in range(1, len(rules) + 1)]


def test_the_pinned_canopy_verdicts_are_the_generator_constants():
    """The viewer appends a tab for ``tab`` and hands a labelled channel's index to rules."""
    assert gen.NAVIGATION_TARGET == "tab"
    assert gen.LABELLED_INPUT_FORM == "index"


#: Record sets the drawing cannot hold: what is dropped, the error, what it names.
UNDRAWABLE = [
    (lambda n: n == "SR:OPS:MODE:RB", "MissingRecordError", "SR:OPS:MODE:RB"),
    (
        lambda n: n == "LN:RF:WATER:01:STATUS:ON",
        "MissingRecordError",
        "LN:RF:WATER:01:STATUS:ON",
    ),
    (lambda n: n == "SR:DIAG:BPM:72:STATUS:VALID", "GeometryMismatchError", "71 SR BPMs"),
    (lambda n: n.startswith("SR:MAG:QFA:24:"), "GeometryMismatchError", "23 SR QFA"),
    (
        lambda n: n == "SR:VAC:GAUGE:SR05:PRESSURE:RB",
        "MissingRecordError",
        "SR:VAC:GAUGE:SR05:PRESSURE:RB",
    ),
    (lambda n: n.startswith("SR:MAG:VCM:72:"), "GeometryMismatchError", "71 SR VCM"),
]


@pytest.mark.parametrize(("dropped", "error", "named"), UNDRAWABLE)
def test_what_the_drawing_cannot_hold_is_a_named_error(rows, dropped, error, named):
    with pytest.raises(getattr(gen, error), match=named):
        gen.render(_records(rows, dropped), LIBRARY)


@pytest.mark.parametrize(
    ("dropped", "error", "named"),
    # One record set per error class (a MissingRecordError, a
    # GeometryMismatchError): ``main`` maps every ``GeneratorError`` to the same
    # exit, stderr line and empty write, and the named-error test above proves
    # each set's own error and message.
    [UNDRAWABLE[0], UNDRAWABLE[2]],
)
def test_the_cli_stops_on_a_drawing_error_before_writing(rows, tmp_path, dropped, error, named):
    records = tmp_path / "channels.yaml"
    records.write_text(yaml.safe_dump([r for r in rows if not dropped(r["id"])]), encoding="utf-8")
    shutil.copy(DEVICES, tmp_path / gen.DEVICES_FILE)
    copy = tmp_path / "library"
    shutil.copytree(LIBRARY, copy)
    before = {rel: (copy / rel).read_bytes() for rel in GENERATED}
    result = _run("write", "--library", str(copy), "--records", str(records))
    assert result.returncode == 2
    assert f"{error}:" in result.stderr and named in result.stderr
    assert {rel: (copy / rel).read_bytes() for rel in GENERATED} == before


def test_an_sr_bpm_position_in_another_unit_is_a_named_error(rows):
    """The orbit constants are in the SR BPM positions' unit; a record in another stops the run."""
    assert gen.ORBIT_UNIT == "mm"
    moved = [
        {**row, "unit": "m"} if row["id"] == "SR:DIAG:BPM:07:POSITION:Y" else row for row in rows
    ]
    with pytest.raises(gen.UnitMismatchError, match="SR:DIAG:BPM:07:POSITION:Y"):
        gen.render(_records(moved), LIBRARY)


def test_a_device_without_its_record_is_a_named_error(rows, devices):
    """A sector places a device by its record; a device the records lack stops the run."""
    without = {d: r for d, r in devices.items() if d != "SR/ION-PUMP40"}
    with pytest.raises(gen.MissingRecordError, match="SR/ION-PUMP40"):
        gen.render(_records(rows, devices=without), LIBRARY)


def test_an_area_target_the_library_lacks_is_refused(rows, tmp_path):
    library = tmp_path / "library"
    shutil.copytree(LIBRARY, library)
    shutil.rmtree(library / "screens" / "injector" / "bts")
    with pytest.raises(gen.MissingScreenError, match="injector/bts/bts"):
        gen.render(_records(rows), library)


def test_the_scripts_readme_lists_the_generator():
    readme = (REPO_ROOT / "scripts" / "README.md").read_text(encoding="utf-8")
    assert "`facility_demo/facility_overview.py`" in readme
    assert "facility_overview.py check --library" in readme
