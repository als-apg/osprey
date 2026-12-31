"""``machine_state.yaml``: read at S1, carried into the facility file in the file's order."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility.build import build_facility
from osprey_facility.combine import combine
from osprey_facility.errors import FacilityBuildError
from osprey_facility.render import facility_bytes
from osprey_facility.sources import load_sources
from osprey_facility.validate import FACILITY_HEADER
from osprey_facility_tests._harness import NO_EXTRA_CHECKS

FILE = "machine_state.yaml"

_CHANNELS = [
    {"id": "DEMO:A", "role": "setpoint", "value_type": "float"},
    {"id": "DEMO:B", "role": "readback", "value_type": "float"},
    {"id": "DEMO:C", "role": "setpoint", "value_type": "float"},
]

#: Not in alphabetical order, neither by channel nor by system.
_LIST = [
    {"channel": "DEMO:C", "system": "Valves", "kind": "switch"},
    {"channel": "DEMO:A", "system": "Cooling", "limit": {"absolute": 0.5}},
    {"channel": "DEMO:B", "kind": "reading", "limit": {"relative": 0.01}},
]


def _write(root: Path, files: dict[str, Any]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False)
        path.write_text(text, encoding="utf-8")
    return root


def _built(root: Path, files: dict[str, Any]) -> bytes:
    tree = _write(root, {"records/channels.yaml": _CHANNELS, **files})
    return facility_bytes(build_facility(tree, project_name="demo", extra_checks=NO_EXTRA_CHECKS))


def _one_error(root: Path, content: Any) -> FacilityBuildError:
    errors = load_sources(_write(root, {FILE: content})).errors
    assert len(errors) == 1, [e.format_message() for e in errors]
    return errors[0]


def test_the_list_is_read_as_written(tmp_path: Path) -> None:
    loaded = load_sources(_write(tmp_path, {FILE: _LIST}))
    assert loaded.errors == []
    assert loaded.sources.machine_state == _LIST


def test_the_facility_file_keeps_the_order_of_the_list(tmp_path: Path) -> None:
    document = json.loads(_built(tmp_path, {FILE: _LIST}))
    assert document["machine_state"] == _LIST
    assert document["schema"] == FACILITY_HEADER


def test_the_combined_list_is_a_copy_of_the_sources(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, {FILE: copy.deepcopy(_LIST)})).sources
    combine(sources).document["machine_state"][1]["limit"]["absolute"] = 9.0
    assert sources.machine_state == _LIST


@pytest.mark.parametrize("text", ["", "# no channels yet\n", "[]\n"])
def test_an_empty_list_builds_the_same_bytes_as_no_list(tmp_path: Path, text: str) -> None:
    without = _built(tmp_path / "without", {})
    assert "machine_state" not in json.loads(without)
    assert _built(tmp_path / "empty", {FILE: text}) == without


def test_the_list_adds_its_section_and_changes_nothing_else(tmp_path: Path) -> None:
    document = json.loads(_built(tmp_path / "with", {FILE: _LIST}))
    del document["machine_state"]
    assert document == json.loads(_built(tmp_path / "without", {}))


@pytest.mark.parametrize(
    ("entry", "key"),
    [
        pytest.param({"channel": "DEMO:A", "label": "x"}, "label", id="entry"),
        pytest.param({"channel": "DEMO:A", "limit": {"percent": 1}}, "percent", id="limit"),
    ],
)
def test_an_unknown_key_is_refused_by_its_channel(
    tmp_path: Path, entry: dict[str, Any], key: str
) -> None:
    error = _one_error(tmp_path, [entry])
    assert error.kind == "source-invalid"
    assert (error.record_kind, error.record_id) == ("channel", "DEMO:A")
    assert error.sources == (FILE,)
    assert f"unknown key `{key}`" in error.detail


@pytest.mark.parametrize(
    ("content", "where"),
    [
        pytest.param({"channel": "DEMO:A"}, FILE, id="not-a-list"),
        pytest.param(["DEMO:A"], f"{FILE}.0", id="not-a-mapping"),
        pytest.param([{"system": "Cooling"}], f"{FILE}.0.channel", id="no-channel"),
    ],
)
def test_a_file_that_names_no_channel_is_refused_by_its_place(
    tmp_path: Path, content: Any, where: str
) -> None:
    error = _one_error(tmp_path, content)
    assert error.kind == "source-invalid"
    assert error.record_id == where
    assert error.sources == (FILE,)
