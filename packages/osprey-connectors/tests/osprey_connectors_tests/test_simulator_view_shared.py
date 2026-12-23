"""One process reads a simulator view once, and again only when a file of it changed."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.directory._simulator import SimulatorDirectory
from osprey_connectors.service_answers import BackendSpec
from osprey_connectors.simulation import view as view_module
from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    ADDRESSES_SCHEMA,
    BEHAVIOURS_FILE,
    BEHAVIOURS_SCHEMA,
    SCENARIOS_FILE,
    SCENARIOS_SCHEMA,
    VARIABLES_FILE,
    VARIABLES_SCHEMA,
    VIEW_RELPATH,
    SimulatorView,
)

#: Older than the time a written file's stat takes to be trusted.
_SETTLED_S = 60.0


@pytest.fixture(autouse=True)
def _no_view_held() -> Iterator[None]:
    """Each test starts and ends with no view held by the process."""
    view_module._OPENED.clear()
    yield
    view_module._OPENED.clear()


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of each view file parsed, in order."""
    seen: list[str] = []
    real = json.loads

    def counting(text: str, *args: Any, **kwargs: Any) -> Any:
        parsed = real(text, *args, **kwargs)
        if isinstance(parsed, dict) and str(parsed.get("schema", "")).startswith("osprey.facility"):
            seen.append(str(parsed["schema"]))
        return parsed

    monkeypatch.setattr(view_module.json, "loads", counting)
    return seen


def _settle(path: Path) -> None:
    """Date ``path``'s last write well before now."""
    then = time.time() - _SETTLED_S
    os.utime(path, (then, then))


def _write(view_dir: Path, *, code: str = "FAC", settled: bool = True) -> Path:
    view_dir.mkdir(parents=True, exist_ok=True)
    wiring = {
        "id": "w1",
        "inputs": [{"address": "FAC:MAG:01:SP"}],
        "direction": "write",
        "engine_role": "setpoint",
        "plane": "x",
        "refresh": "pass",
        "engine": {"fields": [1, 2, {"deep": [3]}]},
    }
    channel = {
        "address": "FAC:MAG:01:SP",
        "role": "setpoint",
        "pair": "FAC:MAG:01:SP",
        "value_type": "float",
        "unit": "A",
        "description": "A magnet. Its current.",
        "writable": True,
        "value_range": None,
        "owner": "RING",
        "on": None,
    }
    model = {
        "name": "RING",
        "engine": "pyat",
        "simulated": True,
        "settings": {"harmonics": [1, 2]},
        "wiring": [wiring],
    }
    documents = {
        ADDRESSES_FILE: {
            "schema": ADDRESSES_SCHEMA,
            "channels": ["FAC:MAG:01:SP"],
            "status": [f"{code}:SIM:RING:STATUS"],
        },
        VARIABLES_FILE: {
            "schema": VARIABLES_SCHEMA,
            "code": code,
            "models": [model],
            "channels": [channel],
        },
    }
    for name, document in documents.items():
        (view_dir / name).write_text(json.dumps(document), encoding="utf-8")
        if settled:
            _settle(view_dir / name)
    return view_dir


def test_a_second_open_is_given_the_view_the_first_read(tmp_path: Path, parses: list[str]) -> None:
    _write(tmp_path)

    first = SimulatorView.open(tmp_path)
    first.models()
    second = SimulatorView.open(tmp_path)
    second.models()
    second.status_addresses()

    assert second is first
    assert parses == [ADDRESSES_SCHEMA, VARIABLES_SCHEMA]


def test_find_of_a_project_reads_its_view_once(tmp_path: Path, parses: list[str]) -> None:
    _write(tmp_path / VIEW_RELPATH)

    for _ in range(3):
        found = SimulatorView.find(tmp_path)
        assert found is not None
        assert [model.name for model in found.physics_models()] == ["RING"]

    assert parses == [ADDRESSES_SCHEMA, VARIABLES_SCHEMA]


def test_a_changed_file_is_read_again(tmp_path: Path, parses: list[str]) -> None:
    _write(tmp_path)
    first = SimulatorView.open(tmp_path)
    assert first.code == "FAC"

    _write(tmp_path, code="OTHER")
    second = SimulatorView.open(tmp_path)

    assert second is not first
    assert second.code == "OTHER"
    assert parses.count(VARIABLES_SCHEMA) == 2


def test_a_touched_file_is_read_again(tmp_path: Path) -> None:
    _write(tmp_path)
    first = SimulatorView.open(tmp_path)

    later = time.time() - _SETTLED_S / 2
    os.utime(tmp_path / VARIABLES_FILE, (later, later))

    assert SimulatorView.open(tmp_path) is not first


def test_a_file_that_appears_is_read(tmp_path: Path) -> None:
    _write(tmp_path)
    variables = (tmp_path / VARIABLES_FILE).read_text(encoding="utf-8")
    (tmp_path / VARIABLES_FILE).unlink()
    first = SimulatorView.open(tmp_path)

    (tmp_path / VARIABLES_FILE).write_text(variables, encoding="utf-8")
    _settle(tmp_path / VARIABLES_FILE)
    second = SimulatorView.open(tmp_path)

    assert second is not first
    assert second.code == "FAC"


def test_a_file_just_written_is_not_held(tmp_path: Path) -> None:
    _write(tmp_path, settled=False)

    assert SimulatorView.open(tmp_path) is not SimulatorView.open(tmp_path)


def test_the_constructor_reads_afresh(tmp_path: Path) -> None:
    _write(tmp_path)

    assert SimulatorView(tmp_path) is not SimulatorView.open(tmp_path)


def test_threads_asking_first_parse_once(tmp_path: Path, parses: list[str]) -> None:
    _write(tmp_path)
    start = threading.Barrier(8)
    views: list[SimulatorView] = []
    models: list[tuple[Any, ...]] = []

    def ask() -> None:
        start.wait()
        view = SimulatorView.open(tmp_path)
        views.append(view)
        models.append(view.models())

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(views) == 8
    assert all(view is views[0] for view in views)
    assert all(read is models[0] for read in models)
    assert parses == [ADDRESSES_SCHEMA, VARIABLES_SCHEMA]


def test_a_wiring_record_shares_nothing_with_the_file_as_parsed(tmp_path: Path) -> None:
    view = SimulatorView.open(_write(tmp_path))

    binding = view.bindings()[0]
    binding.record["engine"]["fields"][2]["deep"].append(4)  # type: ignore[index]
    view.model("RING").settings["harmonics"].append(3)  # type: ignore[attr-defined]

    assert view.document(VARIABLES_FILE)["models"][0]["wiring"][0]["engine"]["fields"] == (
        1,
        2,
        {"deep": (3,)},
    )
    assert view.document(VARIABLES_FILE)["models"][0]["settings"]["harmonics"] == (1, 2)
    assert isinstance(binding.record["engine"]["fields"], list)  # type: ignore[index]
    with pytest.raises(TypeError):
        binding.record["engine"] = {}  # type: ignore[index]


async def test_two_directories_build_the_rows_of_one_view_once(
    tmp_path: Path, parses: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey_connectors.directory import _simulator

    _write(tmp_path / VIEW_RELPATH)
    built: list[SimulatorView] = []
    real = _simulator._read_records

    def counting(view: SimulatorView) -> Any:
        built.append(view)
        return real(view)

    monkeypatch.setattr(_simulator, "_read_records", counting)

    answers = []
    for _ in range(2):
        directory = SimulatorDirectory(
            BackendSpec(
                kind="directory", type="simulator_view", target="va", settings={}, rehearsal=False
            ),
            project_dir=tmp_path,
        )
        answers.append(await directory.probe(1.0))

    assert answers == ["simulator view read: 2 PVs"] * 2
    assert len(built) == 1
    assert parses == [ADDRESSES_SCHEMA, VARIABLES_SCHEMA]


def test_two_spellings_of_one_directory_open_one_view(tmp_path: Path, parses: list[str]) -> None:
    view_dir = _write(tmp_path / "render" / "view")
    (tmp_path / "link").symlink_to(tmp_path / "render", target_is_directory=True)

    first = SimulatorView.open(view_dir)
    by_parent = SimulatorView.open(tmp_path / "render" / "view" / ".." / "view")
    by_link = SimulatorView.open(tmp_path / "link" / "view")
    by_name = SimulatorView.open(str(view_dir))

    assert by_parent is first
    assert by_link is first
    assert by_name is first
    assert first.path == view_dir
    assert parses == [ADDRESSES_SCHEMA]
    assert len(view_module._OPENED) == 1


def test_a_view_opened_through_a_link_names_the_directory_itself(tmp_path: Path) -> None:
    view_dir = _write(tmp_path / "render" / "data" / "simulator")
    (tmp_path / "link").symlink_to(tmp_path / "render", target_is_directory=True)

    view = SimulatorView.open(tmp_path / "link" / "data" / "simulator")

    assert view.path == view_dir.resolve()
    assert view.render_root == (tmp_path / "render").resolve()
    assert SimulatorView.open(view_dir).render_root == view.render_root


def test_a_link_moved_to_another_directory_lets_the_old_view_go(tmp_path: Path) -> None:
    _write(tmp_path / "one")
    _write(tmp_path / "two", code="OTHER")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "one", target_is_directory=True)
    first = SimulatorView.open(link)

    link.unlink()
    link.symlink_to(tmp_path / "two", target_is_directory=True)
    second = SimulatorView.open(link)

    assert first.code == "FAC"
    assert second.code == "OTHER"
    assert SimulatorView.open(link) is second
    assert [key[1] for key in view_module._OPENED] == [(tmp_path / "two").resolve()]


def test_a_directory_still_opened_by_its_own_name_is_kept_when_a_link_moves(
    tmp_path: Path,
) -> None:
    one = _write(tmp_path / "one")
    _write(tmp_path / "two", code="OTHER")
    link = tmp_path / "link"
    link.symlink_to(one, target_is_directory=True)
    first = SimulatorView.open(link)
    assert SimulatorView.open(one) is first

    link.unlink()
    link.symlink_to(tmp_path / "two", target_is_directory=True)
    SimulatorView.open(link)

    assert SimulatorView.open(one) is first
    assert len(view_module._OPENED) == 2


def test_a_changed_file_is_read_again_under_either_spelling(tmp_path: Path) -> None:
    view_dir = _write(tmp_path / "view")
    spelled = tmp_path / "view" / ".." / "view"
    first = SimulatorView.open(view_dir)

    _write(view_dir, code="OTHER")
    second = SimulatorView.open(spelled)

    assert second is not first
    assert second.code == "OTHER"
    assert SimulatorView.open(view_dir) is second
    assert len(view_module._OPENED) == 1


def _write_whole(view_dir: Path) -> Path:
    """A view with its seeds and scenarios beside the two files ``_write`` writes."""
    _write(view_dir)
    documents = {
        BEHAVIOURS_FILE: {
            "schema": BEHAVIOURS_SCHEMA,
            "behaviours": {"FAC:MAG:01:SP": {"value": 1.0}},
        },
        SCENARIOS_FILE: {"schema": SCENARIOS_SCHEMA, "scenarios": []},
    }
    for name, document in documents.items():
        (view_dir / name).write_text(json.dumps(document), encoding="utf-8")
        _settle(view_dir / name)
    return view_dir


def test_warm_reads_every_layer_once(
    tmp_path: Path, parses: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    view = SimulatorView.open(_write_whole(tmp_path))

    view.warm()

    assert sorted(parses) == sorted(
        [ADDRESSES_SCHEMA, VARIABLES_SCHEMA, BEHAVIOURS_SCHEMA, SCENARIOS_SCHEMA]
    )
    held = (view.document(VARIABLES_FILE), view.models(), view._channels())

    # Nothing is left to read: the files may go and every reader still answers.
    for name in (ADDRESSES_FILE, VARIABLES_FILE, BEHAVIOURS_FILE, SCENARIOS_FILE):
        (tmp_path / name).unlink()
    froze: list[object] = []
    real_freeze = view_module._freeze
    monkeypatch.setattr(
        view_module, "_freeze", lambda value: (froze.append(value), real_freeze(value))[1]
    )
    view.warm()

    assert len(parses) == 4
    assert froze == []
    assert (view.document(VARIABLES_FILE), view.models(), view._channels()) == held
    assert view.models() is held[1]
    assert view.code == "FAC"
    assert view.channel("FAC:MAG:01:SP").unit == "A"
    assert view.record_address("FAC:MAG:01:SP") == "FAC:MAG:01:SP"
    assert view.behaviour("FAC:MAG:01:SP") == {"value": 1.0}
    assert view.scenarios() == ()
    assert dict(view.status_addresses()) == {"RING": "FAC:SIM:RING:STATUS"}


def test_warm_reads_a_view_that_lacks_the_optional_files(tmp_path: Path, parses: list[str]) -> None:
    view = SimulatorView.open(_write(tmp_path))

    view.warm()

    assert parses == [ADDRESSES_SCHEMA, VARIABLES_SCHEMA]
    assert [model.name for model in view.models()] == ["RING"]


async def test_a_directory_of_a_warmed_view_builds_its_rows_without_reading(
    tmp_path: Path, parses: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_whole(tmp_path / VIEW_RELPATH)
    view = SimulatorView.find(tmp_path)
    assert view is not None
    view.warm()
    assert len(parses) == 4

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a warmed view was parsed again")

    monkeypatch.setattr(view_module.json, "loads", refuse)
    directory = SimulatorDirectory(
        BackendSpec(
            kind="directory", type="simulator_view", target="va", settings={}, rehearsal=False
        ),
        project_dir=tmp_path,
    )

    assert await directory.probe(1.0) == "simulator view read: 2 PVs"


@pytest.mark.parametrize("schema", ["another/1", None])
def test_warm_refuses_a_file_of_another_schema(tmp_path: Path, schema: str | None) -> None:
    view = SimulatorView.open(_write_whole(tmp_path))
    (tmp_path / BEHAVIOURS_FILE).write_text(json.dumps({"schema": schema}), encoding="utf-8")

    with pytest.raises(view_module.ViewSchemaError, match="rebuild"):
        view.warm()


def test_warm_project_reads_the_view_of_a_project_whole(tmp_path: Path, parses: list[str]) -> None:
    _write_whole(tmp_path / VIEW_RELPATH)

    view = SimulatorView.warm_project(tmp_path)

    assert view is SimulatorView.find(tmp_path)
    assert len(parses) == 4
    assert view is not None
    assert view.models() is view.models()
    view.warm()
    assert len(parses) == 4


def test_warm_project_of_a_project_without_a_view_is_none(tmp_path: Path) -> None:
    assert SimulatorView.warm_project(tmp_path) is None


def test_warm_project_waits_for_a_view_just_built_and_warms_the_one_held(
    tmp_path: Path, parses: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stat is trusted 0.2 s after the write here, so the wait is short.
    monkeypatch.setattr(view_module, "_SETTLE_NS", 200_000_000)
    view_dir = tmp_path / VIEW_RELPATH
    _write(view_dir, settled=False)
    assert SimulatorView.find(tmp_path) is not SimulatorView.find(tmp_path)
    parses.clear()
    started = time.monotonic()

    view = SimulatorView.warm_project(tmp_path)

    assert time.monotonic() - started < 2.0
    assert view is not None
    assert view is SimulatorView.find(tmp_path)
    read = len(parses)
    assert view.channel("FAC:MAG:01:SP").unit == "A"
    assert len(parses) == read


def test_warm_project_waits_no_longer_than_the_settle_time_for_a_view_dated_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Written under a clock ten minutes ahead of this one, as a view built on
    # a host is when a container whose clock lags reads it.
    view_dir = tmp_path / VIEW_RELPATH
    _write_whole(view_dir)
    ahead = time.time() + 600.0
    for name in (ADDRESSES_FILE, VARIABLES_FILE, BEHAVIOURS_FILE, SCENARIOS_FILE):
        if (view_dir / name).is_file():
            os.utime(view_dir / name, (ahead, ahead))
    waits: list[float] = []
    monkeypatch.setattr(view_module.time, "sleep", waits.append)

    view = SimulatorView.warm_project(tmp_path)

    assert view is not None
    assert view.channel("FAC:MAG:01:SP").unit == "A"
    assert sum(waits) <= view_module._SETTLE_NS / 1e9 + view_module._SETTLE_MARGIN_S
