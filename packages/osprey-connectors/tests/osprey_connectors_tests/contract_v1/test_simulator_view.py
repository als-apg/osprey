"""``SimulatorView``: a render's simulator view, opened and read through its public calls.

The view is written as a build writes it (:mod:`.simulator_render`). Pinned:
the ways to open it (``open``, ``of_render``, ``of_project``, ``find``, the
constructor), what a reader reads back (code, channels, one channel's record,
models, the raw documents), and the two refusals: no view
(:class:`NoSimulatorView`, ``find`` answering ``None``) and a view of another
schema (:class:`ViewSchemaError`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    VARIABLES_FILE,
    VIEW_RELPATH,
    Channel,
    NoSimulatorView,
    SimulatorView,
    ViewSchemaError,
)

from .simulator_render import CODE, READBACK, SETPOINTS, write_view


@pytest.fixture
def render(tmp_path: Path) -> Path:
    root = tmp_path / "render"
    write_view(root)
    return root


def test_every_way_to_open_a_render_reads_the_same_view(render: Path) -> None:
    view_dir = render / Path(*VIEW_RELPATH.parts)

    opened = SimulatorView.open(view_dir)

    assert opened.path == view_dir.resolve()
    assert opened.render_root == view_dir.resolve().parents[1]
    for other in (
        SimulatorView.of_render(render),
        SimulatorView.of_project(render),
        SimulatorView.find(render),
        SimulatorView(view_dir),
    ):
        assert other is not None
        assert other.code == opened.code == CODE
        assert other.channels() == opened.channels()


def test_a_reader_reads_back_what_the_build_wrote(render: Path) -> None:
    view = SimulatorView.of_render(render)

    assert view.channels() == tuple(sorted([*SETPOINTS, READBACK]))
    assert view.simulated() == ("texture",)
    assert [(m.name, m.engine, m.simulated) for m in view.models()] == [
        ("texture", "texture", True)
    ]
    assert view.physics_models() == ()

    setpoint = view.channel("CV1:MAG:A:SP")
    assert isinstance(setpoint, Channel)
    assert (setpoint.role, setpoint.pair, setpoint.writable, setpoint.unit) == (
        "setpoint",
        "CV1:MAG:A:SP",
        True,
        "A",
    )
    readback = view.channel(READBACK)
    assert (readback.role, readback.writable, readback.owner) == ("readback", False, "texture")
    with pytest.raises(KeyError):
        view.channel("CV1:NOT:A:CHANNEL")

    documents = view.document(VARIABLES_FILE)
    assert {entry["address"] for entry in documents["channels"]} == {*SETPOINTS, READBACK}


def test_a_render_with_no_view_is_refused_and_find_answers_none(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(NoSimulatorView):
        SimulatorView.open(empty)
    with pytest.raises(LookupError):
        SimulatorView.of_render(empty)
    assert SimulatorView.find(empty) is None


def test_a_view_of_another_schema_is_refused(render: Path) -> None:
    view_dir = render / Path(*VIEW_RELPATH.parts)
    addresses = view_dir / ADDRESSES_FILE
    document = json.loads(addresses.read_text(encoding="utf-8"))
    document["schema"] = "osprey.facility.addresses/0"
    addresses.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError):
        SimulatorView(view_dir)
    with pytest.raises(ValueError):
        SimulatorView.find(render)
