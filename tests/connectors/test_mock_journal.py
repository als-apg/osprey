"""The mock connector's session-writes journal.

Only a write the mock took is journalled, under the simulation state
directory; every connector on the same view replays what another wrote, and a
reset or any rewrite of the active scenarios -- the same set applied again
included -- empties the journal. An entry that is not a well-formed write of a
writable setpoint inside its band, under the current active set and since its
last rewrite, keeps the whole journal from being replayed.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import (
    VAInProcessConnector,
    simulation_state_dir,
)
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests._builds import FRAMEWORK_CHECKS
from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG, in_process_config, served_tree

REPO = Path(__file__).resolve().parents[2]
JOURNAL = ("in_process", "writes.json")


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch, tmp_path):
    """The login's switch on for the simulator target, connectors stamped with it.

    With :func:`writes_enabled_config` serving a write tier that allows, that is
    everything the reference monitor's verdict asks before a write reaches the
    transport; a test that disarms serves a tier that does not.
    """
    return arm_switch(monkeypatch, tmp_path / "armed-data")


@pytest.fixture(autouse=True)
def writes_enabled(monkeypatch):
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)


def _journal(view: Path) -> Path:
    return simulation_state_dir(view).joinpath(*JOURNAL)


def _rebuild(view: Path) -> Path:
    """Build and render again the facility tree the view was rendered from."""
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.build import build_facility

    root = view.parent.parent.parent
    facility_dir = root / "facility"
    render_dir = root / "build"
    document = build_facility(facility_dir, project_name="served", extra_checks=FRAMEWORK_CHECKS)
    render_facility_outputs(render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir)
    return render_dir / "data" / "simulator"


async def _connected(view: Path) -> VAInProcessConnector:
    connector = VAInProcessConnector()
    await connector.connect(in_process_config(view, response_delay_ms=0))
    return connector


@pytest.fixture
def view(tmp_path):
    return served_tree(tmp_path, {"A:SP": "A:RB", "B:SP": None})


async def test_a_write_the_in_process_simulator_took_is_journalled(view):
    connector = await _connected(view)

    result = await connector.write_channel("A:SP", 4.5)

    document = json.loads(_journal(view).read_text())
    assert result.outcome is WriteOutcome.CONFIRMED
    assert document["seq"] == 1
    assert [entry[:3] for entry in document["writes"]] == [[1, "A:SP", 4.5]]
    assert len(document["active_set_sha256"]) == 64
    assert "state_stamp" in document
    await connector.disconnect()


async def test_a_refused_write_is_not_journalled(view, monkeypatch):
    connector = await _connected(view)

    readback = await connector.write_channel("A:RB", 1.0)

    def rejecting_set(_values):
        raise ValueError("refused by the engine")

    # Whichever of the two the installed connectors write through.
    for method in ("write", "set"):
        monkeypatch.setattr(connector._composite, method, rejecting_set, raising=False)
    rejected = await connector.write_channel("A:SP", 1.0)

    assert readback.outcome is WriteOutcome.REFUSED
    assert rejected.outcome is WriteOutcome.REFUSED
    assert not _journal(view).exists()
    await connector.disconnect()


async def test_a_second_connector_reads_what_the_first_wrote(view):
    first = await _connected(view)
    second = await _connected(view)

    await first.write_channel("A:SP", 7.0)

    assert (await second.read_channel("A:SP")).value == 7.0
    assert (await second.read_channel("A:RB")).value == 7.0
    await first.disconnect()
    await second.disconnect()


def _count_reads(monkeypatch) -> list:
    """Every ``_Journal.read`` call from here on appends one item to the list."""
    from osprey_connectors.control_system import _va_in_process_connector as va_in_process_connector

    reads: list = []
    read = va_in_process_connector._Journal.read

    def counting_read(self):
        reads.append(None)
        return read(self)

    monkeypatch.setattr(va_in_process_connector._Journal, "read", counting_read)
    return reads


async def test_reads_with_no_write_between_them_do_not_read_the_journal(view, monkeypatch):
    reads = _count_reads(monkeypatch)
    connector = await _connected(view)
    await connector.write_channel("A:SP", 3.0)
    await connector.read_channel("A:SP")
    reads.clear()

    for _ in range(50):
        await connector.read_channel("A:SP")

    assert reads == []
    await connector.disconnect()


async def test_a_write_by_another_connector_is_read_on_the_next_operation(view, monkeypatch):
    reads = _count_reads(monkeypatch)
    first = await _connected(view)
    second = await _connected(view)
    await first.write_channel("A:SP", 3.0)
    await first.read_channel("A:SP")
    reads.clear()
    await second.write_channel("A:SP", 6.0)
    reads.clear()

    value = (await first.read_channel("A:SP")).value

    assert value == 6.0
    assert len(reads) == 1
    await first.disconnect()
    await second.disconnect()


async def test_a_reset_in_one_is_seen_by_the_other(view):
    first = await _connected(view)
    second = await _connected(view)
    await first.write_channel("A:SP", 7.0)
    assert (await second.read_channel("A:SP")).value == 7.0

    await first.reset()

    assert (await second.read_channel("A:SP")).value == 0.0
    assert json.loads(_journal(view).read_text())["writes"] == []
    await first.disconnect()
    await second.disconnect()


async def test_a_scenario_change_empties_the_journal(view):
    root = view.parent.parent.parent
    (root / "facility" / "simulation" / "scenarios").mkdir(parents=True)
    (root / "facility" / "simulation" / "scenarios" / "quiet.yaml").write_text(
        "description: A quiet machine.\n"
    )
    view = _rebuild(view)
    connector = await _connected(view)
    await connector.write_channel("A:SP", 7.0)

    state = simulation_state_dir(view)
    (state / "active_scenarios").write_text("quiet\n")

    assert (await connector.read_channel("A:SP")).value == 0.0
    assert json.loads(_journal(view).read_text())["writes"] == []
    await connector.disconnect()


async def test_a_second_connector_keeps_what_the_first_wrote_after_a_scenario_change(view):
    root = view.parent.parent.parent
    (root / "facility" / "simulation" / "scenarios").mkdir(parents=True)
    (root / "facility" / "simulation" / "scenarios" / "quiet.yaml").write_text(
        "description: A quiet machine.\n"
    )
    view = _rebuild(view)
    first = await _connected(view)
    second = await _connected(view)

    state = simulation_state_dir(view)
    state.mkdir(parents=True, exist_ok=True)
    (state / "active_scenarios").write_text("quiet\n")

    assert (await first.read_channel("A:SP")).value == 0.0
    await first.write_channel("A:SP", 7.0)
    assert (await second.read_channel("A:SP")).value == 7.0
    assert (await first.read_channel("A:SP")).value == 7.0
    writes = json.loads(_journal(view).read_text())["writes"]
    assert [entry[1:3] for entry in writes] == [["A:SP", 7.0]]
    await first.disconnect()
    await second.disconnect()


def _rewrite_state(view: Path, text: str = "") -> None:
    """Rewrite the ``active_scenarios`` file with ``text``, at a later mtime."""
    state = simulation_state_dir(view) / "active_scenarios"
    state.parent.mkdir(parents=True, exist_ok=True)
    before = state.stat().st_mtime if state.exists() else 0.0
    state.write_text(text)
    later = max(before, state.stat().st_mtime) + 5
    os.utime(state, (later, later))


async def test_a_rewrite_of_the_same_active_set_drops_the_session_writes(view):
    connector = await _connected(view)
    other = await _connected(view)
    await connector.write_channel("A:SP", 7.0)
    assert (await other.read_channel("A:SP")).value == 7.0

    _rewrite_state(view)

    assert (await connector.read_channel("A:SP")).value == 0.0
    assert (await other.read_channel("A:SP")).value == 0.0
    late = await _connected(view)
    assert (await late.read_channel("A:SP")).value == 0.0
    assert json.loads(_journal(view).read_text())["writes"] == []
    for each in (connector, other, late):
        await each.disconnect()


async def test_writes_after_a_rewrite_of_the_same_set_carry_across(view):
    first = await _connected(view)
    second = await _connected(view)
    await first.write_channel("A:SP", 7.0)

    _rewrite_state(view)
    await first.write_channel("A:SP", 3.0)

    assert (await second.read_channel("A:SP")).value == 3.0
    writes = json.loads(_journal(view).read_text())["writes"]
    assert [entry[1:3] for entry in writes] == [["A:SP", 3.0]]
    await first.disconnect()
    await second.disconnect()


def _built(connector: VAInProcessConnector) -> dict[str, int]:
    """The identity of each model the connector's composite holds."""
    assert connector._composite is not None
    return {name: id(child.model) for name, child in connector._composite._children.items()}


async def test_a_reset_in_one_connector_rebuilds_every_model_in_the_other(view):
    _rewrite_state(view)
    state = simulation_state_dir(view) / "active_scenarios"
    text, inode, mark = state.read_text(), state.stat().st_ino, state.stat().st_mtime_ns
    first = await _connected(view)
    second = await _connected(view)
    await first.write_channel("A:SP", 7.0)
    assert (await second.read_channel("A:SP")).value == 7.0
    built = _built(second)

    await first.reset()

    assert (await second.read_channel("A:SP")).value == 0.0
    rebuilt = _built(second)
    assert rebuilt.keys() == built.keys()
    assert all(rebuilt[name] != built[name] for name in built)
    assert json.loads(_journal(view).read_text())["writes"] == []
    assert (state.read_text(), state.stat().st_ino) == (text, inode)
    assert state.stat().st_mtime_ns > mark
    await first.disconnect()
    await second.disconnect()


async def test_a_write_taken_after_a_rewrite_it_did_not_look_for_is_journalled_under_it(
    view, monkeypatch
):
    _rewrite_state(view)
    first = await _connected(view)
    second = await _connected(view)
    await first.write_channel("A:SP", 7.0)
    assert (await second.read_channel("A:SP")).value == 7.0
    coerce = first._coerce

    def rewritten_meanwhile(address, value):
        # The state is rewritten after the write's look at it and before the
        # composite takes the write, which then lands on the rebuilt models.
        _rewrite_state(view)
        return coerce(address, value)

    monkeypatch.setattr(first, "_coerce", rewritten_meanwhile)
    await first.write_channel("A:SP", 3.0)

    assert (await first.read_channel("A:SP")).value == 3.0
    assert (await second.read_channel("A:SP")).value == 3.0
    writes = json.loads(_journal(view).read_text())["writes"]
    assert [entry[1:3] for entry in writes] == [["A:SP", 3.0]]
    await first.disconnect()
    await second.disconnect()


async def test_a_journal_from_before_the_last_rewrite_is_dropped_at_connect(view, caplog):
    connector = await _connected(view)
    await connector.write_channel("A:SP", 7.0)
    await connector.disconnect()

    _rewrite_state(view)
    with caplog.at_level(logging.WARNING):
        fresh = await _connected(view)
        value = (await fresh.read_channel("A:SP")).value

    assert value == 0.0
    assert "writes journal rejected" not in caplog.text
    assert json.loads(_journal(view).read_text())["writes"] == []
    await fresh.disconnect()


async def test_an_out_of_band_write_is_refused_and_not_clamped(view):
    view = _limited(view)
    connector = await _connected(view)

    result = await connector.write_channel("A:SP", 30.0)

    assert result.outcome is WriteOutcome.REFUSED
    assert (await connector.read_channel("A:SP")).value == 0.0
    await connector.disconnect()


async def test_a_journal_that_cannot_be_written_leaves_a_write_result(view, monkeypatch, caplog):
    connector = await _connected(view)

    def unwritable(_document):
        raise OSError("read-only file system")

    monkeypatch.setattr(connector._journal, "write", unwritable)
    with caplog.at_level(logging.WARNING):
        result = await connector.write_channel("A:SP", 2.0)

    assert result.outcome is WriteOutcome.CONFIRMED
    assert "writes journal not updated: read-only file system" in caplog.text
    await connector.disconnect()


async def test_a_journal_under_the_retired_folder_is_named_and_not_read(view, caplog):
    """Writes journalled under ``inprocess/`` before the venue rename are not carried over:
    the connector says so once, naming the folder, and starts from the scenario set."""
    retired = simulation_state_dir(view) / "inprocess"
    retired.mkdir(parents=True)
    (retired / "writes.json").write_text(
        json.dumps({"seq": 1, "writes": [[1, "A:SP", 9.0, None]]}), encoding="utf-8"
    )
    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)

    lines = [r.getMessage() for r in caplog.records if str(retired) in r.getMessage()]
    assert len(lines) == 1, caplog.text
    assert "not read" in lines[0]
    assert not _journal(view).exists()
    await connector.disconnect()


async def test_no_retired_folder_logs_nothing_about_it(view, caplog):
    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
    assert "inprocess" not in caplog.text
    await connector.disconnect()


def _subprocess(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=120,
    )


_WRITER = """
    import asyncio, sys
    import osprey_connectors.config as config

    # A write tier that allows; the parent's armed record (its switch on for
    # the simulator) reaches this process through the inherited environment.
    real = config.get_config_value
    config.get_config_value = lambda key, default=None, config_path=None: (
        {"writes": "allowed"} if key == "control_system" else real(key, default, config_path)
    )
    from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector

    async def main():
        connector = VAInProcessConnector()
        connector._control_target = "va"
        await connector.connect({"simulator_view": sys.argv[1], "response_delay_ms": 0})
        for value in range(50):
            result = await connector.write_channel(sys.argv[2], float(value), confirm=False)
            assert result.outcome.value == "unrequested", result
            await asyncio.sleep(0)
        await connector.disconnect()

    asyncio.run(main())
"""


def test_two_processes_writing_interleaved_values_lose_none(view):
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(_WRITER), str(view), address],
            cwd=REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for address in ("A:SP", "B:SP")
    ]
    for writer in writers:
        _out, err = writer.communicate(timeout=300)
        assert writer.returncode == 0, err

    document = json.loads(_journal(view).read_text())
    assert document["seq"] == 100
    assert [entry[0] for entry in document["writes"]] == list(range(1, 101))
    for address in ("A:SP", "B:SP"):
        assert [entry[2] for entry in document["writes"] if entry[1] == address] == [
            float(value) for value in range(50)
        ]


async def test_a_composite_written_directly_changes_nothing_another_process_reads(view):
    direct = _subprocess(
        """
        import asyncio, sys
        from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector

        async def main():
            connector = VAInProcessConnector()
            await connector.connect({"simulator_view": sys.argv[1], "response_delay_ms": 0})
            connector._composite.set({"A:SP": 9.0})
            await connector.disconnect()

        asyncio.run(main())
        """,
        str(view),
    )
    assert direct.returncode == 0, direct.stderr

    connector = await _connected(view)
    assert (await connector.read_channel("A:SP")).value == 0.0
    await connector.disconnect()


def _limited(view: Path) -> Path:
    """The tree again with a locked setpoint and a band on another."""
    root = view.parent.parent.parent
    (root / "facility" / "limits.yaml").write_text(
        yaml.safe_dump(
            {
                "records": [
                    {"address": "A:SP", "min_value": 0.0, "max_value": 10.0},
                    {"address": "B:SP", "writable": False},
                ]
            }
        )
    )
    return _rebuild(view)


def _plant(view: Path, writes: list[list], *, epoch: dict[str, object] | None = None) -> None:
    """Plant a journal of ``writes``, written under ``epoch`` (see :func:`_epoch`)."""
    path = _journal(view)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {**(epoch or {}), "seq": len(writes), "writes": writes}
    path.write_text(json.dumps(document))


async def _epoch(view: Path) -> dict[str, object]:
    """The active set and state a connector of ``view`` journals under now."""
    connector = await _connected(view)
    await connector.write_channel("A:SP", 1.0)
    await connector.reset()
    document = json.loads(_journal(view).read_text())
    await connector.disconnect()
    return {key: document[key] for key in ("active_set_sha256", "state_stamp")}


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        (["A:RB", 3.0], "A:RB: not a setpoint"),
        (["B:SP", 3.0], "B:SP: not a writable setpoint"),
        (["A:SP", 30.0], "A:SP: 30.0 is outside [0.0, 10.0]"),
        (["C:SP", 3.0], "C:SP: not a channel of this facility"),
    ],
)
async def test_a_forged_entry_is_not_replayed_and_is_logged(view, caplog, entry, reason):
    view = _limited(view)
    epoch = await _epoch(view)
    _plant(view, [[1, "A:SP", 5.0], [2, *entry]], epoch=epoch)

    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
        value = (await connector.read_channel("A:SP")).value

    assert value == 0.0
    assert f"writes journal rejected: {reason}" in caplog.text
    await connector.disconnect()


async def test_a_rejected_journal_is_emptied_so_later_writes_carry_across(view, caplog):
    view = _limited(view)
    epoch = await _epoch(view)
    _plant(view, [[1, "A:SP", 30.0]], epoch=epoch)

    with caplog.at_level(logging.WARNING):
        first = await _connected(view)
        held = (await first.read_channel("A:SP")).value
        await first.read_channel("A:SP")
        second = await _connected(view)
        await second.read_channel("A:SP")

    assert held == 0.0
    assert caplog.text.count("writes journal rejected") == 1
    assert json.loads(_journal(view).read_text())["writes"] == []
    await first.write_channel("A:SP", 4.0)
    fresh = await _connected(view)
    assert (await fresh.read_channel("A:SP")).value == 4.0
    for connector in (first, second, fresh):
        await connector.disconnect()


async def test_an_entry_from_another_active_set_is_not_replayed(view, caplog):
    _plant(view, [[1, "A:SP", 5.0]], epoch={"active_set_sha256": "0" * 64})

    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
        value = (await connector.read_channel("A:SP")).value

    assert value == 0.0
    assert "writes journal rejected: A:SP: written under another active scenario set" in (
        caplog.text
    )
    await connector.disconnect()


async def test_an_entry_whose_seq_is_a_bool_is_not_replayed(view, caplog):
    epoch = await _epoch(view)
    _plant(view, [[True, "A:SP", 5.0]], epoch=epoch)

    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
        value = (await connector.read_channel("A:SP")).value

    assert value == 0.0
    assert "writes journal rejected: writes.json: malformed entry [True, 'A:SP', 5.0]" in (
        caplog.text
    )
    await connector.disconnect()


async def test_a_journal_whose_second_entry_the_composite_refuses_is_logged_under_that_address(
    view, caplog
):
    epoch = await _epoch(view)
    _plant(view, [[1, "A:SP", 5.0], [2, "B:SP", "high"]], epoch=epoch)

    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
        value = (await connector.read_channel("A:SP")).value

    assert value == 0.0
    assert "writes journal rejected: B:SP: " in caplog.text
    assert "writes journal rejected: A:SP" not in caplog.text
    await connector.disconnect()


def _with_physics_model(view: Path, name: str) -> Path:
    """The view again with one served physics model that owns no channel."""
    variables = json.loads((view / "variables.json").read_text())
    variables["models"].append(
        {
            "name": name,
            "engine": "journal-stub",
            "simulated": True,
            "settings": {},
            "deck": None,
            "wiring": [],
        }
    )
    (view / "variables.json").write_text(json.dumps(variables))
    served = json.loads((view / "simulated_models.json").read_text())
    served["models"] = sorted([*served["models"], name])
    (view / "simulated_models.json").write_text(json.dumps(served))
    return view


async def test_a_rejected_journal_is_appended_to_every_physics_models_log(
    view, caplog, monkeypatch, tmp_path
):
    from osprey_connectors.simulation import composite as composite_module
    from osprey_connectors.simulation.composite import Composite

    stub = SimpleNamespace(build=lambda *args, **kwargs: object())
    real = Composite._engine
    monkeypatch.setattr(
        Composite,
        "_engine",
        staticmethod(lambda name: stub if name == "journal-stub" else real(name)),
    )
    logs = tmp_path / "model-logs"
    monkeypatch.setattr(composite_module, "log_dir", lambda: logs)
    view = _with_physics_model(view, "M")
    _plant(view, [[1, "A:SP", 5.0]], epoch={"active_set_sha256": "0" * 64})

    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
        await connector.read_channel("A:SP")

    records = [json.loads(line) for line in (logs / "M.log").read_text().splitlines()]
    rejected = [record for record in records if record["event"] == "journal-rejected"]
    assert rejected == [
        {
            "address": "A:SP",
            "event": "journal-rejected",
            "instance": "in_process",
            "model": "M",
            "pid": os.getpid(),
            "reason": "written under another active scenario set",
        }
    ]
    assert "writes journal rejected: A:SP: written under another active scenario set" in (
        caplog.text
    )
    await connector.disconnect()


async def test_a_rejected_journal_without_a_physics_model_logs_the_process_line_only(
    view, caplog, monkeypatch, tmp_path
):
    from osprey_connectors.simulation import composite as composite_module

    logs = tmp_path / "model-logs"
    monkeypatch.setattr(composite_module, "log_dir", lambda: logs)
    _plant(view, [[1, "A:SP", 5.0]], epoch={"active_set_sha256": "0" * 64})

    with caplog.at_level(logging.WARNING):
        connector = await _connected(view)
        await connector.read_channel("A:SP")

    assert "writes journal rejected: A:SP: written under another active scenario set" in (
        caplog.text
    )
    assert not logs.exists()
    await connector.disconnect()


async def test_a_well_formed_entry_is_replayed(view):
    view = _limited(view)
    epoch = await _epoch(view)
    _plant(view, [[1, "A:SP", 5.0]], epoch=epoch)

    connector = await _connected(view)

    assert (await connector.read_channel("A:SP")).value == 5.0
    await connector.disconnect()


def test_the_journal_is_named_in_the_in_process_connector_only():
    """No other module under src/ or packages/ reads or writes the journal."""
    token = re.compile(r"writes\.json(?![\w])")
    hits = sorted(
        str(path.relative_to(REPO))
        for root in ("src", "packages")
        for path in (REPO / root).rglob("*.py")
        if token.search(path.read_text(encoding="utf-8"))
    )
    assert hits == [
        "packages/osprey-connectors/src/osprey_connectors/control_system/_va_in_process_connector.py"
    ]


def test_no_other_simulation_module_constructs_a_journal_reader():
    """The composite, the archive composite and the VA never reach the journal."""
    simulation = REPO / "packages/osprey-connectors/src/osprey_connectors/simulation"
    for path in sorted(simulation.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {
            node.id if isinstance(node, ast.Name) else node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Name | ast.Attribute)
        }
        assert "VAInProcessConnector" not in names, path
        assert "va_in_process_connector" not in path.read_text(encoding="utf-8"), path


async def test_the_in_process_simulator_refuses_a_version_one_view_with_rebuild(view):
    path = view / "variables.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps({**document, "schema": "osprey.facility.simulator/1"}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="rebuild with osprey build"):
        await _connected(view)
