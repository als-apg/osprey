"""The simulation package root and its state helpers."""

import subprocess
import sys

import pytest

from osprey_connectors.simulation import state, status


def test_two_scenarios_writing_one_address_give_one_conflict_naming_it():
    view = {"a": {"SR:BPM1:X", "SR:Q1:I"}, "b": {"SR:BPM1:X", "SR:Q2:I"}}

    conflicts = state.validate_composition(view, ["nominal", "a", "b"])

    assert conflicts == [state.Conflict(target="SR:BPM1:X", first="a", second="b")]
    assert "SR:BPM1:X" in str(conflicts[0])


def test_disjoint_scenarios_compose():
    view = {"a": {"X"}, "b": {"Y"}}

    assert state.validate_composition(view, ["a", "b"]) == []


def test_an_unknown_scenario_is_refused_by_name():
    with pytest.raises(ValueError, match="'c'"):
        state.validate_composition({"a": {"X"}}, ["a", "c"])


def test_the_state_file_parser_reads_names_and_the_apply_time():
    text = "# a comment\n\napplied_at=2026-01-01T00:00:00+00:00\nburst\nmode=x\n  late-burst  \n"

    names, anchor = state.parse_active_state(text)

    assert names == ["burst", "late-burst"]
    assert anchor == 1767225600.0


def test_the_state_file_parser_reads_a_naive_anchor_in_the_facility_zone(monkeypatch):
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(state, "get_facility_timezone", lambda: ZoneInfo("America/Los_Angeles"))

    _names, anchor = state.parse_active_state("applied_at=2026-01-01T00:00:00\n")

    assert anchor == 1767225600.0 + 8 * 3600


def test_the_state_file_parser_ignores_a_malformed_anchor():
    assert state.parse_active_state("applied_at=not-a-time\nburst\n") == (["burst"], None)


def test_a_state_file_with_the_retired_apply_time_key_is_refused(tmp_path):
    path = tmp_path / state.ACTIVE_SCENARIOS_FILENAME
    path.write_text("anchor=2026-01-01T00:00:00+00:00\nwarm\n", encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        state.read_active_state(tmp_path)

    message = str(refused.value)
    assert str(path) in message
    assert "write `applied_at=2026-01-01T00:00:00+00:00` in its place" in message


def test_a_reset_signal_moves_the_mtime_a_second_on_and_leaves_the_file(tmp_path):
    import os

    path = tmp_path / state.ACTIVE_SCENARIOS_FILENAME
    path.write_text("applied_at=2026-01-01T00:00:00+00:00\nwarm\n", encoding="utf-8")
    whole = 1_760_000_000 * 1_000_000_000
    os.utime(path, ns=(whole, whole))
    inode, text = path.stat().st_ino, path.read_text(encoding="utf-8")

    state.signal_reset(path)
    first = path.stat().st_mtime_ns
    state.signal_reset(path)

    assert first >= whole + 1_000_000_000
    assert path.stat().st_mtime_ns >= first + 1_000_000_000
    assert (path.stat().st_ino, path.read_text(encoding="utf-8")) == (inode, text)


def test_a_reset_signal_on_no_state_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        state.signal_reset(tmp_path / state.ACTIVE_SCENARIOS_FILENAME)


def test_the_composite_reads_the_state_file_through_the_state_parser():
    from osprey_connectors.simulation import composite

    assert composite.parse_active_state is state.parse_active_state
    assert not hasattr(composite, "_active_state_names")


def test_conflict_record_prints_its_log_origin():
    conflict = state.Conflict(target="SR:BPM1:X", first="a", second="b")

    record = state.conflict_record(conflict, instance="standin", pid=4242)
    line = state.format_conflict_record("SR", record)

    assert record == {
        "instance": "standin",
        "pid": 4242,
        "event": state.CONFLICT_EVENT,
        "target": "SR:BPM1:X",
    }
    assert line.startswith("SR (log, instance standin, pid 4242): ")
    assert "SR:BPM1:X" in line


def _modules_after(statement: str) -> set[str]:
    """The modules a fresh interpreter holds after running ``statement``."""
    code = f"import sys; {statement}; print('\\n'.join(sorted(sys.modules)))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    return set(result.stdout.split())


def test_the_package_root_imports_no_lume_and_no_engine():
    modules = _modules_after("import osprey_connectors.simulation")

    assert not {m for m in modules if m == "lume" or m.startswith(("lume.", "lume_"))}
    assert not {
        m
        for m in modules
        if m.startswith("osprey_connectors.simulation.")
        and m.rsplit(".", 1)[1] in {"engine", "composite", "texture", "archive"}
    }
    assert "numpy" not in modules


def test_the_model_status_lookup_imports_no_lume_and_no_engine():
    modules = _modules_after("from osprey_connectors.simulation import model_status")

    assert not {m for m in modules if m == "lume" or m.startswith(("lume.", "lume_"))}
    assert not {
        m
        for m in modules
        if m.startswith("osprey_connectors.simulation.")
        and m.rsplit(".", 1)[1] in {"engine", "composite", "texture", "archive"}
    }
    assert "numpy" not in modules
    assert "osprey_connectors.simulation.status" in modules


def test_the_values_module_imports_no_numpy_and_no_lume():
    modules = _modules_after("import osprey_connectors.simulation.values")

    assert "numpy" not in modules
    assert not {m for m in modules if m == "lume" or m.startswith(("lume.", "lume_"))}


def test_the_package_root_holds_the_status_lookups_and_no_engine():
    import osprey_connectors.simulation as package

    assert package.model_status is status.model_status
    assert package.read_model_status is status.read_model_status
    assert not hasattr(package, "SimulationEngine")


@pytest.mark.parametrize("config", [{}, {"simulation": None}, {"simulation": {"models": []}}])
def test_an_absent_tick_resolves_to_the_default(config):
    import osprey_connectors.simulation as package

    assert package.resolve_tick_s(config) == package.DEFAULT_TICK_S == 1.0


def test_a_set_tick_is_returned_as_seconds():
    from osprey_connectors.simulation import resolve_tick_s

    assert resolve_tick_s({"simulation": {"tick_s": 2}}) == 2.0


@pytest.mark.parametrize("tick", [0, -0.5, "fast"])
def test_a_tick_that_is_not_positive_names_the_key(tick):
    from osprey_connectors.simulation import resolve_tick_s

    with pytest.raises(ValueError, match=r"simulation\.tick_s"):
        resolve_tick_s({"simulation": {"tick_s": tick}})


def test_a_string_waveform_value_passes_through():
    from osprey_connectors.simulation import decode_char_waveform

    assert decode_char_waveform("BEAM ON") == "BEAM ON"


def test_an_int_array_decodes_to_the_first_nul():
    import numpy as np

    from osprey_connectors.simulation import decode_char_waveform

    raw = [ord(c) for c in "BEAM ON"] + [0, ord("x"), 0]
    assert decode_char_waveform(raw) == "BEAM ON"
    assert decode_char_waveform(np.array(raw, dtype=np.int8)) == "BEAM ON"
    assert decode_char_waveform(np.array([0xC3, 0xA9, 0xFF], dtype=np.uint8)) == "é�"
    assert decode_char_waveform(np.array([-61, -87], dtype=np.int8)) == "é"


@pytest.mark.parametrize(
    "value",
    ["closed orbit lost", [*b"closed orbit lost", 0, 0]],
    ids=["string", "char-waveform"],
)
def test_a_status_channel_is_read_through_the_connector_and_decoded(value):
    import asyncio
    from types import SimpleNamespace

    from osprey_connectors.simulation import read_model_status

    read: list[str] = []

    class _Connector:
        async def read_channel(self, address, timeout=None):
            del timeout
            read.append(address)
            return SimpleNamespace(value=value)

    status = asyncio.run(read_model_status(_Connector(), "erf:SIM:SR:STATUS"))

    assert status == "closed orbit lost"
    assert read == ["erf:SIM:SR:STATUS"]


def _lume_base_pins(pyproject) -> list[str]:
    import tomllib

    dependencies = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    return [d for d in dependencies if d.replace(" ", "").startswith("lume-base")]


def test_the_connectors_package_pins_lume_base_as_the_root_does():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    connectors = _lume_base_pins(root / "packages" / "osprey-connectors" / "pyproject.toml")

    assert connectors == _lume_base_pins(root / "pyproject.toml")
    assert len(connectors) == 1 and "==" in connectors[0]


@pytest.mark.parametrize("config", [{}, {"simulation": None}, {"simulation": {"models": []}}])
def test_an_absent_fast_period_resolves_to_the_default(config):
    import osprey_connectors.simulation as package

    assert package.resolve_fast_tick_s(config) == package.DEFAULT_FAST_TICK_S == 0.1
    assert package.FAST_TICK_KEY == "simulation.fast_tick_s"


def test_a_set_fast_period_is_returned_as_seconds():
    from osprey_connectors.simulation import resolve_fast_tick_s

    assert resolve_fast_tick_s({"simulation": {"fast_tick_s": 1}}) == 1.0
    assert isinstance(resolve_fast_tick_s({"simulation": {"fast_tick_s": 1}}), float)


@pytest.mark.parametrize("fast", [0, -0.5, "fast", True])
def test_a_fast_period_that_is_not_positive_names_the_key(fast):
    from osprey_connectors.simulation import resolve_fast_tick_s

    with pytest.raises(ValueError, match=r"simulation\.fast_tick_s must be a number of seconds"):
        resolve_fast_tick_s({"simulation": {"fast_tick_s": fast}})


def test_the_fast_period_names_are_exported():
    import osprey_connectors.simulation as package

    assert {"FAST_TICK_KEY", "DEFAULT_FAST_TICK_S", "resolve_fast_tick_s"} <= set(package.__all__)
