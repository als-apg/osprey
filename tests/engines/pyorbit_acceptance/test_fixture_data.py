"""The vendored Open XAL reference data is intact, committable and usable.

``tests/fixtures/openxal_linac/`` holds byte copies of upstream files pinned in
its ``sources.sha256``; a copy that no longer matches is fixed by a re-copy and a
re-pin, never by an edit. Every file stays under the pre-commit large-file cap,
and the deck resolves both acceptance-gate paths through the engine's own reader.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
from tracewin import ROW_COLUMN, TraceWinFormatError, read_tracewin

from osprey_pyorbit.deck import read_deck

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "openxal_linac"
DECK = FIXTURE / "main.xdxf"
PINS = FIXTURE / "sources.sha256"
UNPINNED = {"README.md", "sources.sha256"}

#: Gate A ends before the first field-map cavity; Gate B is the whole run.
GATE_A_PATH = ("MEBT", "DTL")
GATE_B_PATH = "MEBT-A2T"

#: Deck s where every vendored run starts (the MEBT sequence's ``pos``).
RUN_START_S = 7.050972
#: TraceWin ``z`` of every run's last row.
RUN_LENGTH_M = 595.5469

RUNS = {0: 0.0, 5: 0.0, 6: 0.0, 8: 62.5}


def _pins() -> dict[str, str]:
    pins = {}
    for line in PINS.read_text(encoding="ascii").splitlines():
        digest, name = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line).groups()
        pins[name] = digest
    return pins


def _size_cap_bytes() -> int:
    config = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    (maxkb,) = re.findall(r"--maxkb=(\d+)", config)
    return int(maxkb) * 1024


def _fixture_files() -> list[Path]:
    return sorted(p for p in FIXTURE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


@pytest.mark.parametrize("name", sorted(_pins()))
def test_each_copy_hashes_to_its_pin(name: str) -> None:
    assert hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest() == _pins()[name], name


def test_the_pins_name_exactly_the_vendored_files() -> None:
    on_disk = {p.relative_to(FIXTURE).as_posix() for p in _fixture_files()} - UNPINNED
    assert on_disk == set(_pins())


def test_the_subset_is_the_one_the_plan_names() -> None:
    expected = {"main.xdxf", "LICENSE.txt"}
    expected |= {f"Field_Maps/1D/{family}_W_coupler.edz" for family in ("HB", "MB", "Spoke")}
    expected |= {f"tracewin.{n}.out" for n in RUNS} | {f"probe.{n}.xml" for n in RUNS}
    assert set(_pins()) == expected


@pytest.mark.parametrize(
    ("path", "fragments"),
    [
        pytest.param(
            FIXTURE / "LICENSE.txt",
            (
                "Copyright (c) 2018, Open XAL Collaboration",
                "3. Neither the name of the copyright holder",
            ),
            id="licence-is-bsd-3-clause",
        ),
        pytest.param(
            ROOT / "NOTICE",
            ("tests/fixtures/openxal_linac/", "Open XAL Collaboration"),
            id="notice-names-the-vendored-data",
        ),
    ],
)
def test_the_licence_and_the_notice_credit_the_source(
    path: Path, fragments: tuple[str, ...]
) -> None:
    text = path.read_text(encoding="utf-8")
    for fragment in fragments:
        assert fragment in text


@pytest.mark.parametrize("path", _fixture_files(), ids=lambda p: p.relative_to(FIXTURE).as_posix())
def test_every_file_is_under_the_precommit_size_cap(path: Path) -> None:
    assert path.stat().st_size <= _size_cap_bytes()


def test_the_deck_resolves_the_gate_a_path() -> None:
    deck = read_deck(DECK)
    elements = deck.resolve_path(list(GATE_A_PATH))
    assert elements
    start, _ = deck.path_span(list(GATE_A_PATH))
    assert start == pytest.approx(RUN_START_S)
    cavities = deck.cavities_on(list(GATE_A_PATH))
    assert cavities
    assert not [c for c in cavities if c.field_map_file is not None]


def test_the_deck_resolves_the_gate_b_path() -> None:
    deck = read_deck(DECK)
    assert deck.resolve_path(GATE_B_PATH)
    start, end = deck.path_span(GATE_B_PATH)
    assert start == pytest.approx(RUN_START_S)
    assert end - start == pytest.approx(RUN_LENGTH_M, abs=1e-3)


def test_every_field_map_on_the_gate_b_path_is_vendored() -> None:
    deck = read_deck(DECK)
    files = {
        c.field_map_file for c in deck.cavities_on(GATE_B_PATH) if c.field_map_file is not None
    }
    assert files
    for name in files:
        assert (FIXTURE / f"{name}.edz").is_file(), name


@pytest.mark.parametrize(("run", "current_ma"), sorted(RUNS.items()))
def test_each_run_reads_with_named_columns(run: int, current_ma: float) -> None:
    data = read_tracewin(FIXTURE / f"tracewin.{run}.out")
    assert data.columns[0] == ROW_COLUMN
    assert data.current_ma == current_ma
    assert data.scalars["mc2(MeV)"] == pytest.approx(938.272029)
    z = data.column("z(m)")
    assert z[0] == 0.0
    assert z[-1] == pytest.approx(RUN_LENGTH_M)
    assert (z[1:] >= z[:-1]).all()
    assert data.column("gama-1")[-1] > data.column("gama-1")[0]
    assert data.rows.shape[1] == len(data.columns)


@pytest.mark.parametrize(("run", "sign"), [(5, 1.0), (6, -1.0)])
def test_the_offset_runs_start_off_axis(run: int, sign: float) -> None:
    data = read_tracewin(FIXTURE / f"tracewin.{run}.out")
    assert data.column("x0")[0] == pytest.approx(sign * 0.1)
    assert data.column("y0")[0] == pytest.approx(sign * 0.1)


def test_an_unknown_column_names_the_known_ones() -> None:
    data = read_tracewin(FIXTURE / "tracewin.0.out")
    with pytest.raises(KeyError, match="SizeX"):
        data.column("nope")


def _write(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "run.out"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


HEADER = [" mc2(MeV) freq(MHz) Z I(mA) npart", "  938.27 352.21 1 0 0", *["note"] * 7]


def test_the_reader_reads_a_minimal_file(tmp_path: Path) -> None:
    data = read_tracewin(_write(tmp_path, [*HEADER, "## z(m) W0", "0 0.0 3.6", "1 1.5 3.7"]))
    assert data.columns == ("##", "z(m)", "W0")
    assert list(data.column("W0")) == [3.6, 3.7]
    assert data.scalars == {
        "mc2(MeV)": 938.27,
        "freq(MHz)": 352.21,
        "Z": 1.0,
        "I(mA)": 0.0,
        "npart": 0.0,
    }


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (HEADER, "fewer rows"),
        ([*HEADER, "## z(m) W0"], "fewer rows"),
        ([*HEADER, "z(m) W0", "0 0.0 3.6"], "does not start with"),
        ([*HEADER, "## z(m) z(m)", "0 0.0 3.6"], "repeats a column"),
        ([*HEADER, "## z(m) W0", "0 0.0"], "has 2 fields"),
        ([*HEADER, "## z(m) W0", "0 0.0 abc"], "line 11"),
        ([*HEADER, "## z(m) W0", ""], "no rows"),
        (["a b", "1", *HEADER[2:], "## z(m)", "0 1"], "line 1 names 2"),
    ],
)
def test_the_reader_refuses_a_malformed_file(
    tmp_path: Path, lines: list[str], message: str
) -> None:
    with pytest.raises(TraceWinFormatError, match=message):
        read_tracewin(_write(tmp_path, lines))
