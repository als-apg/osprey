"""Track the Open XAL reference runs with the PyORBIT3 engine and compare them.

Each vendored run ``N`` starts from the beam its ``probe.N.xml`` states and is
compared with its ``tracewin.N.out``. This module reads the probe, turns it into
the engine's ``pyorbit`` settings block, tracks a deck path once per run and
fidelity, and gathers the per-row comparisons the acceptance tests make.

Method: the envelope-equivalent regime. A ``tracewin.N.out`` is an envelope run
(its header states no particles): the rms beam under linear forces, with no
aperture. The engine tracks particles through the deck's apertures and the RF's
full sine, so the two agree only where the particle beam is itself linear and
lossless. The engine is therefore run in that regime and nowhere else:

* the bunch is drawn at the probe's own Twiss alpha and beta, with every rms
  emittance multiplied by :data:`ENVELOPE_SCALE`, so each rms size shrinks by
  ``sqrt(ENVELOPE_SCALE)`` and the bunch sees only the linear part of every
  field;
* the current is multiplied by ``ENVELOPE_SCALE ** 1.5``, which leaves the
  rms envelope equation of a bunched beam unchanged: its emittance term goes
  as ``emittance^2 / size^3`` and its space-charge term as ``current /
  size^2``, and both then scale as the size itself does;
* an envelope code's space charge is that of the uniform beam of the same
  rms, so a track that judges the engine against the reference at the
  reference fidelity draws its bunch as :data:`ENVELOPE_DISTRIBUTION`, the
  tracker's distribution nearest that beam; a track at the serving defaults
  draws the distribution serving draws, the tracker's default;
* the lattice's aperture nodes are removed, and a track that loses a particle
  all the same is an error;
* the engine's rms sizes are divided by ``sqrt(ENVELOPE_SCALE)`` before they
  meet the reference. The probe's centroid, the energy and the arrival phases
  are not scaled: a linear machine carries a centroid independently of the
  beam's size.

The bands the tests state are untouched by any of this.

Units. The probe states SI units: energies in eV, the current in A, the bunch
frequency in Hz, Twiss beta in m and rms emittances in m rad, GEOMETRIC, with
the ``z`` plane in Open XAL's longitudinal coordinates ``(z, z')`` -- the very
convention the engine's ``beam.twiss.z`` takes, so nothing is converted. Its
optional ``centroid`` is ``(x, x', y, y', z, z', 1)`` in m and rad; the engine's
beam has no centroid, so a run that states one tracks a bunch shifted by it.
TraceWin's units stay its own (mm, deg, MeV, z in m from the run's start); the
comparisons convert the engine's records to them.

Placement. Every comparison happens on the deck's one s axis: a TraceWin row at
``z`` sits at deck s ``z + s_start``, ``s_start`` being the path's start.

The acceptance tests reach all of it through the ``acceptance`` fixture.

Reporting. Every acceptance test hands its worst row to :func:`report`, which
stores it on the test's report; the terminal summary prints one line per test
under "acceptance worst rows", so the result is read whether a test passed or
failed. A band is never widened to make a row pass: a miss is a ruling.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tracewin import TraceWinRun, read_tracewin

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "openxal_linac"
DECK = FIXTURE / "main.xdxf"

#: The speed of light in m/s.
C = 299_792_458.0

#: What the envelope-equivalent regime multiplies every rms emittance by. Small
#: enough that the bunch stays in the linear part of every field: the probe's
#: longitudinal rms of tens of degrees becomes hundredths of a degree.
ENVELOPE_SCALE = 1e-6

#: The bunch distribution of a track judged against the reference at the
#: reference fidelity: the uniform-density waterbag, whose space charge is the
#: one the envelope reference computes for the same rms beam.
ENVELOPE_DISTRIBUTION = "waterbag"

#: The user property a test's worst row is stored under.
WORST_ROW = "acceptance_worst_row"

#: Two deck s closer than this in m are the same place. TraceWin prints z with
#: seven significant digits, so its rounding reaches 5e-5 m tens of metres in.
SAME_S_M = 1e-4


# -- the probe -------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    """The initial beam an Open XAL ``probe.N.xml`` states, in SI units.

    Attributes:
        kinetic_energy_mev: The kinetic energy in MeV.
        mass_mev: The particle's rest energy in MeV.
        charge: The particle's charge in units of the elementary charge.
        current_ma: The beam current in mA.
        frequency_hz: The bunch frequency in Hz.
        twiss: Per plane ``x``, ``y`` and ``z``: ``alpha``, ``beta`` in m and
            the geometric rms ``emittance`` in m rad; ``z`` in Open XAL's
            longitudinal coordinates.
        centroid: The beam centroid ``(x, x', y, y', z, z')`` in m and rad.
    """

    kinetic_energy_mev: float
    mass_mev: float
    charge: float
    current_ma: float
    frequency_hz: float
    twiss: Mapping[str, Mapping[str, float]]
    centroid: tuple[float, float, float, float, float, float]


def read_probe(path: str | Path) -> Probe:
    """Read the Open XAL envelope probe at *path*.

    Raises:
        ValueError: The file states no ``state`` element, or a value this
            reader needs is missing or not a number.
    """
    path = Path(path)
    state = ElementTree.parse(path).getroot().find("state")
    if state is None:
        raise ValueError(f"{path.name} states no <state>")

    def value(tag: str, name: str) -> float:
        element = state.find(tag)
        raw = None if element is None else element.get(name)
        if raw is None:
            raise ValueError(f"{path.name} states no <{tag} {name}=...>")
        return float(raw)

    twiss = {
        plane: {
            "alpha": value("envelope", f"alpha{plane.upper()}"),
            "beta": value("envelope", f"beta{plane.upper()}"),
            "emittance": value("envelope", f"emit{plane.upper()}"),
        }
        for plane in ("x", "y", "z")
    }
    centroid = (0.0,) * 6
    stated = state.find("centroid")
    if stated is not None:
        fields = [float(part) for part in stated.get("value", "").split(",")]
        if len(fields) != 7:
            raise ValueError(
                f"{path.name}: centroid holds {len(fields)} values, not (x, x', y, y', z, z', 1)"
            )
        centroid = tuple(fields[:6])
    return Probe(
        kinetic_energy_mev=value("location", "W") * 1e-6,
        mass_mev=value("species", "Er") * 1e-6,
        charge=value("species", "q"),
        current_ma=value("beam", "I") * 1e3,
        frequency_hz=value("beam", "f"),
        twiss=twiss,
        centroid=centroid,  # type: ignore[arg-type]
    )


def probe_settings(
    probe: Probe,
    path: str | Sequence[str],
    *,
    particles: int,
    space_charge: str,
    seed: int = 1,
) -> dict[str, Any]:
    """The model settings that start an envelope-equivalent track of *path*.

    The beam is *probe*'s with every emittance multiplied by
    :data:`ENVELOPE_SCALE` and the current by ``ENVELOPE_SCALE ** 1.5``.
    """
    return {
        "pyorbit": {
            "solve": "single_pass",
            "path": path if isinstance(path, str) else list(path),
            "beam": {
                "kinetic_energy_mev": probe.kinetic_energy_mev,
                "mass_mev": probe.mass_mev,
                "charge": probe.charge,
                "twiss": {
                    plane: {**twiss, "emittance": twiss["emittance"] * ENVELOPE_SCALE}
                    for plane, twiss in probe.twiss.items()
                },
            },
            "particles": particles,
            "current_ma": probe.current_ma * ENVELOPE_SCALE**1.5,
            "space_charge": space_charge if probe.current_ma > 0.0 else "off",
            "seed": seed,
        }
    }


# -- one tracked run ---------------------------------------------------------------------


@dataclass(frozen=True)
class Bpm:
    """One BPM on the path with what the engine reads there.

    Attributes:
        id: The deck id.
        s: The deck s of its centre in m.
        frequency_hz: Its ``bpm@frequency`` in Hz.
        x: The horizontal centroid in m.
        y: The vertical centroid in m.
        phase_deg: The arrival phase in degrees at its frequency, wrapped.
    """

    id: str
    s: float
    frequency_hz: float
    x: float
    y: float
    phase_deg: float


@dataclass(frozen=True)
class Tracked:
    """One reference run tracked by the engine along one path.

    Attributes:
        run: The run number ``N``.
        probe: The run's initial beam.
        reference: The run's TraceWin rows.
        s_start: The deck s of the path's start in m.
        s_end: The deck s of the path's end in m.
        exits: The engine's records at every top-level lattice node exit,
            their rms sizes rescaled to the probe's emittances.
        bpms: Every BPM on the path in deck order.
    """

    run: int
    probe: Probe
    reference: TraceWinRun
    s_start: float
    s_end: float
    exits: tuple[Any, ...]
    bpms: tuple[Bpm, ...]

    def reference_s(self) -> np.ndarray:
        """Every reference row's deck s in m."""
        return self.reference.column("z(m)") + self.s_start

    def on_path(self) -> np.ndarray:
        """Which reference rows lie on the tracked path."""
        s = self.reference_s()
        return (s >= self.s_start - SAME_S_M) & (s <= self.s_end + SAME_S_M)


def _offset_tracker(centroid: Sequence[float]) -> type:
    """A Tracker whose initial bunch is shifted by an Open XAL *centroid*."""
    from osprey_pyorbit.tracking import Tracker

    class OffsetTracker(Tracker):
        def _initial_bunch(self) -> Any:
            bunch = super()._initial_bunch()
            mass = self.beam.mass_mev * 1e-3
            gamma = 1.0 + self.beam.kinetic_energy_mev * 1e-3 / mass
            beta = math.sqrt(1.0 - 1.0 / gamma**2)
            # Open XAL's z' = (dp/p) / gamma^2; PyORBIT3's dE = gamma^3 beta^2 m z' in GeV.
            x, xp, y, yp, z, zp = centroid
            shifts = (x, xp, y, yp, z, zp * gamma**3 * beta**2 * mass)
            setters = (bunch.x, bunch.xp, bunch.y, bunch.yp, bunch.z, bunch.dE)
            for index in range(bunch.getSize()):
                for setter, shift in zip(setters, shifts, strict=True):
                    if shift:
                        setter(index, setter(index) + shift)
            return bunch

    return OffsetTracker


def _open_apertures(lattice: Any) -> None:
    """Remove every aperture node from *lattice*.

    Raises:
        RuntimeError: The lattice holds no aperture node, so this found none
            of what the engine attaches and opened nothing.
    """
    from orbit.lattice import AccNode
    from orbit.py_linac.lattice import LinacApertureNode

    removed = 0
    for node in lattice.getNodes():
        for place in (AccNode.ENTRANCE, AccNode.EXIT):
            children = node.getChildNodes(place)
            kept = [child for child in children if not isinstance(child, LinacApertureNode)]
            removed += len(children) - len(kept)
            children[:] = kept
    if not removed:
        raise RuntimeError("the lattice holds no aperture node to open")


@cache
def track(
    run: int,
    path: str | tuple[str, ...],
    particles: int,
    space_charge: str,
    distribution: str = "gaussian",
) -> Tracked:
    """Track reference run *run* once along *path* at the given fidelity.

    *distribution* is the tracker's bunch distribution, ``"gaussian"`` or
    ``"waterbag"``.

    The track is the envelope-equivalent one the module docstring states:
    scaled emittances and current, no aperture, sizes rescaled. The result is
    kept for the session: every test of the same run, path and fidelity shares
    one track.

    Raises:
        RuntimeError: A particle was lost, so the rms sizes are no longer
            those of the whole beam the reference envelope describes.
    """
    from dataclasses import replace

    from osprey_pyorbit.deck import BPM, read_deck
    from osprey_pyorbit.engine import prepare
    from osprey_pyorbit.lattice import build_lattice

    probe = read_probe(FIXTURE / f"probe.{run}.xml")
    settings = probe_settings(probe, path, particles=particles, space_charge=space_charge)
    deck = read_deck(DECK)
    prepared = prepare(DECK, settings)
    lattice = build_lattice(deck, prepared)
    _open_apertures(lattice)
    elements = [e for e in deck.resolve_path(prepared.path) if e.kind == BPM]
    frequencies = {e.id: float(e.frequency or 0.0) for e in elements}
    tracker = _offset_tracker(probe.centroid)(
        lattice, prepared, frequencies, distribution=distribution
    )
    lost = particles - min(record.particles for record in tracker.exits)
    if lost:
        raise RuntimeError(f"run {run} lost {lost} of {particles} particles with no aperture")
    rescale = 1.0 / math.sqrt(ENVELOPE_SCALE)
    exits = tuple(
        replace(
            record,
            size_x=record.size_x * rescale,
            size_y=record.size_y * rescale,
            size_z=record.size_z * rescale,
        )
        for record in tracker.exits
    )
    readings = tracker.bpms
    bpms = tuple(
        Bpm(
            e.id,
            e.s,
            frequencies[e.id],
            readings[e.id].x,
            readings[e.id].y,
            readings[e.id].phase_deg,
        )
        for e in sorted(elements, key=lambda e: e.s)
        if e.id in readings
    )
    return Tracked(
        run=run,
        probe=probe,
        reference=read_tracewin(FIXTURE / f"tracewin.{run}.out"),
        s_start=prepared.s_start,
        s_end=prepared.length_m,
        exits=exits,
        bpms=bpms,
    )


# -- comparing ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One compared row.

    Attributes:
        quantity: What is compared, e.g. ``energy`` or ``SizeX``.
        run: The reference run.
        s: The deck s of the row in m.
        model: The engine's value, in the reference's unit.
        reference: The reference value.
        unit: The unit of both values.
        error: The row's error measured against its band; above 1 misses it.
        detail: How *error* is formed, e.g. ``relative 2.1e-04 of band 1e-3``.
    """

    quantity: str
    run: int
    s: float
    model: float
    reference: float
    unit: str
    error: float
    detail: str

    def line(self) -> str:
        """The row in one line."""
        return (
            f"{self.quantity} run {self.run} at s = {self.s:.6f} m: model {self.model:.6g}"
            f" {self.unit}, reference {self.reference:.6g} {self.unit}, {self.detail}"
        )


def relative_row(
    quantity: str, run: int, s: float, model: float, reference: float, unit: str, band: float
) -> Row:
    """A row judged by its relative error against *band*."""
    relative = abs(model - reference) / abs(reference)
    return Row(
        quantity,
        run,
        s,
        model,
        reference,
        unit,
        relative / band,
        f"relative error {relative:.3e} (band {band:g})",
    )


def worst(rows: Iterable[Row]) -> Row:
    """The row with the largest error.

    Raises:
        ValueError: There is no row.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("no row was compared")
    return max(rows, key=lambda row: row.error)


def report(request: pytest.FixtureRequest, rows: Iterable[Row]) -> Row:
    """Record the worst of *rows* for the summary and return it."""
    row = worst(rows)
    request.node.user_properties.append((WORST_ROW, row.line()))
    return row


def exit_at(exits: Sequence[Any], s: float) -> Any:
    """The most downstream exit at or upstream of deck *s*.

    At a zero-length element several exits share one s; the last of them is
    the beam after the element, the downstream side of any step it makes.
    """
    chosen = None
    for record in exits:
        if record.s <= s + SAME_S_M:
            chosen = record
        else:
            break
    if chosen is None:
        raise ValueError(f"no exit lies at or upstream of s = {s:.6f} m")
    return chosen


def exit_matching(exits: Sequence[Any], s: float) -> Any | None:
    """The most downstream exit at deck *s*, or None when no exit lies there."""
    record = exit_at(exits, s)
    return record if abs(record.s - s) <= SAME_S_M else None


def downstream_rows(tracked: Tracked) -> np.ndarray:
    """The indexes of the on-path reference rows, one per distinct s.

    TraceWin repeats a row on both sides of a zero-length element; the last
    row of each run of equal s is the downstream side and is the one kept.
    Rows upstream of the first node's exit state the probe's own beam, which
    the engine starts from, and are not compared.
    """
    s = tracked.reference_s()
    indexes = np.flatnonzero(tracked.on_path())
    first = tracked.exits[0].s - SAME_S_M
    keep = [
        i
        for n, i in enumerate(indexes)
        if s[i] >= first and (n + 1 == len(indexes) or s[indexes[n + 1]] != s[i])
    ]
    return np.array(keep, dtype=int)


def kinetic_energy_mev(reference: TraceWinRun) -> np.ndarray:
    """The reference particle's kinetic energy at every row in MeV."""
    return reference.column("gama-1") * reference.scalars["mc2(MeV)"]


def beta_of(kinetic_mev: np.ndarray | float, mass_mev: float) -> np.ndarray | float:
    """The relativistic beta at kinetic energy *kinetic_mev*."""
    gamma = 1.0 + np.asarray(kinetic_mev) / mass_mev
    return np.sqrt(1.0 - 1.0 / gamma**2)


def reference_flight_time(tracked: Tracked) -> tuple[np.ndarray, np.ndarray]:
    """The reference particle's time of flight from the run's start in s.

    Integrates ``dz / (beta c)`` over the reference rows with ``beta`` from
    the reference energy at each row, by the trapezoid rule; a zero-length row
    adds nothing.

    Returns:
        The distinct deck s of the rows and the time of flight to each.
    """
    reference = tracked.reference
    s = tracked.reference_s()
    beta = beta_of(kinetic_energy_mev(reference), reference.scalars["mc2(MeV)"])
    inverse = 1.0 / (np.asarray(beta) * C)
    steps = np.diff(s) * 0.5 * (inverse[1:] + inverse[:-1])
    time = np.concatenate(([0.0], np.cumsum(steps)))
    last = np.append(s[1:] != s[:-1], True)
    return s[last], time[last]


def reference_at(tracked: Tracked, column: str, s: float | np.ndarray) -> np.ndarray:
    """Column *column* of the reference interpolated linearly at deck *s*.

    At a repeated s the downstream row is used.
    """
    rows = tracked.reference_s()
    last = np.append(rows[1:] != rows[:-1], True)
    return np.interp(s, rows[last], tracked.reference.column(column)[last])


# -- the four checks --------------------------------------------------------------------


def energy_rows(tracked: Tracked, band: float) -> list[Row]:
    """The energy at every reference row on the path, judged relative to *band*.

    The engine's energy is the one at the most downstream element exit at or
    upstream of the row, so a row at a zero-length gap meets the downstream
    side of the gap's step.
    """
    s = tracked.reference_s()
    energy = kinetic_energy_mev(tracked.reference)
    return [
        relative_row(
            "energy",
            tracked.run,
            float(s[i]),
            exit_at(tracked.exits, float(s[i])).energy_mev,
            float(energy[i]),
            "MeV",
            band,
        )
        for i in downstream_rows(tracked)
    ]


def size_rows(tracked: Tracked, quantity: str, band: float) -> list[Row]:
    """The rms size *quantity* at every reference row an element exit lies at.

    *quantity* is ``SizeX`` or ``SizeY`` in mm, or ``SizeP``, the rms phase
    spread in deg at the run's bunch frequency.
    """
    s = tracked.reference_s()
    reference = tracked.reference.column(quantity)
    unit = "deg" if quantity == "SizeP" else "mm"
    rows = []
    for i in downstream_rows(tracked):
        record = exit_matching(tracked.exits, float(s[i]))
        if record is None:
            continue
        if quantity == "SizeX":
            model = record.size_x * 1e3
        elif quantity == "SizeY":
            model = record.size_y * 1e3
        else:
            beta = float(beta_of(record.energy_mev, tracked.probe.mass_mev))
            model = 360.0 * tracked.probe.frequency_hz * record.size_z / (beta * C)
        rows.append(
            relative_row(quantity, tracked.run, float(s[i]), model, float(reference[i]), unit, band)
        )
    return rows


def bpm_rows(tracked: Tracked, plane: str, band: float, floor_mm: float) -> list[Row]:
    """Every BPM's *plane* centroid against the reference interpolated at its s.

    A row's band is *band* of the reference centroid or *floor_mm*, whichever
    is larger.
    """
    rows = []
    for bpm in tracked.bpms:
        model = getattr(bpm, plane) * 1e3
        reference = float(reference_at(tracked, f"{plane}0", bpm.s))
        allowed = max(band * abs(reference), floor_mm)
        miss = abs(model - reference)
        rows.append(
            Row(
                f"BPM {plane} at {bpm.id}",
                tracked.run,
                bpm.s,
                model,
                reference,
                "mm",
                miss / allowed,
                f"miss {miss:.4f} mm (band {allowed:.4f} mm)",
            )
        )
    return rows


def phase_advance_rows(tracked: Tracked, band: float) -> list[Row]:
    """The phase advance between every two neighbouring BPMs, relative to *band*.

    The reference advance is ``360 f`` times the reference particle's time of
    flight between the two BPMs' s, ``f`` the BPMs' frequency. The engine's
    phases are wrapped, so its advance is the one within half a period of the
    reference's.

    Raises:
        ValueError: Two neighbouring BPMs read at different frequencies.
    """
    distinct_s, flight_time = reference_flight_time(tracked)
    rows = []
    for upstream, downstream in pairwise(tracked.bpms):
        if upstream.frequency_hz != downstream.frequency_hz:
            raise ValueError(f"{upstream.id} and {downstream.id} read at different frequencies")
        elapsed = float(
            np.interp(downstream.s, distinct_s, flight_time)
            - np.interp(upstream.s, distinct_s, flight_time)
        )
        reference = 360.0 * downstream.frequency_hz * elapsed
        wrapped = downstream.phase_deg - upstream.phase_deg
        model = reference + math.remainder(wrapped - reference, 360.0)
        rows.append(
            relative_row(
                f"phase advance {upstream.id}->{downstream.id}",
                tracked.run,
                downstream.s,
                model,
                reference,
                "deg",
                band,
            )
        )
    return rows


@pytest.fixture(scope="session")
def acceptance() -> SimpleNamespace:
    """What an acceptance test calls: :func:`track`, the four checks and :func:`report`.

    ``envelope_distribution`` is :data:`ENVELOPE_DISTRIBUTION`.
    """
    return SimpleNamespace(
        track=track,
        envelope_distribution=ENVELOPE_DISTRIBUTION,
        energy_rows=energy_rows,
        size_rows=size_rows,
        bpm_rows=bpm_rows,
        phase_advance_rows=phase_advance_rows,
        report=report,
    )


# -- the summary -------------------------------------------------------------------------


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """Print every acceptance test's worst row, passed or failed."""
    lines = []
    for outcome in ("passed", "failed"):
        for test in terminalreporter.stats.get(outcome, []):
            if getattr(test, "when", None) != "call":
                continue
            for name, value in getattr(test, "user_properties", ()):
                if name == WORST_ROW:
                    lines.append(f"{outcome.upper():6} {test.nodeid.split('::')[-1]}: {value}")
    if lines:
        terminalreporter.section("acceptance worst rows")
        for line in sorted(lines, key=lambda line: line.split(": ", 1)[0].split()[-1]):
            terminalreporter.write_line(line)
