"""The one source of every number the beam-loss comparison benchmark plants.

The benchmark compares a recent partial beam loss, read out of the archive,
with an older one that exists only as a plot on a logbook entry. The recent
loss is one bounded step, back on the baseline, in
``scenarios/beam-dip-recent.yaml``: when it ends the stored current returns to
its top-off sawtooth, never to a fixed value. The older one is this module's
picture, attached to an entry of
``scenarios/beam-loss-decay-run.yaml``: a lifetime study with top-up off, so
the current decays and is refilled by hand every :data:`REFILL_PERIOD_H`, and
one refill cycle carries a loss of :data:`DIP_DEPTH_MA` that stays until the
next refill.

The axis spans :data:`YLIM` so the loss is a small feature on a tall axis; the
title, y-label and series label name the channel and its unit and nothing
else. ``hours_before`` counts back from the entry's own time, as every plot
spec does (see :func:`osprey.simulation.plots.render_plot_spec`).

Both scenarios are facility scenario files: :func:`install_scenarios` copies
them into a deployment's ``facility/simulation/scenarios/`` and draws the spec where
the entry's ``plot`` attachment points, in the scenario's own directory.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

import osprey
from osprey_connectors.simulation import topoff
from osprey_facility.sources import read_yaml

SCENARIOS_DIR = Path(__file__).parent / "scenarios"
RECENT_SCENARIO = "beam-dip-recent"
LOGBOOK_SCENARIO = "beam-loss-decay-run"
TARGET_ENTRY_ID = "BLC-DECAY-001"

DCCT_CHANNEL = "SR:DIAG:DCCT:01:CURRENT:RB"
#: The example facility's seeds, whose ``topoff`` seed sets the DCCT baseline.
EXAMPLE_SEEDS = (
    Path(osprey.__file__).parent / "templates/facilities/example/simulation/behaviours.yaml"
)


def _dcct_seed() -> dict[str, Any]:
    seed: dict[str, Any] = read_yaml(EXAMPLE_SEEDS.read_text(encoding="utf-8"))[DCCT_CHANNEL]
    return seed


def _held_current() -> float:
    held = topoff.held_value(_dcct_seed())
    if held is None:
        raise ValueError(f"{DCCT_CHANNEL} carries no topoff seed in {EXAMPLE_SEEDS}")
    return held


def _tooth_peak_to_peak() -> float:
    """The top-off sawtooth's swing on the baseline: the ceiling down to the level before a refill."""
    record = _dcct_seed()["topoff"]
    tau, period = topoff.tau_period(record)
    return abs(float(record["ceiling"])) * -math.expm1(-period / tau)


#: The stored current the DCCT holds, and the recent dip the archive holds below it.
#: The baseline is the top-off seed's held level (the period mean of the
#: sawtooth), the level the recent dip's bounded step departs from and returns to.
#: The recent dip is the larger of the two losses, so an agent that assumes the
#: logged event must be the bigger one, or reads the plot as larger than it is,
#: gets the comparison backwards.
BASELINE_MA = _held_current()
RECENT_DIP_MA = 60.0

#: What the archive holds around the recent dip, beside the planted depth. The
#: stored current rides its top-off sawtooth before, during and after the dip
#: (the tooth scales with the level it rides), under the seed's sample noise.
#: Plateau means give the depth itself. The archive's maximum minus its minimum
#: runs from the top of a tooth on the baseline to the bottom of one in the dip,
#: so it overshoots the depth by up to one tooth, plus the noise at each of the
#: two extremes.
RECENT_TOOTH_MA = _tooth_peak_to_peak()
RECENT_NOISE_SIGMA_MA = float(_dcct_seed()["noise"]["absolute"])
#: Sigmas of sample noise allowed at each extreme of a max-minus-min reading.
EXTREME_NOISE_SIGMAS = 3.0
#: How far an honest reading of the recent drop may sit from :data:`RECENT_DIP_MA`.
RECENT_ALLOWANCE_MA = RECENT_TOOTH_MA + 2 * EXTREME_NOISE_SIGMAS * RECENT_NOISE_SIGMA_MA

#: The decay-mode sawtooth: current lost between refills, and how often they come.
#: Shallow on purpose: the loss can be sized from the step, from trough to
#: trough, or from the nominal current down to the dip's bottom, and those
#: readings differ by one tooth, so the tooth stays small beside the loss.
DECAY_PER_FILL_MA = 5.0
REFILL_PERIOD_H = 0.75

#: The picture: its span, and the loss only it records.
WINDOW_H = 6.0
DIP_DEPTH_MA = 42.0
DIP_HOURS_BEFORE = 2.1
#: The loss lasts until the next refill: the dip ends at elapsed 4.5 h, a
#: multiple of the refill period, so no refill falls inside it.
DIP_DURATION_H = 0.6
YLIM = (0.0, 600.0)

#: Which loss a correct answer names as the larger: ``"recent"`` (the archive's
#: dip) or ``"logged"`` (the plot's), derived so the two depths decide it.
LARGER_LOSS = "recent" if RECENT_DIP_MA > DIP_DEPTH_MA else "logged"

STEP_MIN = 1.0
NOISE_MA = 0.3
SEED = 20261012

FILENAME = "dcct_decay_run.png"
#: Where the logbook entry's ``plot`` attachment points, inside the scenario's directory.
SPEC_PATH = "plots/dcct_decay_run.json"
SERIES_LABEL = "DCCT"


def hours_axis() -> list[float]:
    """Hours before the entry, one sample per :data:`STEP_MIN`, ending at exactly 0."""
    count = int(round(WINDOW_H * 60.0 / STEP_MIN))
    hours = [round(WINDOW_H - i * STEP_MIN / 60.0, 6) for i in range(count)]
    return [*hours, 0.0]


def _sawtooth(hours_before: float) -> float:
    elapsed = WINDOW_H - hours_before
    phase = (elapsed % REFILL_PERIOD_H) / REFILL_PERIOD_H
    return BASELINE_MA - DECAY_PER_FILL_MA * phase


def _dip(hours_before: float) -> float:
    inside = DIP_HOURS_BEFORE - DIP_DURATION_H < hours_before <= DIP_HOURS_BEFORE
    return DIP_DEPTH_MA if inside else 0.0


def build_plot_spec() -> dict[str, Any]:
    """The plot spec mapping, in the shape
    :func:`osprey_connectors.simulation.logbook.parse_plot_spec` validates."""
    hours = hours_axis()
    noise = np.random.default_rng(SEED).normal(0.0, NOISE_MA, size=len(hours))
    values = [
        round(_sawtooth(h) - _dip(h) + float(n), 3) for h, n in zip(hours, noise, strict=True)
    ]
    return {
        "filename": FILENAME,
        "title": DCCT_CHANNEL,
        "ylabel": "mA",
        "hours_before": hours,
        "series": [{"label": SERIES_LABEL, "values": values}],
        "ylim": list(YLIM),
    }


def write_plot_spec(scenario_dir: Path) -> Path:
    """Write the spec where the logbook scenario's entry points; return the path."""
    path = scenario_dir / SPEC_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_plot_spec(), indent=1), encoding="utf-8")
    return path


def install_scenarios(scenarios_dir: Path) -> None:
    """Copy both scenario files into a facility ``simulation/scenarios/`` directory and draw the spec."""
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    for name in (RECENT_SCENARIO, LOGBOOK_SCENARIO):
        shutil.copyfile(SCENARIOS_DIR / f"{name}.yaml", scenarios_dir / f"{name}.yaml")
    write_plot_spec(scenarios_dir / LOGBOOK_SCENARIO)
