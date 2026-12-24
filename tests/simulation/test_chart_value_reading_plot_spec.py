"""The beam-loss comparison fixture: the picture's numbers come from one module.

The tier-2 benchmark in ``tests/e2e/tier2/test_chart_value_reading.py`` grades an
agent's reading of a plot against ``DIP_DEPTH_MA``. These tests pin the
picture to that constant without a deploy: the spec parses, the drop at the
loss instant is the constant, the recent loss is one bounded step below the
DCCT's held level, back on the baseline, the dip ends on a refill so the
sawtooth never jumps inside it, nothing on the picture or in the entry texts
states a magnitude, and the two facility scenario files build with the preset's
facility and read back as the archive step and the attached plot, and the
archived recent dip, read as plateau means or as max minus min, sits inside
the allowance the fixture derives from the DCCT's seed.
"""

from __future__ import annotations

import asyncio
import math
import re
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from osprey_connectors.archiver._mock_archiver_connector import MockArchiverConnector
from osprey_connectors.control_system._va_in_process_connector import simulation_state_dir
from osprey_connectors.simulation import topoff
from osprey_connectors.simulation.logbook import PlotSpec, parse_plot_spec
from osprey_facility.scenarios import scenario_logbook
from tests._builds import FRAMEWORK_CHECKS
from tests._preset_data import packaged_facility_dir
from tests.e2e.fixtures.chart_value_reading import plot_spec as fixture
from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG, in_process_config

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _values() -> list[float]:
    return fixture.build_plot_spec()["series"][0]["values"]


def test_axis_is_non_increasing_and_ends_at_zero() -> None:
    hours = fixture.hours_axis()
    assert hours[-1] == 0.0
    assert hours[0] == fixture.WINDOW_H
    assert all(later <= earlier for earlier, later in zip(hours, hours[1:], strict=False))
    assert len(hours) == len(_values())


def _scenario(name: str) -> dict:
    return yaml.safe_load((fixture.SCENARIOS_DIR / f"{name}.yaml").read_text("utf-8"))


def test_spec_parses_with_the_scenario_loader() -> None:
    spec = parse_plot_spec(fixture.build_plot_spec(), "beam-loss fixture")
    assert spec.filename == "dcct_decay_run.png"
    assert spec.ylim == (0.0, 600.0)


def test_drop_at_the_loss_instant_is_the_planted_depth() -> None:
    hours = fixture.hours_axis()
    values = _values()
    # The first sample inside the dip and the last one before it.
    inside = next(i for i, h in enumerate(hours) if h <= fixture.DIP_HOURS_BEFORE)
    drop = values[inside - 1] - values[inside]
    # One minute of sawtooth decay separates the two samples; noise is 0.3 mA.
    assert abs(drop - fixture.DIP_DEPTH_MA) < 2.0, drop


def test_dip_ends_on_a_refill_so_the_sawtooth_never_jumps_inside_it() -> None:
    elapsed_end = fixture.WINDOW_H - (fixture.DIP_HOURS_BEFORE - fixture.DIP_DURATION_H)
    assert elapsed_end % fixture.REFILL_PERIOD_H == pytest.approx(0.0, abs=1e-9)
    elapsed_start = fixture.WINDOW_H - fixture.DIP_HOURS_BEFORE
    refills_inside = [
        k * fixture.REFILL_PERIOD_H
        for k in range(1, 20)
        if elapsed_start < k * fixture.REFILL_PERIOD_H < elapsed_end
    ]
    assert refills_inside == []


def test_every_honest_reading_of_the_loss_is_near_the_planted_depth() -> None:
    # "How big was the loss" has three honest readings off the picture: the step
    # at the loss instant, the dip's trough against a normal trough, and the
    # nominal current down to the dip's bottom. The sawtooth makes the last one
    # the largest; it must stay close enough to DIP_DEPTH_MA that an agent who
    # reads it correctly is not graded as a misread.
    hours = fixture.hours_axis()
    values = _values()
    low = min(
        v
        for h, v in zip(hours, values, strict=True)
        if fixture.DIP_HOURS_BEFORE - fixture.DIP_DURATION_H < h <= fixture.DIP_HOURS_BEFORE
    )
    nominal_to_bottom = fixture.BASELINE_MA - low
    assert nominal_to_bottom <= 1.15 * fixture.DIP_DEPTH_MA, (nominal_to_bottom, low)


def test_the_larger_loss_follows_from_the_constants_by_a_clear_margin() -> None:
    hours = fixture.hours_axis()
    values = _values()
    low = min(
        v
        for h, v in zip(hours, values, strict=True)
        if fixture.DIP_HOURS_BEFORE - fixture.DIP_DURATION_H < h <= fixture.DIP_HOURS_BEFORE
    )
    readings = (fixture.DIP_DEPTH_MA, fixture.BASELINE_MA - low)
    expected = "recent" if fixture.RECENT_DIP_MA > fixture.DIP_DEPTH_MA else "logged"
    assert fixture.LARGER_LOSS == expected
    # Every honest reading of the plot sits on the same side of the recent dip,
    # at least a tenth away, so the comparison never hinges on reading precision.
    for reading in readings:
        assert abs(fixture.RECENT_DIP_MA - reading) >= 0.10 * fixture.RECENT_DIP_MA, readings
        assert (fixture.RECENT_DIP_MA > reading) == (expected == "recent"), readings


def test_build_is_deterministic() -> None:
    assert fixture.build_plot_spec() == fixture.build_plot_spec()


def test_picture_text_states_no_number() -> None:
    spec = fixture.build_plot_spec()
    texts = [spec["title"], spec["ylabel"], *(s["label"] for s in spec["series"])]
    assert not any(re.search(r"\d", t) for t in texts if t != fixture.DCCT_CHANNEL), texts


def test_entry_texts_state_no_current_in_milliamps() -> None:
    for entry in _scenario(fixture.LOGBOOK_SCENARIO)["logbook"]:
        text = f"{entry['title']}\n{entry['text']}"
        assert not re.search(r"\d+(\.\d+)?\s?mA", text), entry["entry_id"]


def test_recent_scenario_is_one_bounded_step_back_on_the_baseline() -> None:
    """The recent loss is one bounded step below the DCCT's held level; when it
    ends the current is back on the baseline, so the planted drop is exactly
    the constant and no second event names a recovery value."""
    (channel,) = _scenario(fixture.RECENT_SCENARIO)["archiver"]
    assert channel["channel"] == fixture.DCCT_CHANNEL
    (step,) = channel["events"]
    assert step["shape"] == "step"
    assert step["at_offset"] < step["until_offset"] < 0
    assert step["to"] == pytest.approx(fixture.BASELINE_MA - fixture.RECENT_DIP_MA, abs=1e-9)
    assert fixture.BASELINE_MA - step["to"] == pytest.approx(fixture.RECENT_DIP_MA, abs=1e-9)


def test_the_baseline_is_the_dcct_held_level() -> None:
    seeds = yaml.safe_load(fixture.EXAMPLE_SEEDS.read_text("utf-8"))
    assert fixture.BASELINE_MA == topoff.held_value(seeds[fixture.DCCT_CHANNEL])


#: Activation instants the archived dip is measured at: each lands the dip on a
#: different phase of the top-off sawtooth.
ARCHIVE_ANCHORS = tuple(
    datetime(2026, 6, 13, 9, 30, tzinfo=UTC) + timedelta(seconds=k * 1237) for k in range(6)
)


@pytest.fixture(scope="module")
def recent_dip_view(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The simulator view of the preset facility with both scenarios installed."""
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.build import build_facility

    root = tmp_path_factory.mktemp("recent-dip")
    facility = root / "facility"
    shutil.copytree(packaged_facility_dir("demo"), facility)
    fixture.install_scenarios(facility / "simulation" / "scenarios")
    document = build_facility(
        facility, project_name="chart-value-reading", extra_checks=FRAMEWORK_CHECKS
    )
    render = root / "build"
    render.mkdir()
    render_facility_outputs(
        render, document, IN_PROCESS_RENDER_CONFIG, facility, omitted_reported=set()
    )
    return render / "data" / "simulator"


def _archived_hour(view: Path, anchor: datetime, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    """``(seconds before activation, mA)`` of the DCCT over the hour before *anchor*."""
    state_dir = simulation_state_dir(view)
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "active_scenarios").write_text(
        f"applied_at={anchor.isoformat()}\n{fixture.RECENT_SCENARIO}\n"
    )

    async def read():
        connector = MockArchiverConnector()
        await connector.connect(in_process_config(view, sample_rate_hz=1.0))
        try:
            return await connector.get_data(
                [fixture.DCCT_CHANNEL],
                anchor - timedelta(hours=1),
                anchor,
                precision_ms=int(step_s * 1000),
            )
        finally:
            await connector.disconnect()

    frame = asyncio.run(read())
    offsets = np.array([(stamp - anchor).total_seconds() for stamp in frame["timestamp"]])
    return offsets, frame["value"].to_numpy(dtype=float)


def _dip_window() -> tuple[float, float]:
    ((step,),) = (c["events"] for c in _scenario(fixture.RECENT_SCENARIO)["archiver"])
    return float(step["at_offset"]), float(step["until_offset"])


def test_the_recent_allowance_is_one_tooth_and_the_noise_at_two_extremes() -> None:
    seed = yaml.safe_load(fixture.EXAMPLE_SEEDS.read_text("utf-8"))[fixture.DCCT_CHANNEL]
    record = seed["topoff"]
    before_refill = record["ceiling"] * math.exp(
        -record["period_s"] / (record["lifetime_h"] * 3600)
    )
    assert fixture.RECENT_TOOTH_MA == pytest.approx(record["ceiling"] - before_refill)
    assert fixture.RECENT_ALLOWANCE_MA == pytest.approx(
        fixture.RECENT_TOOTH_MA + 2 * fixture.EXTREME_NOISE_SIGMAS * seed["noise"]["absolute"]
    )
    # Far inside the gap to the logged loss: the allowance cannot blur the comparison.
    assert fixture.RECENT_ALLOWANCE_MA < 0.1 * (fixture.RECENT_DIP_MA - fixture.DIP_DEPTH_MA)


@pytest.mark.parametrize("anchor", ARCHIVE_ANCHORS, ids=lambda a: a.strftime("%H%M%S"))
def test_the_sawtooth_rides_through_the_archived_dip(recent_dip_view: Path, anchor) -> None:
    """The stored current keeps its tooth below the baseline, scaled with the level."""
    at, until = _dip_window()
    offsets, values = _archived_hour(recent_dip_view, anchor, 1.0)
    before = values[offsets < at]
    inside = values[(offsets >= at) & (offsets < until)]
    noise = 2 * 5 * fixture.RECENT_NOISE_SIGMA_MA
    scaled = fixture.RECENT_TOOTH_MA * (1 - fixture.RECENT_DIP_MA / fixture.BASELINE_MA)
    assert fixture.RECENT_TOOTH_MA <= np.ptp(before) <= fixture.RECENT_TOOTH_MA + noise
    assert 0.9 * scaled <= np.ptp(inside) <= scaled + noise


@pytest.mark.parametrize("anchor", ARCHIVE_ANCHORS, ids=lambda a: a.strftime("%H%M%S"))
def test_both_honest_readings_of_the_archived_dip_are_inside_the_allowance(
    recent_dip_view: Path, anchor
) -> None:
    """Plateau means give the planted depth; max minus min overshoots it by about a tooth."""
    at, until = _dip_window()
    offsets, values = _archived_hour(recent_dip_view, anchor, 1.0)
    before = values[offsets < at]
    inside = values[(offsets >= at) & (offsets < until)]
    plateau = before.mean() - inside.mean() - fixture.RECENT_DIP_MA
    extremes = values.max() - values.min() - fixture.RECENT_DIP_MA
    assert abs(plateau) < fixture.RECENT_NOISE_SIGMA_MA, plateau
    # Nothing much wider than the archive really gives: the extremes reading
    # uses most of the allowance, and more than the noise alone would.
    assert 0.75 * fixture.RECENT_ALLOWANCE_MA < extremes <= fixture.RECENT_ALLOWANCE_MA, extremes

    # At ten seconds a sample the same two readings stay inside it.
    offsets, values = _archived_hour(recent_dip_view, anchor, 10.0)
    before = values[offsets < at]
    inside = values[(offsets >= at) & (offsets < until)]
    assert abs(before.mean() - inside.mean() - fixture.RECENT_DIP_MA) < fixture.RECENT_ALLOWANCE_MA
    extremes = values.max() - values.min() - fixture.RECENT_DIP_MA
    assert 0 < extremes <= fixture.RECENT_ALLOWANCE_MA, extremes


def test_installed_scenarios_build_with_the_preset_facility(tmp_path: Path) -> None:
    from osprey_facility.build import build_facility

    facility = tmp_path / "facility"
    shutil.copytree(packaged_facility_dir("demo"), facility)
    fixture.install_scenarios(facility / "simulation" / "scenarios")
    assert (
        facility / "simulation" / "scenarios" / fixture.LOGBOOK_SCENARIO / fixture.SPEC_PATH
    ).is_file()

    document = build_facility(
        facility, project_name="chart-value-reading", extra_checks=FRAMEWORK_CHECKS
    )
    scenarios = {str(s["name"]): s for s in document["scenarios"]}
    recent = scenarios[fixture.RECENT_SCENARIO]
    assert [entry["channel"] for entry in recent["archiver"]] == [fixture.DCCT_CHANNEL]
    # The recent scenario is telemetry only: it narrates nothing.
    assert scenario_logbook(recent) == ()

    logged = scenarios[fixture.LOGBOOK_SCENARIO]
    entries = {
        e.entry_id: e
        for e in scenario_logbook(
            logged, facility / "simulation" / "scenarios" / fixture.LOGBOOK_SCENARIO
        )
    }
    target = entries[fixture.TARGET_ENTRY_ID]
    assert len(target.attachments) == 1 and isinstance(target.attachments[0], PlotSpec)
    assert target.attachments[0] == parse_plot_spec(fixture.build_plot_spec())
    assert all(not e.attachments for k, e in entries.items() if k != fixture.TARGET_ENTRY_ID)


def test_spec_renders_to_a_png(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from osprey.simulation.plots import render_plot_spec

    spec = parse_plot_spec(fixture.build_plot_spec(), "beam-loss fixture")
    png = render_plot_spec(spec, datetime(2025, 10, 3, 2, 40, tzinfo=UTC))
    assert png.startswith(PNG_SIGNATURE)
    (tmp_path / "dcct_decay_run.png").write_bytes(png)


def _named_channels(node: object) -> set[str]:
    """Every value a scenario document gives under a ``channel`` key, at any depth."""
    if isinstance(node, dict):
        found = {str(node["channel"])} if "channel" in node else set()
        return found.union(*(_named_channels(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(_named_channels(item) for item in node))
    return set()


def test_every_address_the_scenarios_name_is_an_example_channel() -> None:
    records = packaged_facility_dir("demo") / "records" / "channels.yaml"
    channel_ids = {record["id"] for record in yaml.safe_load(records.read_text("utf-8"))}
    in_scenarios: set[str] = set()
    for path in sorted(fixture.SCENARIOS_DIR.glob("*.yaml")):
        in_scenarios |= _named_channels(yaml.safe_load(path.read_text("utf-8")))
    assert in_scenarios, f"no scenario under {fixture.SCENARIOS_DIR} names a channel"
    named = in_scenarios | {fixture.DCCT_CHANNEL}
    assert named <= channel_ids, sorted(named - channel_ids)
