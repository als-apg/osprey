"""The pyat engine's turn-by-turn vocabulary: settings block, descriptions, inputs, start values."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import at
import pytest

from osprey.simulation.engines import pyat as engine
from osprey.simulation.engines import pyat_turn_settings as turn
from osprey_connectors.simulation.engines import record_addresses
from osprey_facility.errors import FacilityBuildError

TURNS = 20
TRIGGER = 4
SAMPLES = TRIGGER + TURNS


def _save(tmp_path: Path, elements: list[Any], name: str = "deck") -> Path:
    lattice = at.Lattice(elements, energy=3e9, particle="electron", periodicity=1)
    path = tmp_path / f"{name}.json"
    at.save_lattice(lattice, str(path))
    return path


@pytest.fixture
def deck(tmp_path: Path) -> Path:
    """An injection marker INJ, a quadrupole Q, monitors BPM1 and BPM2 (and a repeated D)."""
    return _save(
        tmp_path,
        [
            at.Marker("INJ"),
            at.Drift("D", 1.0),
            at.Quadrupole("Q", 0.2, 1.1),
            at.Monitor("BPM1"),
            at.Drift("D", 1.0),
            at.Monitor("BPM2"),
        ],
    )


def _settings(**block: Any) -> dict[str, Any]:
    stated = {"injection_element": "INJ", "turns": TURNS, "trigger_sample": TRIGGER}
    stated.update(block)
    return {"pyat": {turn.BLOCK_KEY: stated}}


def _record(signal: str, address: str, *, element: str | None = None, write: bool = False):
    record: dict[str, Any] = {
        "id": f"SR/{address}",
        "inputs" if write else "reads": [{"address": address}],
        "engine": {"signal": signal},
    }
    if element is not None:
        record["element"] = element
    return record


def _kick(address: str, *, element: str | None = "Q", write: bool = True, **words: Any):
    record = _record("pulsed_kick", address, element=element, write=write)
    record["engine"].update(words)
    return record


PICKUP: dict[str, Any] = {
    "shape": "round",
    "radius": 0.016,
    "buttons": [45.0, 135.0, 225.0, 315.0],
    "half_width": 14.0,
    "x": {"plus": [1, 4], "minus": [2, 3]},
    "y": {"plus": [1, 2], "minus": [3, 4]},
}
#: The engine block of a status word whose other bits read 3.
WORD: dict[str, Any] = {"signal": "armed_word", "bit": 5, "background": 3}
TABLE: dict[str, Any] = {
    "shape": "table",
    "table": "pickup.json",
    "buttons": 4,
    "x": PICKUP["x"],
    "y": PICKUP["y"],
}


def _table(path: Path, *, buttons: int = 4) -> Path:
    """A table of ``buttons`` buttons on a 5 by 5 grid, each leaning to its own corner."""
    grid = [-0.002, -0.001, 0.0, 0.001, 0.002]
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1), (1, 0), (0, 1)][:buttons]
    values = [[[1.0 + 60.0 * (cx * x + cy * y) for x in grid] for y in grid] for cx, cy in corners]
    path.write_text(json.dumps({"x": grid, "y": grid, "buttons": values}), encoding="utf-8")
    return path


def kind_of(record: dict[str, Any]) -> str:
    return str(record["engine"]["signal"])


# --- The settings block ---------------------------------------------------------------


class TestIsTurnByTurn:
    def test_no_block_is_todays_ring(self) -> None:
        assert turn.is_turn_by_turn({"pyat": {"solve": "periodic"}}) is False
        assert turn.is_turn_by_turn(None) is False
        assert turn.is_turn_by_turn({}) is False

    def test_block_makes_a_turn_by_turn_ring(self) -> None:
        assert turn.is_turn_by_turn(_settings()) is True

    def test_importable_without_pyat_names(self) -> None:
        # The helper reads raw settings only; it takes no deck.
        assert turn.is_turn_by_turn({"pyat": {turn.BLOCK_KEY: {"injection_element": "X"}}})


class TestPrepareBlock:
    def test_defaults(self, deck: Path) -> None:
        prepared = engine.prepare(deck, {"pyat": {turn.BLOCK_KEY: {"injection_element": "INJ"}}})
        block = prepared.turn_by_turn
        assert isinstance(block, turn.TurnSettings)
        assert block.injection_element == "INJ"
        assert block.injection_index == 0
        assert block.turns == turn.DEFAULT_TURNS
        assert block.trigger_sample == turn.DEFAULT_TRIGGER_SAMPLE
        assert block.samples == turn.DEFAULT_TRIGGER_SAMPLE + turn.DEFAULT_TURNS
        assert block.particles == turn.DEFAULT_PARTICLES
        assert block.processes == 1
        assert block.launch == (0.0,) * 6
        assert block.jitter == turn.DEFAULT_JITTER == (5e-5, 0.0, 3e-5, 0.0, 0.0, 0.0)
        assert block.twiss == turn.InjectedTwiss(None, None, None)
        assert block.mismatch == (1.0, 1.0)
        assert block.aperture is None
        assert block.readout.tone_period == turn.DEFAULT_TONE_PERIOD

    def test_todays_ring_has_no_block(self, deck: Path) -> None:
        assert engine.prepare(deck, {}).turn_by_turn is None

    def test_normalises_every_key(self, deck: Path) -> None:
        settings = _settings(
            injection_element="Q",
            particles=8,
            processes=3,
            launch={"x": 1e-3, "py": -2e-4, "delta": 1e-3},
            emittance_x=2e-9,
            emittance_y=1e-11,
            sigma_delta=1e-3,
            sigma_z=3e-3,
            jitter={"x": 1e-5, "y": 0, "px": 2e-6, "delta": 1e-4, "ct": 3e-4},
            twiss={"beta": [7.0, 3.0], "alpha": [0.4, -0.2], "dispersion": [0.1, 0, 0, 0]},
            mismatch={"x": 1.5},
            aperture={"x": 3e-3, "y": 5e-3, "shape": "rectangular"},
            sum_per_charge=2,
            sum_per_stored=0.5,
            sum_floor=0.01,
            position_noise=1e-5,
            sum_noise=1e-3,
            floor_noise=1e-3,
            tone_period=7,
            tone_amplitude=0.5,
        )
        block = engine.prepare(deck, settings).turn_by_turn
        assert block.injection_index == 2
        assert block.samples == SAMPLES
        assert block.particles == 8
        assert block.processes == 3
        assert block.launch == (1e-3, 0.0, 0.0, -2e-4, 1e-3, 0.0)
        assert (block.emittance_x, block.emittance_y) == (2e-9, 1e-11)
        assert (block.sigma_delta, block.sigma_z) == (1e-3, 3e-3)
        assert block.jitter == (1e-5, 2e-6, 0.0, 0.0, 1e-4, 3e-4)
        assert block.twiss == turn.InjectedTwiss(
            beta=(7.0, 3.0), alpha=(0.4, -0.2), dispersion=(0.1, 0.0, 0.0, 0.0)
        )
        assert block.mismatch == (1.5, 1.0)
        assert block.aperture == turn.Aperture("rectangular", 3e-3, 5e-3)
        readout = block.readout
        assert readout.sum_per_charge == 2.0 and isinstance(readout.sum_per_charge, float)
        assert readout.sum_per_stored == 0.5
        assert readout.sum_floor == 0.01
        assert (readout.position_noise, readout.sum_noise, readout.floor_noise) == (
            1e-5,
            1e-3,
            1e-3,
        )
        assert (readout.tone_period, readout.tone_amplitude) == (7, 0.5)

    def test_pyat_unknown_key_remedy_names_the_block(self, deck: Path) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, {"pyat": {"bogus": 1}})
        assert turn.BLOCK_KEY in caught.value.remedy

    @pytest.mark.parametrize(
        ("block", "detail"),
        [
            ("yes", f"settings key pyat.{turn.BLOCK_KEY} is not a map"),
            ({"injection_element": "INJ", "turnz": 3}, "carries unknown keys turnz"),
            ({"turns": 3}, "lacks injection_element"),
            ({"injection_element": ""}, "injection_element is ''"),
            ({"injection_element": "INJ", "turns": 0}, ".turns is 0"),
            ({"injection_element": "INJ", "turns": 2.5}, ".turns is 2.5"),
            ({"injection_element": "INJ", "turns": True}, ".turns is True"),
            ({"injection_element": "INJ", "trigger_sample": -1}, ".trigger_sample is -1"),
            ({"injection_element": "INJ", "particles": 0}, ".particles is 0"),
            ({"injection_element": "INJ", "processes": 0}, ".processes is 0"),
            ({"injection_element": "INJ", "processes": 2.5}, ".processes is 2.5"),
            ({"injection_element": "INJ", "launch": [0, 0]}, ".launch is not a map"),
            ({"injection_element": "INJ", "launch": {"z": 1}}, "launch carries unknown keys z"),
            ({"injection_element": "INJ", "launch": {"x": "a"}}, ".launch.x is 'a'"),
            ({"injection_element": "INJ", "emittance_x": -1e-9}, ".emittance_x is -1e-09"),
            ({"injection_element": "INJ", "sigma_z": float("nan")}, ".sigma_z is nan"),
            ({"injection_element": "INJ", "jitter": {"x": -1}}, ".jitter.x is -1"),
            ({"injection_element": "INJ", "jitter": {"q": 1}}, "jitter carries unknown keys q"),
            ({"injection_element": "INJ", "jitter": {"delta": -1e-4}}, ".jitter.delta is -0.0001"),
            ({"injection_element": "INJ", "mismatch": {"x": 0}}, ".mismatch is {'x': 0}"),
            ({"injection_element": "INJ", "mismatch": {"x": -2}}, ".mismatch.x is -2"),
            ({"injection_element": "INJ", "mismatch": {"z": 2}}, "mismatch carries unknown keys z"),
            ({"injection_element": "INJ", "mismatch": 1.5}, ".mismatch is not a map"),
            ({"injection_element": "INJ", "twiss": {"beta": [1.0]}}, ".twiss.beta is [1.0]"),
            ({"injection_element": "INJ", "twiss": {"beta": [0, 1]}}, ".twiss.beta is [0, 1]"),
            ({"injection_element": "INJ", "twiss": {"beta": 4.0}}, ".twiss.beta is 4.0"),
            (
                {"injection_element": "INJ", "twiss": {"alpha": [0, "a"]}},
                ".twiss.alpha is 'a'",
            ),
            (
                {"injection_element": "INJ", "twiss": {"dispersion": [0, 0]}},
                ".twiss.dispersion is [0, 0]",
            ),
            ({"injection_element": "INJ", "twiss": {"gamma": [1, 1]}}, "twiss carries unknown"),
            ({"injection_element": "INJ", "aperture": {"x": 1e-3}}, ".aperture lacks y"),
            ({"injection_element": "INJ", "aperture": {"x": 0, "y": 1}}, ".aperture.x is 0"),
            (
                {"injection_element": "INJ", "aperture": {"x": 1, "y": 1, "shape": "round"}},
                ".aperture.shape is 'round'",
            ),
            ({"injection_element": "INJ", "sum_floor": -0.1}, ".sum_floor is -0.1"),
            ({"injection_element": "INJ", "position_noise": "x"}, ".position_noise is 'x'"),
            ({"injection_element": "INJ", "position_scale": 0}, ".position_scale is 0"),
            ({"injection_element": "INJ", "position_scale": -1}, ".position_scale is -1"),
            (
                {"injection_element": "INJ", "position_scale": float("inf")},
                ".position_scale is inf",
            ),
            ({"injection_element": "INJ", "position_scale": "nm"}, ".position_scale is 'nm'"),
            ({"injection_element": "INJ", "position_scale": True}, ".position_scale is True"),
            ({"injection_element": "INJ", "tone_period": 0}, ".tone_period is 0"),
            ({"injection_element": "INJ", "tone_amplitude": -1}, ".tone_amplitude is -1"),
        ],
        ids=lambda value: str(value)[:40],
    )
    def test_refusals(self, deck: Path, block: Any, detail: str) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, {"pyat": {turn.BLOCK_KEY: block}}, model="SR")
        assert caught.value.kind == "engine-invalid"
        assert caught.value.record_id == "SR"
        assert caught.value.record_kind == "model"
        assert detail in caught.value.detail

    def test_an_aperture_may_state_a_rectangles_limits(self, deck: Path) -> None:
        stated = {"shape": "rectangular", "x": [-0.03, 0.006], "y": 0.01}
        block = engine.prepare(deck, _settings(aperture=stated)).turn_by_turn
        assert block.aperture == turn.Aperture("rectangular", (-0.03, 0.006), 0.01)
        assert block.aperture.keywords == {"rectangular": ((-0.03, 0.006), 0.01)}

    def test_no_apertures_list_is_no_element_aperture(self, deck: Path) -> None:
        assert engine.prepare(deck, _settings()).turn_by_turn.apertures == ()

    def test_each_apertures_item_selects_its_elements_in_the_deck(self, deck: Path) -> None:
        # Deck: INJ, D [0, 1], Q [1, 1.2], BPM1, D [1.2, 2.2], BPM2.
        items = [
            {"class": "Drift", "x": 0.02, "y": 0.01},
            {"element": "BPM1", "shape": "rectangular", "x": [-0.03, 0.006], "y": 0.02},
            {"s": [1.0, 1.5], "x": 0.004, "y": 0.003},
        ]
        block = engine.prepare(deck, _settings(apertures=items)).turn_by_turn
        assert block.apertures == (
            turn.ElementAperture(turn.Aperture("elliptical", 0.02, 0.01), (1, 4)),
            turn.ElementAperture(turn.Aperture("rectangular", (-0.03, 0.006), 0.02), (3,)),
            turn.ElementAperture(turn.Aperture("elliptical", 0.004, 0.003), (2,)),
        )

    def test_a_class_selects_its_subclasses_with_a_length(self, deck: Path) -> None:
        items = [{"class": "Element", "x": 0.02, "y": 0.01}]
        block = engine.prepare(deck, _settings(apertures=items)).turn_by_turn
        assert block.apertures[0].indexes == (1, 2, 4)

    @pytest.mark.parametrize(
        ("items", "detail"),
        [
            ({"class": "Drift"}, ".apertures is not a list"),
            (["Drift"], ".apertures[0] is not a map"),
            ([{"x": 1e-3, "y": 1e-3}], ".apertures[0] names none of class, element, s"),
            (
                [{"class": "Drift", "element": "D", "x": 1e-3, "y": 1e-3}],
                ".apertures[0] names class and element",
            ),
            ([{"class": "Drift", "x": 1e-3, "y": 1e-3, "r": 1}], "carries unknown keys r"),
            ([{"class": "Drift", "x": 1e-3}], ".apertures[0] lacks y"),
            ([{"class": "Drift", "x": 0, "y": 1e-3}], ".apertures[0].x is 0"),
            ([{"class": "Drift", "x": [-1e-3, 2e-3], "y": 1e-3}], "limits on an ellipse"),
            (
                [{"class": "Drift", "shape": "rectangular", "x": [2e-3, 1e-3], "y": 1e-3}],
                ".apertures[0].x is [0.002, 0.001]",
            ),
            (
                [{"class": "Drift", "shape": "rectangular", "x": [1e-3], "y": 1e-3}],
                ".apertures[0].x is [0.001]",
            ),
            ([{"class": "Drift", "shape": "round", "x": 1, "y": 1}], ".shape is 'round'"),
            ([{"class": 3, "x": 1e-3, "y": 1e-3}], ".apertures[0].class is 3"),
            ([{"class": "Wedge", "x": 1e-3, "y": 1e-3}], "class Wedge is no element class"),
            ([{"class": "Sextupole", "x": 1e-3, "y": 1e-3}], "selects no element"),
            ([{"class": "Marker", "x": 1e-3, "y": 1e-3}], "selects no element"),
            ([{"element": "NOPE", "x": 1e-3, "y": 1e-3}], "selects no element"),
            ([{"s": [1.0], "x": 1e-3, "y": 1e-3}], ".apertures[0].s is [1.0]"),
            ([{"s": [1.5, 1.0], "x": 1e-3, "y": 1e-3}], ".apertures[0].s is [1.5, 1.0]"),
            ([{"s": [-1.0, 1.0], "x": 1e-3, "y": 1e-3}], ".apertures[0].s is [-1.0, 1.0]"),
            ([{"s": [0.0, 9.0], "x": 1e-3, "y": 1e-3}], "ends beyond the deck"),
            ([{"s": [0.6, 0.9], "x": 1e-3, "y": 1e-3}], "selects no element"),
        ],
        ids=lambda value: str(value)[:48],
    )
    def test_apertures_refusals(self, deck: Path, items: Any, detail: str) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, _settings(apertures=items), model="SR")
        assert caught.value.kind == "engine-invalid"
        assert caught.value.record_id == "SR"
        assert detail in caught.value.detail

    def test_no_pickup_is_stated_by_default(self, deck: Path) -> None:
        block = engine.prepare(deck, _settings()).turn_by_turn
        assert block.pickup is None
        assert block.pickups == ()
        assert block.pickup_of("BPM1") is None

    def test_the_rings_pickup_is_every_monitors(self, deck: Path) -> None:
        block = engine.prepare(deck, _settings(pickup=PICKUP)).turn_by_turn
        assert block.pickup.buttons == 4
        assert block.pickup_of("BPM1") is block.pickup
        assert block.pickup_of("BPM2") is block.pickup

    def test_a_monitor_takes_the_last_pickups_item_that_names_it(self, deck: Path) -> None:
        two = {
            "shape": "round",
            "radius": 0.02,
            "buttons": [0.0, 180.0],
            "diameter": 0.006,
            "x": {"plus": [1], "minus": [2]},
            "y": {"plus": [1], "minus": [2], "scale": 0.01},
        }
        items = [
            {"elements": ["BPM1", "BPM2"], **two},
            {"elements": ["BPM2"], **PICKUP, "x": {**PICKUP["x"], "scale": 0.012}},
        ]
        block = engine.prepare(deck, _settings(pickup=PICKUP, pickups=items)).turn_by_turn
        assert block.pickup_of("BPM1").buttons == 2
        assert block.pickup_of("BPM2").scale_x == 0.012
        assert block.pickup_of("Q") is block.pickup
        only = engine.prepare(deck, _settings(pickups=items[:1])).turn_by_turn
        assert only.pickup is None
        assert only.pickup_of("BPM1").buttons == 2
        assert only.pickup_of("Q") is None

    def test_a_table_is_found_relative_to_the_decks_directory(self, deck: Path) -> None:
        (deck.parent / "tables").mkdir()
        _table(deck.parent / "tables" / "pickup.json")
        stated = {**TABLE, "table": "tables/pickup.json"}
        block = engine.prepare(deck, _settings(pickup=stated)).turn_by_turn
        assert block.pickup.buttons == 4
        assert block.pickup.response(0.0, 0.0).sum() == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("block", "detail"),
        [
            ({"pickup": "round"}, ".pickup is not a map"),
            ({"pickup": {**PICKUP, "shape": "oval"}}, ".pickup.shape is 'oval'"),
            ({"pickup": {**PICKUP, "radius": -1}}, ".pickup.radius is -1"),
            ({"pickup": {**PICKUP, "gap": 1}}, ".pickup carries unknown keys gap"),
            ({"pickup": {**PICKUP, "elements": ["BPM1"]}}, "unknown keys elements"),
            (
                {"pickup": {**PICKUP, "x": {"plus": [1, 5], "minus": [2]}}},
                ".pickup.x.plus names button 5",
            ),
            ({"pickup": {**PICKUP, "y": {"plus": [1, 2]}}}, ".pickup.y.minus is None"),
            (
                {"pickup": {**PICKUP, "y": {"plus": [1, 4], "minus": [2, 3]}}},
                "does not move with the beam along y",
            ),
            ({"pickups": {"elements": ["BPM1"]}}, ".pickups is not a list"),
            ({"pickups": ["BPM1"]}, ".pickups[0].elements is None"),
            ({"pickups": [PICKUP]}, ".pickups[0].elements is None"),
            ({"pickups": [{**PICKUP, "elements": "BPM1"}]}, ".pickups[0].elements is 'BPM1'"),
            ({"pickups": [{**PICKUP, "elements": []}]}, ".pickups[0].elements is []"),
            (
                {"pickups": [{**PICKUP, "elements": ["BPM1", "NOPE"]}]},
                ".pickups[0]: element NOPE selects no element",
            ),
            (
                {"pickups": [{**PICKUP, "elements": ["BPM1"]}, {"elements": ["BPM2"]}]},
                ".pickups[1].shape is None",
            ),
        ],
        ids=lambda value: str(value)[:48],
    )
    def test_pickup_refusals(self, deck: Path, block: Any, detail: str) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, _settings(**block), model="SR")
        assert caught.value.kind == "engine-invalid"
        assert caught.value.record_id == "SR"
        assert caught.value.record_kind == "model"
        assert detail in caught.value.detail

    def test_no_level_is_stated_by_default(self, deck: Path) -> None:
        block = engine.prepare(deck, _settings(pickup=PICKUP)).turn_by_turn
        assert block.levels == ()
        assert block.level_of("BPM1") is None

    def test_a_levels_item_states_the_sum_and_the_buttons_of_its_monitors(self, deck: Path) -> None:
        items = [
            {"elements": ["BPM1"], "sum": 0.86, "buttons": [0.9, 0.95, 1.0, 1.05]},
            {"elements": ["BPM2"], "buttons": 0.94},
        ]
        block = engine.prepare(deck, _settings(pickup=PICKUP, levels=items)).turn_by_turn
        assert block.level_of("BPM1") == turn.MonitorLevel(0.86, (0.9, 0.95, 1.0, 1.05))
        assert block.level_of("BPM2") == turn.MonitorLevel(1.0, (0.94,) * 4)
        assert block.level_of("Q") is None

    def test_a_sum_level_needs_no_pickup(self, deck: Path) -> None:
        items = [{"elements": ["BPM1", "BPM2"], "sum": 2}]
        block = engine.prepare(deck, _settings(levels=items)).turn_by_turn
        assert block.level_of("BPM1") == block.level_of("BPM2") == turn.MonitorLevel(2.0, None)

    def test_one_number_is_every_button_of_the_monitors_own_pickup(self, deck: Path) -> None:
        two = {
            "shape": "round",
            "radius": 0.02,
            "buttons": [0.0, 180.0],
            "diameter": 0.006,
            "x": {"plus": [1], "minus": [2]},
            "y": {"plus": [1], "minus": [2], "scale": 0.01},
        }
        block = engine.prepare(
            deck,
            _settings(
                pickup=PICKUP,
                pickups=[{"elements": ["BPM2"], **two}],
                levels=[{"elements": ["BPM1", "BPM2"], "buttons": 0.5}],
            ),
        ).turn_by_turn
        assert block.level_of("BPM1").buttons == (0.5,) * 4
        assert block.level_of("BPM2").buttons == (0.5,) * 2

    @pytest.mark.parametrize(
        ("block", "detail"),
        [
            ({"levels": {"elements": ["BPM1"], "sum": 1.0}}, ".levels is not a list"),
            ({"levels": ["BPM1"]}, ".levels[0] is not a map"),
            ({"levels": [{"sum": 0.9}]}, ".levels[0].elements is None"),
            ({"levels": [{"elements": "BPM1", "sum": 0.9}]}, ".levels[0].elements is 'BPM1'"),
            ({"levels": [{"elements": [], "sum": 0.9}]}, ".levels[0].elements is []"),
            ({"levels": [{"elements": ["BPM1"]}]}, ".levels[0] states no level"),
            (
                {"levels": [{"elements": ["BPM1"], "sum": 0.9, "gain": 1.0}]},
                ".levels[0] carries unknown keys gain",
            ),
            (
                {"levels": [{"elements": ["BPM1", "NOPE"], "sum": 0.9}]},
                ".levels[0]: element NOPE selects no element",
            ),
            (
                {"levels": [{"elements": ["BPM1"], "sum": 0.9}, {"elements": ["BPM1"], "sum": 1}]},
                ".levels[1] names element BPM1 a second time",
            ),
            ({"levels": [{"elements": ["BPM1"], "sum": 0}]}, ".levels[0].sum is 0"),
            ({"levels": [{"elements": ["BPM1"], "sum": -0.5}]}, ".levels[0].sum is -0.5"),
            ({"levels": [{"elements": ["BPM1"], "sum": float("inf")}]}, ".levels[0].sum is inf"),
            ({"levels": [{"elements": ["BPM1"], "sum": float("nan")}]}, ".levels[0].sum is nan"),
            ({"levels": [{"elements": ["BPM1"], "sum": True}]}, ".levels[0].sum is True"),
            ({"levels": [{"elements": ["BPM1"], "sum": "0.9"}]}, ".levels[0].sum is '0.9'"),
            (
                {"levels": [{"elements": ["BPM1"], "buttons": 0.9}]},
                ".levels[0].buttons states button levels for BPM1, which states no pickup",
            ),
            (
                {"pickup": PICKUP, "levels": [{"elements": ["BPM1"], "buttons": [0.9, 0.9]}]},
                ".levels[0].buttons states 2 levels for BPM1, whose pickup has 4 buttons",
            ),
            (
                {"pickup": PICKUP, "levels": [{"elements": ["BPM1"], "buttons": [1, 1, 0.0, 1]}]},
                ".levels[0].buttons[2] is 0.0",
            ),
            (
                {"pickup": PICKUP, "levels": [{"elements": ["BPM1"], "buttons": None}]},
                ".levels[0].buttons is None",
            ),
        ],
        ids=lambda value: str(value)[:60],
    )
    def test_level_refusals(self, deck: Path, block: Any, detail: str) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, _settings(**block), model="SR")
        assert caught.value.kind == "engine-invalid"
        assert caught.value.record_id == "SR"
        assert caught.value.record_kind == "model"
        assert detail in caught.value.detail

    def test_a_missing_table_is_named_with_its_resolved_path(self, deck: Path) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, _settings(pickup=TABLE), model="SR")
        assert caught.value.kind == "engine-invalid"
        assert str(deck.parent.resolve() / "pickup.json") in caught.value.detail
        assert "cannot be read" in caught.value.detail

    def test_a_malformed_table_is_named_with_its_resolved_path(self, deck: Path) -> None:
        path = _table(deck.parent / "pickup.json", buttons=3)
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, _settings(pickups=[{"elements": ["BPM1"], **TABLE}]), model="SR")
        assert str(path.resolve()) in caught.value.detail
        assert "buttons has shape [3, 5, 5]" in caught.value.detail
        assert ".pickups[0].table" in caught.value.detail

    @pytest.mark.parametrize(("element", "count"), [("NOPE", 0), ("D", 2)])
    def test_injection_element_held_once(self, deck: Path, element: str, count: int) -> None:
        with pytest.raises(engine.ElementStop) as caught:
            engine.prepare(deck, _settings(injection_element=element), model="SR")
        assert caught.value.element == element
        assert caught.value.count == count
        assert caught.value.record_id == "SR"
        assert f"pyat.{turn.BLOCK_KEY}.injection_element" in caught.value.detail


# --- Descriptions ---------------------------------------------------------------------


class TestDescribe:
    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            (_record("arm", "B1:ARM", element="BPM1", write=True), ("setpoint", "pass", "arm")),
            (_record("armed", "B1:ARMED", element="BPM1"), ("output", "event", "armed")),
            (
                {**_record("armed_word", "B1:WORD", element="BPM1"), "engine": WORD},
                ("output", "event", "armed_word"),
            ),
            (
                _record("record_count", "B1:COUNT", element="BPM1"),
                ("output", "event", "record_count"),
            ),
            (_record("turn_x", "B1:TBT:X", element="BPM1"), ("output", "event", "turn_x")),
            (_record("turn_y", "B1:TBT:Y", element="BPM1"), ("output", "event", "turn_y")),
            (_record("turn_sum", "B1:TBT:S", element="BPM1"), ("output", "event", "turn_sum")),
            (_record("turns_tracked", "SR:TURNS"), ("output", "event", "turns_tracked")),
            (_record("turns_survived", "SR:SURVIVED"), ("output", "event", "turns_survived")),
            (_record("monitors_reached", "SR:REACHED"), ("output", "event", "monitors_reached")),
            (_record("shot_status", "SR:STATUS"), ("output", "event", "shot_status")),
            (
                _record("element_charge", "T:CHARGE", element="Q"),
                ("output", "event", "element_charge"),
            ),
            (_record("rf_switch", "SR:RF", write=True), ("setpoint", "pass", "rf_switch")),
            (_record("offset_x", "SR:INJ:DX", write=True), ("setpoint", "pass", "offset_x")),
            (_record("offset_ct", "SR:INJ:DCT", write=True), ("setpoint", "pass", "offset_ct")),
            (_record("mismatch_y", "SR:INJ:MY", write=True), ("setpoint", "pass", "mismatch_y")),
            (_record("pilot_tone", "SR:TONE", write=True), ("setpoint", "pass", "pilot_tone")),
            (_record("stored", "SR:BUSY", write=True), ("setpoint", "pass", "stored")),
            (
                _record("stored", "B1:MODE", element="BPM1", write=True),
                ("setpoint", "pass", "stored"),
            ),
        ],
        ids=lambda value: record_addresses(value)[0] if isinstance(value, dict) else "",
    )
    def test_signal(self, record: dict[str, Any], expected: tuple[str, str, str]) -> None:
        described = engine.describe(record)
        marks = {"marks"} if kind_of(record) == "arm" else set()
        assert set(described) == {"engine_role", "plane", "refresh", "kind"} | marks
        role, refresh, kind = expected
        assert described["engine_role"] == role
        assert described["plane"] is None
        assert described["refresh"] == refresh
        assert described["kind"] == kind

    def test_arm_alone_carries_the_command_mark(self) -> None:
        arm = engine.describe(_record("arm", "B1:ARM", element="BPM1", write=True))
        assert arm["marks"] == ["command"]
        for signal in ("rf_switch", "pilot_tone", "stored"):
            assert "marks" not in engine.describe(_record(signal, "SR:SET", write=True))

    def test_every_signal_is_described(self) -> None:
        assert set(turn.SIGNALS) == {
            "arm",
            "armed",
            "armed_word",
            "record_count",
            "turn_x",
            "turn_y",
            "turn_sum",
            "turns_tracked",
            "turns_survived",
            "monitors_reached",
            "shot_status",
            "element_charge",
            "rf_switch",
            "pilot_tone",
            "stored",
            *(f"offset_{key}" for key in turn.LAUNCH_KEYS),
            "mismatch_x",
            "mismatch_y",
            "pulsed_kick",
            "shot_fault",
            "delivery_delay",
            "shot_turns",
        }
        assert turn.BEAM_SIGNALS <= turn.SETTING_SIGNALS & turn.RING_SIGNALS
        assert set(turn.SHOT_SIGNALS) <= turn.RING_SIGNALS - turn.SETTING_SIGNALS

    @pytest.mark.parametrize(
        ("record", "text"),
        [
            (_record("fire", "X:F", write=True), "unknown signal 'fire'"),
            (
                _record("arm", "B1:ARM", element="BPM1"),
                "is a setting; wire it under `inputs`",
            ),
            (_record("rf_switch", "SR:RF"), "is a setting; wire it under `inputs`"),
            (_record("armed", "B1:ARMED", element="BPM1", write=True), "is read only"),
            (_record("turn_x", "B1:TBT:X", element="BPM1", write=True), "is read only"),
            (_record("turns_tracked", "SR:TURNS", write=True), "is read only"),
            (_record("arm", "B1:ARM", write=True), "names no monitor element"),
            (_record("armed", "B1:ARMED"), "names no monitor element"),
            (_record("turn_sum", "B1:TBT:S"), "names no monitor element"),
            (_record("armed_word", "B1:WORD"), "names no monitor element"),
            (_record("record_count", "B1:COUNT"), "names no monitor element"),
            (_record("record_count", "B1:COUNT", element="BPM1", write=True), "is read only"),
            (_record("element_charge", "T:CHARGE"), "signal element_charge names no element"),
            (_record("element_charge", "T:CHARGE", element="Q", write=True), "is read only"),
            (_record("delivery_delay", "D"), "is a setting; wire it under"),
            (_record("delivery_delay", "D", element="BPM1", write=True), "names an element"),
            (_record("shot_fault", "F", write=True), "signal shot_fault names no element"),
            (_record("shot_fault", "F", element="BPM1"), "is a setting; wire it under"),
            (_record("turns_tracked", "SR:TURNS", element="BPM1"), "names an element"),
            (_record("turns_survived", "SR:SURVIVED", element="BPM1"), "names an element"),
            (_record("monitors_reached", "SR:REACHED", element="BPM1"), "names an element"),
            (_record("shot_status", "SR:STATUS", element="BPM1"), "names an element"),
            (_record("shot_status", "SR:STATUS", write=True), "is read only"),
            (_record("rf_switch", "SR:RF", element="Q", write=True), "names an element"),
            (_record("pilot_tone", "SR:TONE", element="Q", write=True), "names an element"),
            (_record("offset_px", "SR:INJ:DPX", element="Q", write=True), "names an element"),
            (_record("mismatch_x", "SR:INJ:MX"), "is a setting; wire it under `inputs`"),
            (_record("offset_z", "SR:INJ:DZ", write=True), "unknown signal 'offset_z'"),
            (_record("shot_turns", "SR:TBT:N"), "is a setting; wire it under `inputs`"),
            (_record("shot_turns", "SR:TBT:N", element="Q", write=True), "names an element"),
            (
                {
                    **_record("shot_turns", "SR:TBT:N", write=True),
                    "engine": {"signal": "shot_turns", "plane": "x"},
                },
                "beside plane",
            ),
        ],
        ids=lambda value: (
            record_addresses(value)[0] if isinstance(value, dict) else str(value)[:30]
        ),
    )
    def test_refusals(self, record: dict[str, Any], text: str) -> None:
        with pytest.raises(ValueError, match=record_addresses(record)[0]) as caught:
            engine.describe(record)
        assert text in str(caught.value)

    def test_the_turns_a_shot_tracks_is_a_setpoint_that_may_state_a_start(self) -> None:
        record = _record("shot_turns", "SR:TBT:N", write=True)
        record["engine"]["start"] = 100
        assert engine.describe(record) == {
            "engine_role": "setpoint",
            "plane": None,
            "refresh": "pass",
            "kind": "shot_turns",
        }

    @pytest.mark.parametrize(
        ("signal", "element", "write"),
        [
            ("turn_x", "BPM1", False),
            ("turn_sum", "BPM1", False),
            ("armed", "BPM1", False),
            ("turns_tracked", None, False),
            ("stored", None, True),
            ("offset_x", None, True),
        ],
    )
    def test_a_calibration_is_refused_on_every_signal(
        self, signal: str, element: str | None, write: bool
    ) -> None:
        record = _record(signal, "SR:TBT:RECORD", element=element, write=write)
        engine.describe(record)
        record["calibration"] = {"curve": {"linear": {"gain": 1000.0, "offset": 0.0}}}
        with pytest.raises(ValueError, match="SR:TBT:RECORD") as caught:
            engine.describe(record)
        assert f"signal {signal} states a calibration" in str(caught.value)
        assert "remove the calibration" in str(caught.value)
        assert ("error `gain`" in str(caught.value)) == (signal == "turn_sum")

    def test_signal_beside_other_engine_words_is_refused(self) -> None:
        record = _record("arm", "B1:ARM", element="BPM1", write=True)
        record["engine"]["attribute"] = "KickAngle"
        with pytest.raises(ValueError, match="B1:ARM") as caught:
            engine.describe(record)
        assert "attribute" in str(caught.value)

    def test_a_pulsed_kick_is_a_setting_of_its_element(self) -> None:
        described = engine.describe(_kick("K:KICK", plane="x", scale=2.0e-4, pulse=[1.0, 0.5]))
        assert described["engine_role"] == "setpoint"
        assert described["kind"] == "pulsed_kick"
        assert described["plane"] is None  # no corrector: the closed orbit never sees it
        assert engine.describe(_kick("K:KICK", plane="y"))["refresh"] == "pass"

    @pytest.mark.parametrize(
        ("record", "text"),
        [
            (_kick("K:NONE", element=None, plane="x"), "names no element"),
            (_kick("K:READ", write=False, plane="x"), "is a setting; wire it under `inputs`"),
            (_kick("K:PLANE"), "states no plane; use x or y"),
            (_kick("K:Z", plane="z"), "plane 'z'; use x or y"),
            (_kick("K:SCALE", plane="x", scale="big"), "scale 'big' is not a number"),
            (_kick("K:NAN", plane="x", scale=float("nan")), "is not a number"),
            (_kick("K:EMPTY", plane="x", pulse=[]), "pulse [] is not a list of numbers"),
            (_kick("K:WORD", plane="x", pulse=[1.0, "half"]), "is not a list of numbers"),
            (_kick("K:ONE", plane="x", pulse=1.0), "is not a list of numbers"),
            (_kick("K:START", plane="x", start="on"), "start 'on' is not a finite number"),
            (_kick("K:INF", plane="x", start=float("inf")), "start inf is not a finite number"),
            (_kick("K:TRUE", plane="x", start=True), "start True is not a finite number"),
            (_kick("K:MORE", plane="x", attribute="KickAngle"), "beside attribute"),
        ],
        ids=lambda value: (
            record_addresses(value)[0] if isinstance(value, dict) else str(value)[:30]
        ),
    )
    def test_pulsed_kick_refusals(self, record: dict[str, Any], text: str) -> None:
        with pytest.raises(ValueError, match=record_addresses(record)[0]) as caught:
            engine.describe(record)
        assert text in str(caught.value)

    def test_a_kicks_words_are_refused_on_another_signal(self) -> None:
        record = _record("pilot_tone", "SR:TONE", write=True)
        record["engine"]["plane"] = "x"
        with pytest.raises(ValueError, match="beside plane"):
            engine.describe(record)

    @pytest.mark.parametrize(
        ("words", "text"),
        [
            ({}, "states no bit"),
            ({"bit": -1}, "bit -1 is not a whole number from 0 to 30"),
            ({"bit": 31}, "bit 31 is not a whole number from 0 to 30"),
            ({"bit": 5.0}, "bit 5.0 is not"),
            ({"bit": True}, "bit True is not"),
            ({"bit": 5, "background": -1}, "background -1 is not a whole number from 0 to"),
            ({"bit": 5, "background": 2**31}, "background 2147483648 is not"),
            ({"bit": 5, "background": 48}, "background 48 sets bit 5"),
            ({"bit": 5, "mask": 1}, "beside mask"),
        ],
        ids=str,
    )
    def test_a_malformed_status_word_is_refused(self, words: dict[str, Any], text: str) -> None:
        record = _record("armed_word", "B1:WORD", element="BPM1")
        record["engine"].update(words)
        with pytest.raises(ValueError) as caught:
            engine.describe(record)
        assert text in str(caught.value) and "B1:WORD" in str(caught.value)

    def test_a_bit_is_refused_on_another_signal(self) -> None:
        record = _record("armed", "B1:ARMED", element="BPM1")
        record["engine"]["bit"] = 5
        with pytest.raises(ValueError, match="names signal armed beside bit"):
            engine.describe(record)

    def test_slices_are_no_monitor_element(self) -> None:
        record = _record("turn_x", "B1:TBT:X")
        record["slices"] = [{"element": "BPM1", "weight": 1.0}]
        with pytest.raises(ValueError, match="names no monitor element"):
            engine.describe(record)

    def test_todays_records_are_unchanged(self) -> None:
        monitor = {
            "id": "m",
            "reads": [{"address": "B:X"}],
            "element": "BPM1",
            "engine": {"axis": "x"},
        }
        assert engine.describe(monitor)["engine_role"] == "monitor"
        assert engine.describe(monitor)["plane"] == "x"


# --- Inputs ---------------------------------------------------------------------------


class TestDescribeInput:
    @pytest.mark.parametrize("signal", ["shot", "charge", "stored_current"])
    def test_accepted(self, signal: str) -> None:
        described = engine.describe_input({"address": "INJ:SHOT", "engine": {"signal": signal}})
        assert described == {"signal": signal}

    @pytest.mark.parametrize(
        ("block", "text"),
        [
            (None, "is not a map"),
            ("shot", "is not a map"),
            ({}, "states no signal"),
            ({"signal": "fire"}, "unknown signal 'fire'"),
            ({"signal": "shot", "gain": 2}, "carries unknown keys gain"),
            ({"signal": "arm"}, "unknown signal 'arm'"),
        ],
        ids=lambda value: str(value)[:30],
    )
    def test_refused(self, block: Any, text: str) -> None:
        with pytest.raises(ValueError, match="INJ:SHOT") as caught:
            engine.describe_input({"address": "INJ:SHOT", "engine": block})
        assert text in str(caught.value)


class TestInputSet:
    def _inputs(self, *signals: str) -> list[dict[str, Any]]:
        return [
            {"address": f"P:{index}", "engine": {"signal": signal}}
            for index, signal in enumerate(signals)
        ]

    def test_complete_set(self) -> None:
        found = turn.input_signals(self._inputs("charge", "shot", "stored_current"))
        assert found == {"charge": "P:0", "shot": "P:1", "stored_current": "P:2"}

    def test_no_inputs_is_allowed(self) -> None:
        assert turn.input_signals([]) == {}

    def test_shot_and_charge_suffice(self) -> None:
        assert set(turn.input_signals(self._inputs("shot", "charge"))) == {"shot", "charge"}

    @pytest.mark.parametrize(
        ("signals", "text"),
        [
            (("shot", "charge", "shot"), "signal shot is declared twice: P:0, P:2"),
            (("shot",), "lack charge"),
            (("stored_current",), "lack charge, shot"),
        ],
    )
    def test_refused(self, signals: tuple[str, ...], text: str) -> None:
        with pytest.raises(ValueError) as caught:
            turn.input_signals(self._inputs(*signals))
        assert text in str(caught.value)


# --- Start values ---------------------------------------------------------------------


def _turn_wiring() -> list[dict[str, Any]]:
    return [
        _record("arm", "B1:ARM", element="BPM1", write=True),
        _record("armed", "B1:ARMED", element="BPM1"),
        _record("turn_x", "B1:TBT:X", element="BPM1"),
        _record("turn_y", "B1:TBT:Y", element="BPM1"),
        _record("turn_sum", "B1:TBT:S", element="BPM1"),
        _record("turns_tracked", "SR:TURNS"),
        _record("rf_switch", "SR:RF", write=True),
        _record("pilot_tone", "SR:TONE", write=True),
        _record("stored", "SR:BUSY", write=True),
    ]


ARRAYS = ("B1:TBT:X", "B1:TBT:Y", "B1:TBT:S")


def _types() -> dict[str, str]:
    return dict.fromkeys(ARRAYS, "waveform")


def _shapes(length: int = SAMPLES) -> dict[str, list[int]]:
    return {address: [length] for address in ARRAYS}


class TestStartValues:
    def test_an_offset_starts_at_zero_and_a_mismatch_at_the_blocks(self, deck: Path) -> None:
        records = [
            _record("offset_x", "SR:INJ:DX", write=True),
            _record("offset_delta", "SR:INJ:DE", write=True),
            _record("mismatch_x", "SR:INJ:MX", write=True),
            _record("mismatch_y", "SR:INJ:MY", write=True),
        ]
        values = engine.start_values(
            deck,
            records,
            _settings(launch={"x": 1e-3}, mismatch={"y": 1.5}),
            readbacks={},
            value_types={},
            shapes={},
        )
        assert values == {
            "SR:INJ:DE": 0.0,
            "SR:INJ:DX": 0.0,
            "SR:INJ:MX": 1.0,
            "SR:INJ:MY": 1.5,
        }

    def test_a_stated_record_length_is_the_arrays_shape(self, deck: Path) -> None:
        values = engine.start_values(
            deck,
            _turn_wiring(),
            _settings(samples=SAMPLES + 15),
            value_types=_types(),
            shapes=_shapes(SAMPLES + 15),
        )
        assert all(len(values[address]) == SAMPLES + 15 for address in ARRAYS)
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck,
                _turn_wiring(),
                _settings(samples=SAMPLES + 15),
                value_types=_types(),
                shapes=_shapes(),
            )
        assert f"declare the channel's shape as [{SAMPLES + 15}]" in caught.value.remedy

    @pytest.mark.parametrize("samples", [SAMPLES - 1, 0, 2.5, "long", True])
    def test_a_record_shorter_than_its_tracked_turns_is_refused(
        self, deck: Path, samples: Any
    ) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck,
                _turn_wiring(),
                _settings(samples=samples),
                value_types=_types(),
                shapes=_shapes(),
            )
        assert f"turn_by_turn.samples is {samples!r}" in caught.value.detail
        assert f"a whole number >= {SAMPLES}" in caught.value.remedy

    def test_every_record_has_a_start_value(self, deck: Path) -> None:
        orbit = {
            "id": "SR/B1:X",
            "reads": [{"address": "B1:X"}],
            "element": "BPM1",
            "engine": {"axis": "x"},
        }
        values = engine.start_values(
            deck,
            [*_turn_wiring(), orbit],
            _settings(),
            readbacks={"B1:X": None},
            value_types=_types(),
            shapes=_shapes(),
        )
        assert list(values) == sorted(values)
        for address in ARRAYS:
            assert values[address] == [0.0] * SAMPLES
        assert values["B1:ARM"] == 0.0
        assert values["B1:ARMED"] == 0.0
        assert values["SR:TURNS"] == 0.0
        assert values["SR:RF"] == 1.0
        assert values["SR:TONE"] == 0.0
        assert values["SR:BUSY"] == 0.0
        assert values["B1:X"] == 0.0

    def test_every_scalar_starts_as_a_float(self, deck: Path) -> None:
        values = engine.start_values(
            deck, _turn_wiring(), _settings(), value_types=_types(), shapes=_shapes()
        )
        scalars = [value for address, value in values.items() if address not in ARRAYS]
        assert len(scalars) == 6
        assert {type(value) for value in scalars} == {float}

    def test_default_length(self, deck: Path) -> None:
        settings = {"pyat": {turn.BLOCK_KEY: {"injection_element": "INJ"}}}
        length = turn.DEFAULT_TRIGGER_SAMPLE + turn.DEFAULT_TURNS
        values = engine.start_values(
            deck,
            [_record("turn_x", "B1:TBT:X", element="BPM1")],
            settings,
            value_types={"B1:TBT:X": "waveform"},
            shapes={"B1:TBT:X": [length]},
        )
        assert values == {"B1:TBT:X": [0.0] * length}

    @pytest.mark.parametrize("shape", [[SAMPLES - 1], [SAMPLES, 1], []])
    def test_declared_length_must_match(self, deck: Path, shape: list[int]) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck,
                _turn_wiring(),
                _settings(),
                value_types=_types(),
                shapes={**_shapes(), "B1:TBT:Y": shape},
            )
        assert caught.value.kind == "engine-invalid"
        assert caught.value.record_id == "SR/B1:TBT:Y"
        assert caught.value.record_kind == "wiring"
        assert f"shape {shape}" in caught.value.detail
        assert f"[{SAMPLES}]" in caught.value.remedy

    def test_array_must_be_a_waveform(self, deck: Path) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck,
                [_record("turn_sum", "B1:TBT:S", element="BPM1")],
                _settings(),
            )
        assert caught.value.record_id == "SR/B1:TBT:S"
        assert "B1:TBT:S is float; a turn array is a waveform" in caught.value.detail

    @pytest.mark.parametrize(
        ("signal", "write", "value_type", "drives"),
        [
            ("armed", False, "waveform", "float and int"),
            ("armed", False, "bool", "float and int"),
            ("turns_tracked", False, "bool", "float and int"),
            ("shot_status", False, "enum", "float and int"),
            ("record_count", False, "string", "float and int"),
            ("arm", True, "int", "float and bool"),
            ("arm", True, "enum", "float and bool"),
            ("arm", True, "string", "float and bool"),
            ("rf_switch", True, "bool", "float"),
            ("pilot_tone", True, "int", "float"),
            ("stored", True, "int", "float"),
            ("offset_x", True, "int", "float"),
            ("element_charge", False, "int", "float"),
        ],
    )
    def test_a_scalar_takes_the_types_of_its_signal_alone(
        self, deck: Path, signal: str, write: bool, value_type: str, drives: str
    ) -> None:
        monitor = {"element": "BPM1"} if signal in {*turn.MONITOR_SIGNALS, "element_charge"} else {}
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck,
                [_record(signal, "T:VALUE", write=write, **monitor)],
                _settings(),
                value_types={"T:VALUE": value_type},
            )
        assert caught.value.record_id == "SR/T:VALUE"
        assert f"T:VALUE is {value_type}; signal {signal} drives {drives} channels only" in (
            caught.value.detail
        )

    def test_a_channel_that_is_no_float_starts_at_a_whole_number(self, deck: Path) -> None:
        word = {**_record("armed_word", "B1:WORD", element="BPM1"), "engine": WORD}
        records = [
            _record("arm", "B1:ARM", element="BPM1", write=True),
            _record("armed", "B1:ARMED", element="BPM1"),
            word,
            _record("shot_status", "SR:STATUS"),
        ]
        types = {"B1:ARM": "bool", "B1:ARMED": "int", "B1:WORD": "int", "SR:STATUS": "int"}
        values = engine.start_values(deck, records, _settings(), value_types=types)
        assert values == {"B1:ARM": 0, "B1:ARMED": 0, "B1:WORD": 3, "SR:STATUS": 0}
        assert {type(value) for value in values.values()} == {int}
        (value,) = engine.start_values(deck, [word], _settings()).values()
        assert (type(value), value) == (float, 3.0)

    @pytest.mark.parametrize("index", range(9))
    def test_refused_on_a_ring_without_the_block(self, deck: Path, index: int) -> None:
        record = _turn_wiring()[index]
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck, [record], {"pyat": {}}, value_types=_types(), shapes=_shapes()
            )
        assert caught.value.kind == "engine-invalid"
        assert caught.value.record_id == record["id"]
        assert caught.value.record_kind == "wiring"
        assert f"settings state no pyat.{turn.BLOCK_KEY}" in caught.value.detail

    @pytest.mark.parametrize(("element", "count"), [("NOPE", 0), ("D", 2)])
    def test_monitor_element_held_once(self, deck: Path, element: str, count: int) -> None:
        with pytest.raises(engine.ElementStop) as caught:
            engine.start_values(deck, [_record("armed", "X:ARMED", element=element)], _settings())
        assert caught.value.record_id == "SR/X:ARMED"
        assert caught.value.count == count

    def test_element_must_be_a_monitor(self, deck: Path) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck, [_record("arm", "Q:ARM", element="Q", write=True)], _settings()
            )
        assert caught.value.record_id == "SR/Q:ARM"
        assert "element Q is not a monitor" in caught.value.detail

    def test_stored_may_name_any_element(self, deck: Path) -> None:
        values = engine.start_values(
            deck, [_record("stored", "Q:MODE", element="Q", write=True)], _settings()
        )
        assert values == {"Q:MODE": 0.0}

    def test_a_charge_may_name_any_element_the_deck_holds_once(self, deck: Path) -> None:
        record = _record("element_charge", "T:CHARGE", element="Q")
        assert engine.start_values(deck, [record], _settings()) == {"T:CHARGE": 0.0}
        for element, count in (("NOPE", 0), ("D", 2)):
            record = _record("element_charge", "T:CHARGE", element=element)
            with pytest.raises(engine.ElementStop) as caught:
                engine.start_values(deck, [record], _settings())
            assert caught.value.count == count

    def test_a_pulsed_kick_starts_at_zero(self, deck: Path) -> None:
        values = engine.start_values(deck, [_kick("K:KICK", plane="x")], _settings())
        assert values == {"K:KICK": 0.0}

    def test_a_pulsed_kick_starts_at_its_stated_start(self, deck: Path) -> None:
        # In the record's own unit: the scale makes it the kick, not the start value.
        record = _kick("K:KICK", plane="x", scale=2.5e-4, start=4.9)
        assert engine.start_values(deck, [record], _settings()) == {"K:KICK": 4.9}

    @pytest.mark.parametrize(("element", "count"), [("NOPE", 0), ("D", 2)])
    def test_a_pulsed_kicks_element_is_held_once(
        self, deck: Path, element: str, count: int
    ) -> None:
        with pytest.raises(engine.ElementStop) as caught:
            engine.start_values(deck, [_kick("K:KICK", element=element, plane="x")], _settings())
        assert caught.value.count == count

    def test_a_pulsed_kicks_element_must_apply_a_kick_angle(self, deck: Path) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(deck, [_kick("K:KICK", element="INJ", plane="x")], _settings())
        assert caught.value.record_id == "SR/K:KICK"
        assert "element INJ applies no kick angle" in caught.value.detail

    def test_block_refusal_reaches_start_values(self, deck: Path) -> None:
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(
                deck,
                [_record("armed", "B1:ARMED", element="BPM1")],
                _settings(turns=0),
            )
        assert ".turns is 0" in caught.value.detail

    def test_todays_ring_is_unchanged(self, deck: Path) -> None:
        orbit = {
            "id": "SR/B1:X",
            "reads": [{"address": "B1:X"}],
            "element": "BPM1",
            "engine": {"axis": "x"},
        }
        assert engine.start_values(deck, [orbit], {}, readbacks={"B1:X": None}) == {"B1:X": 0.0}
