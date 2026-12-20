"""A screen in an injection chain: it blocks the stage behind it and shows the beam.

One bool channel states where a screen is. The chain's ``inputs`` name it as
what blocks the last stage, and a camera's ``frame`` names it as what shows
the spot, whose intensity is the charge the chain delivered to the stage
before. The tests build that facility from the injection fixture and hold the
composite to both: with the screen out the ring is filled and the picture is
empty, with it in the ring gets nothing and the picture shows the shot.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from osprey.facility.views.outputs import render_facility_outputs
from osprey_connectors.simulation.composite import Composite
from osprey_facility.build import build_facility
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._injection_fixture import (
    CHARGES,
    CURRENT,
    EFFICIENCIES,
    FIXTURE,
    OFFSETS,
    REQUEST,
)
from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

SCREEN = "SCREEN:in"
IMAGE = "CAM:image"
ROWS, COLUMNS = 9, 13
T0 = 1_760_000_000.0
#: Past every step of one shot, in seconds after its request.
SETTLED_S = max(OFFSETS.values()) + 0.01
#: The charge one shot delivers to the transfer stage: 1.5 through 0.8.
TRANSFER_CHARGE = 1.5 * 0.8

CHANNELS: list[dict[str, Any]] = [
    {
        "id": SCREEN,
        "role": "setpoint",
        "value_type": "bool",
        "options": ["Out", "In"],
        "simulation": {"nominal": "Out"},
    },
    *(
        {"id": address, "role": "setpoint", "simulation": {"nominal": nominal}}
        for address, nominal in (("BEAM:x", 0.0), ("BEAM:y", 0.0), ("BEAM:size", 1.0))
    ),
    {
        "id": IMAGE,
        "value_type": "waveform",
        "element_type": "uint16",
        "shape": [ROWS, COLUMNS],
        "simulation": {
            "stream": {"rate_hz": 10},
            "frame": {
                "spot": {
                    "shown_while": {SCREEN: "In"},
                    "centre": {"x": "BEAM:x", "y": "BEAM:y"},
                    "size": {"x": "BEAM:size", "y": "BEAM:size"},
                    "intensity": CHARGES[0],
                    "counts_per_unit": 1000.0,
                    "length_per_pixel": {"x": 1.0, "y": 1.0},
                }
            },
        },
    },
]


class _Clock:
    def __init__(self) -> None:
        self.t_s = T0

    def __call__(self) -> float:
        return self.t_s


class _Chain:
    """The composite on the fixture chain with a screen, moved by hand."""

    def __init__(self, root: Path, *, blocks: bool = True) -> None:
        facility = root / "facility"
        shutil.copytree(FIXTURE, facility)
        channels = facility / "records" / "channels.yaml"
        stated = yaml.safe_load(channels.read_text(encoding="utf-8"))
        channels.write_text(yaml.safe_dump(stated + CHANNELS, sort_keys=False), encoding="utf-8")
        if blocks:
            models = facility / "simulation" / "models.yaml"
            (model,) = yaml.safe_load(models.read_text(encoding="utf-8"))
            model["inputs"] = [{"address": SCREEN, "engine": {"stage": 1, "blocked_while": "In"}}]
            models.write_text(yaml.safe_dump([model], sort_keys=False), encoding="utf-8")
        document = build_facility(facility, project_name="chain", extra_checks=FRAMEWORK_CHECKS)
        render = root / "build"
        render.mkdir()
        render_facility_outputs(
            render, document, IN_PROCESS_RENDER_CONFIG, facility, omitted_reported=set()
        )
        self.clock = _Clock()
        self.composite = Composite(
            render / "data" / "simulator",
            clock=self.clock,
            evolve=True,
            streams=True,
            model_log=False,
        )

    def shot(self) -> dict[str, Any]:
        """Request one shot, let it settle and a picture be posted; what the chain reads."""
        self.clock.t_s += 2.0
        self.composite.advance()
        self.composite.write({REQUEST: 1.0})
        self.clock.t_s += SETTLED_S
        self.composite.advance()
        self.clock.t_s += 0.2
        self.composite.advance()
        return self.composite.get([*CHARGES, *EFFICIENCIES, CURRENT, IMAGE])


def test_with_the_screen_out_the_ring_is_filled_and_the_picture_is_empty(tmp_path: Path) -> None:
    read = _Chain(tmp_path).shot()

    assert read[CHARGES[0]] == pytest.approx(TRANSFER_CHARGE)
    assert read[CHARGES[1]] == pytest.approx(TRANSFER_CHARGE * 0.6)
    assert read[CURRENT] > 0
    assert not np.asarray(read[IMAGE]).any()


def test_with_the_screen_in_the_ring_gets_nothing_and_the_picture_shows_the_shot(
    tmp_path: Path,
) -> None:
    chain = _Chain(tmp_path)
    before = chain.shot()[CURRENT]

    chain.composite.write({SCREEN: "In"})
    read = chain.shot()

    assert read[CHARGES[0]] == pytest.approx(TRANSFER_CHARGE)
    assert read[CHARGES[1]] == 0.0
    assert read[EFFICIENCIES[1]] == 0.0
    assert read[CURRENT] == pytest.approx(before)
    picture = np.asarray(read[IMAGE]).reshape(ROWS, COLUMNS)
    assert np.unravel_index(int(picture.argmax()), picture.shape) == (4, 6)
    assert abs(int(picture.sum()) - 1000 * TRANSFER_CHARGE) <= 10


def test_the_screen_out_again_lets_the_charge_through(tmp_path: Path) -> None:
    chain = _Chain(tmp_path)
    chain.composite.write({SCREEN: "In"})
    chain.shot()

    chain.composite.write({SCREEN: "Out"})
    read = chain.shot()

    assert read[CHARGES[1]] == pytest.approx(TRANSFER_CHARGE * 0.6)
    assert not np.asarray(read[IMAGE]).any()


def test_a_chain_that_names_no_screen_fills_the_ring_whatever_it_reads(tmp_path: Path) -> None:
    chain = _Chain(tmp_path, blocks=False)

    chain.composite.write({SCREEN: "In"})

    assert chain.shot()[CHARGES[1]] == pytest.approx(TRANSFER_CHARGE * 0.6)
