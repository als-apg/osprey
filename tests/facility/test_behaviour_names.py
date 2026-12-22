"""How a channel is simulated apart from any model is its *behaviour*, never a seed.

"Seed" has one meaning: to fill a store. The build's error kinds, the schema
class, the simulator view's record types and the view's reader all say
behaviour; the old names are gone, not aliased.
"""

from __future__ import annotations

import importlib

import pytest

from osprey_facility.errors import KINDS


def test_the_error_kinds_say_behaviour() -> None:
    assert {"behaviour-invalid", "behaviour-missing"} <= set(KINDS)
    assert not {kind for kind in KINDS if kind.startswith("seed-")}


def test_the_schema_class_is_behaviour() -> None:
    core = importlib.import_module("osprey_facility.schema._generated.core")
    assert hasattr(core, "Behaviour")
    assert not hasattr(core, "Seed")


@pytest.mark.parametrize(
    ("new", "old"),
    [("BehaviourRecord", "SeedRecord"), ("BehavioursDocument", "SeedsDocument")],
)
def test_the_view_records_say_behaviour(new: str, old: str) -> None:
    records = importlib.import_module("osprey_connectors.simulation.records")
    assert new in records.__all__
    assert not hasattr(records, old)


def test_the_view_reads_a_channels_behaviour() -> None:
    from osprey_connectors.simulation.view import SimulatorView

    assert callable(getattr(SimulatorView, "behaviour", None))
    assert not hasattr(SimulatorView, "seed")


def test_the_waveform_file_module_says_behaviour() -> None:
    assert importlib.util.find_spec("osprey_facility.behaviour_files") is not None
    assert importlib.util.find_spec("osprey_facility.seed_files") is None
