"""Loading a pyAT deck, naming its elements, and the stops a deck raises.

These run without dt4acc-lib: the deck is pyAT's alone.
"""

from __future__ import annotations

import os
from pathlib import Path

import at
import pytest

from osprey_dt4acc import deck
from osprey_dt4acc_tests._harness.ring import (
    MONITORS,
    QUADRUPOLES,
    REPEATED_NAME,
    RF_CAVITY,
    element_uuid,
    ring_variant,
    save_deck,
    synthetic_ring,
)
from osprey_facility.errors import FacilityBuildError


@pytest.fixture
def ring_deck(tmp_path: Path) -> Path:
    return save_deck(synthetic_ring(), tmp_path / "ring.json")


@pytest.fixture
def load_count(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path ``at.load_lattice`` is called with while the test runs."""
    calls: list[str] = []
    original = at.load_lattice

    def counting(path, *args, **kwargs):
        calls.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(at, "load_lattice", counting)
    return calls


# --- loading and the cache --------------------------------------------------


def test_repeated_calls_load_the_deck_once(ring_deck: Path, load_count: list[str]) -> None:
    deck.locate(ring_deck, QUADRUPOLES[0])
    deck.element_index(ring_deck, MONITORS[0])
    deck.deck_length(ring_deck)
    deck.load_deck(ring_deck)
    deck.locate(str(ring_deck), QUADRUPOLES[1])

    assert len(load_count) == 1


def test_a_changed_file_is_loaded_again(ring_deck: Path, load_count: list[str]) -> None:
    before = deck.load_deck(ring_deck)
    stat = ring_deck.stat()
    save_deck(ring_variant("uuid"), ring_deck)
    os.utime(ring_deck, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    after = deck.load_deck(ring_deck)

    assert len(load_count) == 2
    assert after is not before
    assert deck.element_id(after.lattice[0]) == element_uuid(QUADRUPOLES[0])


def test_the_loaded_deck_is_the_saved_lattice(ring_deck: Path) -> None:
    loaded = deck.load_deck(ring_deck)
    ring = synthetic_ring()

    assert len(loaded.lattice) == len(ring)
    assert loaded.path == ring_deck.resolve()
    assert loaded.length_m == pytest.approx(ring.circumference)


def test_a_missing_deck_is_a_stop(tmp_path: Path) -> None:
    with pytest.raises(FacilityBuildError) as raised:
        deck.locate(tmp_path / "absent.json", QUADRUPOLES[0], model="ring")

    assert raised.value.kind == "engine-invalid"
    assert raised.value.record_id == "ring"
    assert "cannot be read" in raised.value.detail


def test_an_unreadable_deck_is_a_stop(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{ not json")

    with pytest.raises(FacilityBuildError) as raised:
        deck.load_deck(path)

    assert raised.value.kind == "engine-invalid"
    assert raised.value.record_id == "broken"
    assert not isinstance(raised.value, deck.ElementStop)


def test_a_deck_without_energy_is_a_stop(tmp_path: Path) -> None:
    path = save_deck(ring_variant("no_energy"), tmp_path / "flat.json")

    with pytest.raises(FacilityBuildError) as raised:
        deck.deck_length(path, model="flat-ring")

    stop = raised.value
    assert stop.kind == "engine-invalid"
    assert stop.record_id == "flat-ring"
    assert stop.record_kind == "model"
    assert "energy" in stop.detail
    assert "energy" in stop.remedy
    assert stop.sources == (str(path),)


def test_a_failed_load_is_not_cached(tmp_path: Path) -> None:
    path = save_deck(ring_variant("no_energy"), tmp_path / "ring.json")
    with pytest.raises(FacilityBuildError):
        deck.load_deck(path)

    save_deck(synthetic_ring(), path)
    os.utime(path, ns=(0, 2_000_000_000))

    assert deck.deck_length(path) > 0


# --- element ids ------------------------------------------------------------


def test_an_element_is_named_by_its_family_name_without_a_uuid() -> None:
    ring = synthetic_ring()

    assert deck.element_id(ring[0]) == QUADRUPOLES[0]


def test_an_element_with_a_uuid_is_named_by_it(tmp_path: Path) -> None:
    path = save_deck(ring_variant("uuid"), tmp_path / "uuid.json")
    quad = element_uuid(QUADRUPOLES[0])

    assert deck.element_index(path, quad) == 0
    with pytest.raises(deck.ElementStop) as raised:
        deck.element_index(path, QUADRUPOLES[0])
    assert raised.value.count == 0


def test_element_ids_follow_ring_order(ring_deck: Path) -> None:
    loaded = deck.load_deck(ring_deck)

    assert loaded.ids[0] == QUADRUPOLES[0]
    assert len(loaded.ids) == len(loaded.lattice)
    assert loaded.ids[-1] == RF_CAVITY


# --- locate, element_index, deck_length -------------------------------------


def test_locate_gives_entrance_and_length(ring_deck: Path) -> None:
    ring = synthetic_ring()
    index = ring.get_uint32_index(QUADRUPOLES[1])[0]

    entrance, length = deck.locate(ring_deck, QUADRUPOLES[1])

    assert entrance == pytest.approx(float(ring.get_s_pos(index)[0]))
    assert length == pytest.approx(0.25)
    assert isinstance(entrance, float)
    assert isinstance(length, float)


def test_element_index_tells_co_located_elements_apart(ring_deck: Path) -> None:
    corrector = deck.element_index(ring_deck, "HCM_01")
    monitor = deck.element_index(ring_deck, MONITORS[0])

    assert deck.locate(ring_deck, "HCM_01")[0] == deck.locate(ring_deck, MONITORS[0])[0]
    assert monitor == corrector + 1


def test_deck_length_is_the_circumference(ring_deck: Path) -> None:
    assert deck.deck_length(ring_deck) == pytest.approx(synthetic_ring().circumference)


# --- element stops ----------------------------------------------------------


def test_an_unknown_element_is_a_stop(ring_deck: Path) -> None:
    with pytest.raises(deck.ElementStop) as raised:
        deck.locate(ring_deck, "QX_99", model="ring")

    stop = raised.value
    assert isinstance(stop, FacilityBuildError)
    assert stop.kind == "engine-invalid"
    assert stop.element == "QX_99"
    assert stop.count == 0
    assert stop.record_id == "ring"
    assert "QX_99 is not in the deck" in stop.detail


def test_a_repeated_element_id_is_a_stop_with_its_count(tmp_path: Path) -> None:
    path = save_deck(ring_variant("repeated_name"), tmp_path / "twice.json")

    with pytest.raises(deck.ElementStop) as raised:
        deck.element_index(path, REPEATED_NAME)

    stop = raised.value
    assert stop.kind == "engine-invalid"
    assert stop.element == REPEATED_NAME
    assert stop.count == 2
    assert stop.record_id == "twice"
    assert "2 times" in stop.detail
    assert stop.sources == (str(path),)


def test_the_stop_names_the_wiring_record_when_given(tmp_path: Path) -> None:
    path = save_deck(ring_variant("repeated_name"), tmp_path / "twice.json")
    loaded = deck.load_deck(path)

    with pytest.raises(deck.ElementStop) as raised:
        loaded.index(REPEATED_NAME, record_id="qf-01-strength", record_kind="wiring")

    assert raised.value.record_id == "qf-01-strength"
    assert raised.value.record_kind == "wiring"
    assert raised.value.count == 2


def test_unique_elements_still_locate_in_a_deck_with_a_repeat(tmp_path: Path) -> None:
    path = save_deck(ring_variant("repeated_name"), tmp_path / "twice.json")

    assert (
        deck.element_index(path, QUADRUPOLES[3])
        == synthetic_ring().get_uint32_index(QUADRUPOLES[3])[0]
    )


# --- is_6d ------------------------------------------------------------------


def test_is_6d_tells_the_base_ring_from_the_4d_one(tmp_path: Path) -> None:
    six = deck.load_deck(save_deck(synthetic_ring(), tmp_path / "six.json"))
    four = deck.load_deck(save_deck(ring_variant("4d"), tmp_path / "four.json"))

    assert deck.is_6d(six.lattice) is True
    assert deck.is_6d(four.lattice) is False


# --- the cached record ---------------------------------------------------------


def test_loaded_deck_is_frozen(ring_deck: Path) -> None:
    loaded = deck.load_deck(ring_deck)

    with pytest.raises(AttributeError):
        loaded.length_m = 1.0  # type: ignore[misc]
