"""The synthetic ring every engine test and the fixture machine are built on.

These run on the locked pyAT: the base ring must have a closed orbit, non-zero
dispersion at its monitors and stable tunes, and each variant must differ from
it in exactly the way its name says.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import at
import numpy as np
import pytest

from osprey_dt4acc_tests._harness.ring import (
    ENERGY_EV,
    HORIZONTAL_CORRECTORS,
    MONITORS,
    QUADRUPOLES,
    REPEATED_NAME,
    RF_CAVITY,
    SEXTUPOLES,
    VERTICAL_CORRECTORS,
    element_uuid,
    ring_variant,
    save_deck,
    synthetic_ring,
)


def _names(ring: at.Lattice) -> list[str]:
    return [element.FamName for element in ring]


def _monitor_refs(ring: at.Lattice) -> np.ndarray:
    return np.asarray(ring.get_uint32_index(at.Monitor))


# -- base ring ---------------------------------------------------------------


def test_base_ring_states_energy_and_is_6d():
    ring = synthetic_ring()
    assert ring.energy == ENERGY_EV
    assert ring.is_6d
    cavities = ring.get_uint32_index(at.RFCavity)
    assert len(cavities) == 1
    cavity = ring[cavities[0]]
    assert cavity.FamName == RF_CAVITY
    assert cavity.PassMethod != "IdentityPass"
    assert cavity.Voltage > 0


def test_base_ring_names_are_unique():
    names = _names(synthetic_ring())
    assert len(names) == len(set(names))


def test_base_ring_holds_every_element_kind_by_name():
    ring = synthetic_ring()
    by_name = {element.FamName: element for element in ring}
    expected = [
        (QUADRUPOLES, at.Quadrupole),
        (SEXTUPOLES, at.Sextupole),
        (HORIZONTAL_CORRECTORS, at.Corrector),
        (VERTICAL_CORRECTORS, at.Corrector),
        (MONITORS, at.Monitor),
    ]
    for names, kind in expected:
        assert names
        for name in names:
            assert isinstance(by_name[name], kind), name
    assert len(ring.get_uint32_index(at.Dipole)) == 2 * len(MONITORS)


def test_dipoles_close_the_ring():
    ring = synthetic_ring()
    total = sum(ring[i].BendingAngle for i in ring.get_uint32_index(at.Dipole))
    assert total == pytest.approx(2.0 * np.pi)


def test_base_ring_has_a_closed_orbit():
    ring = synthetic_ring()
    orbit0, orbit = at.find_orbit6(ring, refpts=_monitor_refs(ring))
    assert np.all(np.isfinite(orbit0))
    assert np.all(np.isfinite(orbit))
    # The orbit closes: one turn maps it onto itself.
    after_turn = ring.track(orbit0.copy().reshape(6, 1), nturns=1)[0]
    np.testing.assert_allclose(after_turn[:, 0, 0, 0], orbit0, atol=1e-9)


def test_base_ring_has_dispersion_at_every_monitor():
    ring = synthetic_ring()
    _, _, at_monitors = at.get_optics(ring, refpts=_monitor_refs(ring))
    eta_x = at_monitors.dispersion[:, 0]
    assert len(eta_x) == len(MONITORS)
    assert np.all(np.abs(eta_x) > 0.1)


def test_base_ring_is_stable():
    tunes = synthetic_ring().get_tune()
    assert np.all(np.isfinite(tunes))
    assert np.all((tunes[:2] > 0.0) & (tunes[:2] < 1.0))


def test_each_call_builds_a_fresh_ring():
    first = synthetic_ring()
    second = synthetic_ring()
    first[first.get_uint32_index(QUADRUPOLES[0])[0]].K = 0.0
    assert second[second.get_uint32_index(QUADRUPOLES[0])[0]].K != 0.0


def test_corrector_kick_moves_the_orbit_at_the_monitors():
    ring = synthetic_ring()
    refs = _monitor_refs(ring)
    _, before = at.find_orbit6(ring, refpts=refs)
    ring[ring.get_uint32_index(HORIZONTAL_CORRECTORS[0])[0]].KickAngle = [1e-4, 0.0]
    _, after = at.find_orbit6(ring, refpts=refs)
    assert np.max(np.abs(after[:, 0] - before[:, 0])) > 1e-6


# -- variants ----------------------------------------------------------------


def test_4d_variant_has_a_passive_cavity():
    ring = ring_variant("4d")
    assert not ring.is_6d
    assert ring.energy == ENERGY_EV
    cavity = ring[ring.get_uint32_index(RF_CAVITY)[0]]
    assert cavity.PassMethod == "IdentityPass"
    orbit0, _ = at.find_orbit4(ring)
    assert np.all(np.isfinite(orbit0))


def test_no_energy_variant_states_no_energy(tmp_path: Path):
    ring = ring_variant("no_energy")
    with pytest.raises(AttributeError):
        _ = ring.energy
    assert not any(hasattr(element, "Energy") for element in ring)
    assert RF_CAVITY in _names(ring)
    deck = save_deck(ring, tmp_path / "no_energy.json")
    with pytest.raises(at.AtError, match="energy"):
        at.load_lattice(deck)


def test_repeated_name_variant_repeats_one_family_name():
    counts = Counter(_names(ring_variant("repeated_name")))
    assert counts[REPEATED_NAME] == 2
    assert [name for name, count in counts.items() if count > 1] == [REPEATED_NAME]


def test_uuid_variant_tags_every_element():
    ring = ring_variant("uuid")
    uuids = [element.UUID for element in ring]
    assert uuids == [element_uuid(element.FamName) for element in ring]
    assert len(set(uuids)) == len(uuids)
    assert len(set(_names(ring))) == len(ring)


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="unknown ring variant"):
        ring_variant("8d")  # type: ignore[arg-type]


# -- decks -------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["4d", "repeated_name", "uuid"])
def test_variant_decks_round_trip(tmp_path: Path, kind):
    ring = ring_variant(kind)
    loaded = at.load_lattice(save_deck(ring, tmp_path / f"{kind}.json"))
    assert _names(loaded) == _names(ring)
    assert loaded.energy == ENERGY_EV
    assert loaded.is_6d == ring.is_6d
    if kind == "uuid":
        assert [e.UUID for e in loaded] == [e.UUID for e in ring]


def test_base_deck_round_trips_in_6d(tmp_path: Path):
    ring = synthetic_ring()
    loaded = at.load_lattice(save_deck(ring, tmp_path / "ring.json"))
    assert loaded.is_6d
    assert loaded.energy == ENERGY_EV
    np.testing.assert_allclose(at.find_orbit6(loaded)[0], at.find_orbit6(ring)[0], atol=1e-12)


def test_deck_must_be_json(tmp_path: Path):
    with pytest.raises(ValueError, match=r"\.json"):
        save_deck(synthetic_ring(), tmp_path / "ring.mat")
