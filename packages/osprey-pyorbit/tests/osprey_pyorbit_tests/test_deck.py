"""The Open XAL deck reader: one deck s, paths, cavities, and path-scoped refusals.

The suite reads a small synthetic branching deck (``decks/branching.xdxf``):
``LINE`` splits into ``TANK`` then ``FM``, or ``BR``, both branches starting at
the same s. ``SRC`` upstream holds a long element of a type no engine models.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.deck import (
    BEND,
    BPM,
    DTL_TANK,
    FIELD_MAP,
    HCORRECTOR,
    MARKER,
    OPAQUE,
    QUADRUPOLE,
    RF_GAP,
    VCORRECTOR,
    ElementStop,
    read_deck,
)

DECK = Path(__file__).parent / "decks" / "branching.xdxf"


@pytest.fixture(scope="module")
def deck():
    return read_deck(DECK)


def _ids(elements):
    return [element.id for element in elements]


# --- sequences, combos, paths ------------------------------------------------


def test_paths_lists_sequences_then_combo_sequences_in_deck_order(deck):
    assert deck.paths() == (
        "SRC",
        "LINE",
        "TANK",
        "FM",
        "BR",
        "UPSTREAM",
        "MAIN",
        "SIDE",
        "BROKEN",
    )


def test_sequences_carry_their_deck_s_start_and_length(deck):
    line = deck.sequences["LINE"]
    assert line.s == pytest.approx(1.0)
    assert line.length == pytest.approx(2.0)
    assert line.end == pytest.approx(3.0)
    assert deck.combos["MAIN"].sequences == ("LINE", "TANK", "FM")


def test_element_s_is_the_centre_in_deck_s_with_nested_offsets_added(deck):
    elements = {element.id: element for element in deck.sequences["LINE"].elements}
    # The node's own ``s`` attribute is not the deck s: sequence pos + node pos is.
    assert elements["Q1"].s == pytest.approx(1.3)
    assert elements["Q1"].length == pytest.approx(0.1)
    assert elements["Q1"].s_entrance == pytest.approx(1.25)
    assert elements["BUN:G"].s == pytest.approx(1.8)
    tank = {element.id: element for element in deck.sequences["TANK"].elements}
    assert tank["TQ1"].s == pytest.approx(3.15)
    assert tank["TG1"].s == pytest.approx(3.3)
    assert tank["TG2"].s == pytest.approx(3.6)
    fm = {element.id: element for element in deck.sequences["FM"].elements}
    assert fm["K1:F"].s == pytest.approx(4.5)


def test_elements_are_ordered_by_deck_s_and_keep_deck_order_on_ties(deck):
    assert _ids(deck.sequences["LINE"].elements) == [
        "Q1",
        "C1H",
        "C1V",
        "B1",
        "BUN:G",
        "PM1",
        "M1",
    ]
    assert _ids(deck.sequences["TANK"].elements) == ["TQ1", "TG1", "TG2", "SPLIT"]


def test_element_kinds_and_parameters(deck):
    elements = {element.id: element for element in deck.sequences["LINE"].elements}
    q1 = elements["Q1"]
    assert q1.kind == QUADRUPOLE
    assert q1.deck_type == "Q"
    assert q1.field == pytest.approx(-10.5)
    assert q1.aperture == (pytest.approx(0.02), pytest.approx(0.018))
    assert q1.sequence == "LINE"
    assert q1.parameters["magnet"]["polarity"] == "1.0"
    assert elements["PM1"].kind == QUADRUPOLE
    assert elements["PM1"].deck_type == "PQ"
    assert elements["PM1"].aperture is None
    assert elements["B1"].kind == BPM
    assert elements["B1"].frequency == pytest.approx(3.5e8)
    assert elements["BUN:G"].kind == RF_GAP
    assert elements["BUN:G"].cavity == "BUN"
    assert elements["M1"].kind == MARKER
    bend = deck.sequences["BR"].elements[0]
    assert bend.kind == BEND
    assert bend.parameters["magnet"]["bendAngle"] == "-4.0"
    assert deck.sequences["FM"].elements[0].kind == FIELD_MAP
    assert deck.sequences["FM"].elements[0].cavity == "K1"


def test_correctors_are_thin_at_their_centre_even_inside_a_quadrupole(deck):
    elements = {element.id: element for element in deck.sequences["LINE"].elements}
    h, v = elements["C1H"], elements["C1V"]
    assert (h.kind, v.kind) == (HCORRECTOR, VCORRECTOR)
    assert h.length == 0.0
    assert v.length == 0.0
    assert h.s == pytest.approx(elements["Q1"].s)
    assert h.field == pytest.approx(0.001)
    assert v.field == pytest.approx(-0.002)


def test_unmodelled_types_off_the_path_are_parsed_as_opaque(deck):
    src = {element.id: element for element in deck.sequences["SRC"].elements}
    assert src["SOL"].kind == OPAQUE
    assert src["SOL"].deck_type == "SOL"
    assert src["SOL"].length == pytest.approx(0.4)
    assert src["CUR"].kind == OPAQUE


# --- cavities ----------------------------------------------------------------


def test_thin_gap_cavity(deck):
    bun = deck.cavities["BUN"]
    assert bun.kind == RF_GAP
    assert bun.sequence == "LINE"
    assert bun.s == pytest.approx(1.8)
    assert bun.frequency == pytest.approx(350.0)
    assert bun.amp == pytest.approx(0.1)
    assert bun.phase == pytest.approx(-90.0)
    assert bun.amp_factor == pytest.approx(1.0)
    assert bun.field_map_file is None
    (gap,) = bun.gaps
    assert gap.id == "BUN:G"
    assert gap.s == pytest.approx(1.8)
    assert gap.length == pytest.approx(0.05)
    assert gap.ttf_coeffs == ()


def test_dtl_tank_cavity_with_gap_factors_and_ttf_coefficients(deck):
    tank = deck.cavities["T1"]
    assert tank.kind == DTL_TANK
    assert tank.s == pytest.approx(3.1)
    assert tank.length == pytest.approx(0.8)
    assert tank.amp == pytest.approx(2.5)
    assert tank.phase == pytest.approx(-35.0)
    assert [gap.id for gap in tank.gaps] == ["TG1", "TG2"]
    first, second = tank.gaps
    assert first.ttf_coeffs == pytest.approx((0.1, 0.2, -0.3, -0.4))
    assert first.length == pytest.approx(0.03)
    assert second.amp_factor == pytest.approx(0.98)
    assert second.phase_factor == pytest.approx(180.0)


def test_field_map_cavity(deck):
    cavity = deck.cavities["K1"]
    assert cavity.kind == FIELD_MAP
    assert cavity.frequency == pytest.approx(700.0)
    assert cavity.gaps == ()
    assert cavity.field_map_file == "maps/cavity_a"


def test_cavities_on_a_path_are_only_those_the_path_crosses(deck):
    assert [cavity.id for cavity in deck.cavities_on("MAIN")] == ["BUN", "T1", "K1"]
    assert [cavity.id for cavity in deck.cavities_on("SIDE")] == ["BUN"]


# --- resolve_path ------------------------------------------------------------


def test_resolve_a_combo_sequence(deck):
    elements = deck.resolve_path("MAIN")
    assert _ids(elements)[0] == "Q1"
    assert _ids(elements)[-1] == "K1:F"
    assert "SPLIT" in _ids(elements)
    s = [element.s for element in elements]
    assert s == sorted(s)


def test_branches_share_the_start_s_and_resolve_to_their_own_elements(deck):
    main = deck.resolve_path("MAIN")
    side = deck.resolve_path("SIDE")
    assert main[0].s == side[0].s
    assert "BEND" in _ids(side)
    assert "BEND" not in _ids(main)
    assert "TG1" not in _ids(side)
    assert deck.path_span("MAIN") == pytest.approx((1.0, 5.0))
    assert deck.path_span("SIDE") == pytest.approx((1.0, 4.0))


def test_resolve_a_contiguous_sequence_list(deck):
    assert deck.resolve_path(["LINE", "TANK"]) == (
        deck.sequences["LINE"].elements + deck.sequences["TANK"].elements
    )
    assert deck.resolve_path(("LINE",)) == deck.sequences["LINE"].elements


def test_resolve_a_single_sequence_id(deck):
    assert deck.resolve_path("BR") == deck.sequences["BR"].elements


def test_a_non_contiguous_list_is_refused_naming_it_and_the_available_paths(deck):
    with pytest.raises(FacilityBuildError) as caught:
        deck.resolve_path(["LINE", "FM"])
    error = caught.value
    assert error.kind == "engine-invalid"
    assert error.record_kind == "path"
    assert "LINE" in error.record_id and "FM" in error.record_id
    assert "contiguous" in error.detail
    assert "MAIN" in error.detail and "SIDE" in error.detail
    assert error.sources == (str(DECK),)


def test_an_unknown_path_is_refused_listing_the_available_paths(deck):
    with pytest.raises(FacilityBuildError) as caught:
        deck.resolve_path("ELSEWHERE")
    error = caught.value
    assert error.record_id == "ELSEWHERE"
    assert error.kind == "engine-invalid"
    for name in deck.paths():
        assert name in error.detail
    with pytest.raises(FacilityBuildError):
        deck.resolve_path(["LINE", "ELSEWHERE"])
    with pytest.raises(FacilityBuildError):
        deck.resolve_path([])


def test_a_combo_naming_a_missing_sequence_is_refused(deck):
    with pytest.raises(FacilityBuildError) as caught:
        deck.resolve_path("BROKEN")
    assert "NOPE" in caught.value.detail


def test_a_long_unmodelled_element_on_the_path_is_refused_naming_it(deck):
    with pytest.raises(ElementStop) as caught:
        deck.resolve_path("UPSTREAM")
    error = caught.value
    assert isinstance(error, FacilityBuildError)
    assert error.element == "SOL"
    assert error.kind == "engine-invalid"
    assert "SOL" in error.detail


def test_a_zero_length_unmodelled_element_on_the_path_is_kept_not_refused(tmp_path):
    path = tmp_path / "zero.xdxf"
    path.write_text(
        '<xdxf><sequence id="A" len="1.0" pos="0.0">'
        '<node id="MON" len="0.0" pos="0.5" type="CUR" />'
        "</sequence></xdxf>",
        encoding="utf-8",
    )
    (element,) = read_deck(path).resolve_path("A")
    assert element.kind == OPAQUE
    assert element.id == "MON"


def test_cavities_on_is_refused_like_resolve_path(deck):
    with pytest.raises(FacilityBuildError) as caught:
        deck.cavities_on("ELSEWHERE")
    assert caught.value.record_id == "ELSEWHERE"


# --- reading -----------------------------------------------------------------


def test_read_deck_accepts_a_string_and_returns_the_cached_deck(deck):
    assert read_deck(str(DECK)) is deck
    assert deck.path == DECK.resolve()


def test_a_deck_that_is_not_xml_is_refused(tmp_path):
    path = tmp_path / "broken.xdxf"
    path.write_text("<xdxf><sequence", encoding="utf-8")
    with pytest.raises(FacilityBuildError) as caught:
        read_deck(path)
    assert caught.value.sources == (str(path.resolve()),)


def test_a_missing_deck_file_is_refused(tmp_path):
    with pytest.raises(FacilityBuildError) as caught:
        read_deck(tmp_path / "absent.xdxf")
    assert "the deck cannot be read" in caught.value.detail


def test_a_malformed_number_is_refused_naming_the_element(tmp_path):
    path = tmp_path / "bad.xdxf"
    path.write_text(
        '<xdxf><sequence id="A" len="1.0" pos="0.0">'
        '<node id="QX" len="oops" pos="0.5" type="Q" />'
        "</sequence></xdxf>",
        encoding="utf-8",
    )
    with pytest.raises(FacilityBuildError) as caught:
        read_deck(path)
    assert caught.value.record_id == "QX"


def test_the_deck_is_frozen(deck):
    with pytest.raises(AttributeError):
        deck.sequences["LINE"].elements[0].s = 0.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        deck.sequences["NEW"] = deck.sequences["LINE"]  # type: ignore[index]
