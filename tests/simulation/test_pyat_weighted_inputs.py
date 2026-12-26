"""A setpoint's model value is the weighted sum of its inputs.

The case is a combined-function magnet whose windings share their supplies:
ESRF's SH1A-C04, as the pyAML example configuration states it. Five supply
currents feed four strengths of one element (a horizontal and a vertical kick,
a skew quadrupole and a sextupole term), each strength a curve of its own row
of a 4x5 matrix over all five currents. The supplies are the written channels;
a strength is none of them, so it is not written by its name and reads as its
sum.

The curves are the configuration's ``SHI_*_strength.csv`` with the pseudo
factor of each strength folded into the grid and the beam rigidity into the
values; all four are odd, so the half above zero is stated and mirrored.
"""

from __future__ import annotations

from typing import Any

import at
import numpy as np
import pytest
from lume.exceptions import ReadOnlyError
from lume_pyat.actions import ElementBinding
from pydantic import ValidationError

from osprey.simulation.engines.pyat_model import PyATLatticeModel
from osprey.simulation.engines.pyat_variables import (
    EV_PER_GEV,
    CalibratedSetpoint,
    InputVariable,
    KickVariable,
    StrengthVariable,
    WeightedInput,
)
from osprey_connectors.simulation.engines import Linear, Table, wired_channels

DECK_ENERGY_GEV = 6.0
BRHO = DECK_ENERGY_GEV * EV_PER_GEV / 299792458.0
ELEMENT = "SH1A-C04"
SUPPLIES = [f"srmag/ps-corr-sh1/c04-a-ch{channel}/current" for channel in (1, 2, 3, 5, 6)]

#: SHI_matrix.csv: one row per strength, one column per supply.
MATRIX = np.array(
    [
        [1.0, -0.0886, 0.0493, 0.0886, -0.0493],
        [0.0, 1.0, -1.0, 1.0, -1.0],
        [0.0, 1.0, 1.0, 1.0, 1.0],
        [-0.35, -1.31, 1.0, 1.31, -1.0],
    ]
)
#: Each strength's name, engine attribute and index, and pseudo factor, in matrix-row order.
STRENGTHS = [
    ("SH1A-C04-H", "KickAngle", 0, 1.0),
    ("SH1A-C04-V", "KickAngle", 1, -1.0),
    ("SH1A-C04-SQ", "PolynomA", 1, -1.0),
    ("SH1A-C04-S", "PolynomB", 2, -1.0),
]
NAMES = [name for name, *_ in STRENGTHS]
#: The half above zero of each curve, pseudo current to integrated field, in matrix-row order.
HALF_CURVES: list[list[tuple[float, float]]] = [
    [
        (0.3, 0.002028966667),
        (0.6, 0.004057933333),
        (0.9, 0.0060869),
        (1.2, 0.00811586),
        (1.5, 0.01014483),
        (1.8, 0.0121738),
        (2.1, 0.0141826),
        (2.4, 0.0161824),
    ],
    [
        (1.06666, 0.0012244331),
        (2.13333, 0.0024446759),
        (3.19999, 0.0036616087),
        (4.26666, 0.0048763485),
        (5.33333, 0.0060823154),
        (6.39999, 0.0072807183),
        (7.46666, 0.0084496508),
        (8.53333, 0.0095203075),
        (9.59999, 0.010499059),
    ],
    [
        (1.06666, 0.072921909),
        (2.13333, 0.14531671),
        (3.19999, 0.21716061),
        (4.26666, 0.28783524),
        (5.33333, 0.35644257),
        (6.39999, 0.41839668),
        (7.46666, 0.4659577),
        (8.53333, 0.5026322),
        (9.59999, 0.53335905),
    ],
    [
        (1.0, 2.996889577),
        (2.0, 5.993779154),
        (3.0, 8.990668),
        (4.0, 11.987558),
        (5.0, 14.98444789),
        (6.0, 17.98133746),
        (7.0, 20.97822704),
        (8.0, 23.6602),
        (9.0, 25.8065),
        (10.0, 27.5725),
    ],
]
#: The relative band the engine's arithmetic is held to.
BAND = 1e-12


def _curve(row: int) -> Table:
    """One strength's curve: the weighted supply current to the element's value."""
    factor = STRENGTHS[row][3]
    half = HALF_CURVES[row]
    points = [(-x, -y) for x, y in reversed(half)] + [(0.0, 0.0)] + half
    folded = sorted((x * factor, y / BRHO) for x, y in points)
    return Table(grid=tuple(x for x, _ in folded), values=tuple(y for _, y in folded))


def _ring() -> Any:
    """An eight-cell FODO ring holding the combined-function magnet in its first cell."""
    elements: list[Any] = []
    for cell in range(1, 9):
        elements += [
            at.Drift("DRIFT", 0.4),
            at.Quadrupole(f"QF_{cell:02d}", 0.3, 1.0),
            at.Drift("DRIFT", 0.4),
            at.Dipole(f"BEND_{cell:02d}", 1.0, 2 * np.pi / 8),
            at.Monitor(f"BPM_{cell:02d}"),
            at.Drift("DRIFT", 0.8),
            at.Quadrupole(f"QD_{cell:02d}", 0.3, -1.0),
        ]
    magnet = at.Multipole(ELEMENT, 0.1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], KickAngle=[0.0, 0.0])
    elements.insert(3, magnet)
    ring = at.Lattice(elements, name="TEST", energy=DECK_ENERGY_GEV * EV_PER_GEV, periodicity=1)
    ring.disable_6d()
    return ring


def _strength(row: int, **fields: Any) -> CalibratedSetpoint:
    """One strength of the magnet: its curve of its matrix row over the five supplies."""
    name, attribute, index, _ = STRENGTHS[row]
    kind = KickVariable if attribute == "KickAngle" else StrengthVariable
    stated: dict[str, Any] = {
        "name": name,
        "bindings": [ElementBinding(element_name=ELEMENT, attribute=attribute, index=index)],
        "calibration": _curve(row),
        "deck_energy_gev": DECK_ENERGY_GEV,
        "inputs": tuple(
            WeightedInput(address, float(weight))
            for address, weight in zip(SUPPLIES, MATRIX[row], strict=True)
        ),
    }
    return kind(**{**stated, **fields})


def _supplies(start: float = 0.0) -> list[InputVariable]:
    return [InputVariable(name=address, default_value=start) for address in SUPPLIES]


@pytest.fixture
def model() -> PyATLatticeModel:
    return PyATLatticeModel(_ring(), [*_supplies(), *(_strength(row) for row in range(4))])


def _held(model: PyATLatticeModel) -> np.ndarray:
    """What the element holds on the four strengths, in matrix-row order."""
    element = model.simulator.element(ELEMENT)
    return np.array(
        [element.KickAngle[0], element.KickAngle[1], element.PolynomA[1], element.PolynomB[2]]
    )


def _expected(currents: np.ndarray) -> np.ndarray:
    """Each strength's curve at its matrix row times the supply currents."""
    curves = [_curve(row) for row in range(4)]
    return np.array(
        [
            np.interp(MATRIX[row] @ currents, curves[row].grid, curves[row].values)
            for row in range(4)
        ]
    )


def _scales() -> np.ndarray:
    """The largest value of each curve: what a band on a strength near zero is relative to."""
    return np.array([max(_curve(row).values) for row in range(4)])


def _batches() -> list[np.ndarray]:
    """Each supply alone, then 25 random settings of all five."""
    alone = [np.where(np.arange(5) == supply, 0.5, 0.0) for supply in range(5)]
    random = np.random.default_rng(1).uniform(-0.8, 0.8, (25, 5))
    return [*alone, *random]


class TestSharedSupplies:
    def test_each_strength_is_its_curve_of_the_weighted_supplies(self, model):
        for currents in _batches():
            model.set(dict(zip(SUPPLIES, currents.tolist(), strict=True)))
            want = _expected(currents)
            for held, expected, scale in zip(_held(model), want, _scales(), strict=True):
                assert held == pytest.approx(expected, rel=BAND, abs=BAND * scale)

    def test_one_supply_written_alone_moves_every_strength_it_feeds(self, model):
        currents = np.array([0.1, -0.3, 0.2, 0.4, -0.25])
        model.set(dict(zip(SUPPLIES, currents.tolist(), strict=True)))
        before = _held(model)
        currents[1] = 0.35
        model.set({SUPPLIES[1]: 0.35})
        after = _held(model)
        assert np.all(after != before)
        for held, expected, scale in zip(after, _expected(currents), _scales(), strict=True):
            assert held == pytest.approx(expected, rel=BAND, abs=BAND * scale)

    def test_a_supply_a_strength_weighs_by_zero_leaves_it_where_it_is(self, model):
        model.set({SUPPLIES[1]: 0.2})
        before = _held(model)
        model.set({SUPPLIES[0]: 0.5})
        after = _held(model)
        # The first supply has weight 0 in the vertical kick and the skew quadrupole.
        for row in (1, 2):
            assert after[row] == pytest.approx(before[row], rel=BAND)
        assert after[0] != before[0]


class TestReads:
    def test_a_strength_reads_the_weighted_sum_of_its_supplies(self, model):
        currents = np.array([0.4, -0.2, 0.7, 0.1, -0.6])
        model.set(dict(zip(SUPPLIES, currents.tolist(), strict=True)))
        values = model.get(NAMES)
        for row, name in enumerate(NAMES):
            assert values[name] == pytest.approx(float(MATRIX[row] @ currents), rel=BAND)

    def test_a_supply_reads_what_was_written_to_it(self, model):
        model.set({SUPPLIES[2]: 0.7})
        assert model.get([SUPPLIES[2]])[SUPPLIES[2]] == pytest.approx(0.7, rel=BAND)

    def test_a_strength_starts_at_the_sum_of_its_supplies_start_values(self):
        model = PyATLatticeModel(_ring(), [*_supplies(0.25), *(_strength(row) for row in range(4))])
        values = model.get(NAMES)
        for row, name in enumerate(NAMES):
            assert values[name] == pytest.approx(0.25 * float(MATRIX[row].sum()), rel=BAND)

    def test_reset_returns_the_strengths_to_their_supplies_start(self, model):
        model.set(dict.fromkeys(SUPPLIES, 0.5))
        model.reset()
        for name, value in model.get(NAMES).items():
            assert value == pytest.approx(0.0, abs=BAND), name
        for held, scale in zip(_held(model), _scales(), strict=True):
            assert held == pytest.approx(0.0, abs=BAND * scale)


class TestSupplyErrors:
    def test_a_supply_error_written_alone_on_a_strength_acts_at_once(self, model):
        currents = np.array([0.3, 0.0, 0.0, 0.0, 0.0])
        model.set(dict(zip(SUPPLIES, currents.tolist(), strict=True)))
        before = _held(model)

        # The strength is no channel and holds no input of its own: the error
        # converts the sum of the supplies it holds.
        model.set({"SH1A-C04-H/cal_factor": 2.0})

        after = _held(model)
        assert after[0] != before[0]
        assert after[1:] == pytest.approx(before[1:], rel=BAND)
        sums = model.get(NAMES)
        for row, name in enumerate(NAMES):
            assert sums[name] == pytest.approx(float(MATRIX[row] @ currents), rel=BAND)


class TestNotWrittenByName:
    @pytest.mark.parametrize("name", NAMES)
    def test_a_write_of_a_strength_by_its_name_is_refused(self, model, name):
        model.set({SUPPLIES[0]: 0.3})
        before = _held(model)
        with pytest.raises(ReadOnlyError):
            model.set({name: 1.0})
        for held, was, scale in zip(_held(model), before, _scales(), strict=True):
            assert held == pytest.approx(was, rel=BAND, abs=BAND * scale)
        assert model.get([name])[name] == pytest.approx(0.3 * float(MATRIX[NAMES.index(name)][0]))

    def test_a_batch_naming_a_strength_writes_none_of_it(self, model):
        with pytest.raises(ReadOnlyError):
            model.set({SUPPLIES[0]: 0.3, NAMES[3]: 1.0})
        assert model.get([SUPPLIES[0]])[SUPPLIES[0]] == pytest.approx(0.0, abs=BAND)
        for held, scale in zip(_held(model), _scales(), strict=True):
            assert held == pytest.approx(0.0, abs=BAND * scale)

    def test_the_model_refuses_it_below_the_public_write_too(self, model):
        with pytest.raises(ReadOnlyError, match=f"{NAMES[3]}.*{SUPPLIES[0]}"):
            model._set({NAMES[3]: 1.0})

    def test_a_strength_states_no_value_of_its_own(self):
        with pytest.raises(ValidationError, match="default_value"):
            _strength(0, default_value=0.0)

    def test_a_strength_that_is_no_channel_cannot_be_declared_written(self):
        with pytest.raises(ValidationError, match="read_only"):
            _strength(0, read_only=False)


class TestNoWayBack:
    def test_a_mixed_strength_builds_on_a_table_stating_no_inverse(self):
        strength = _strength(3)
        assert strength.inverse is None
        assert isinstance(strength.calibration, Table)

    def test_a_strength_of_one_channel_still_needs_its_way_back(self):
        with pytest.raises(ValidationError, match="inverse"):
            _strength(3, inputs=(WeightedInput(SUPPLIES[0]),))

    def test_a_channel_that_sums_still_needs_its_way_back(self):
        with pytest.raises(ValidationError, match="inverse"):
            _strength(
                3,
                name=SUPPLIES[0],
                default_value=0.0,
                inputs=(WeightedInput(SUPPLIES[0]), WeightedInput(SUPPLIES[1])),
            )


def _quantity(name: str, *inputs: Any, setpoint: str | None = None) -> dict[str, Any]:
    """One wiring record on its own device; an input is an address or ``(address, weight)``."""
    entries = [
        {"address": entry} if isinstance(entry, str) else {"address": entry[0], "weight": entry[1]}
        for entry in inputs
    ]
    record: dict[str, Any] = {
        "id": name,
        "on": {"device": f"SR/{name}"},
        "element": ELEMENT,
        "inputs": [{**entry, "default": 1.5} for entry in entries],
    }
    if setpoint is not None:
        record["setpoint"] = setpoint
    return record


def _owned(records: list[dict[str, Any]]) -> dict[str, str | None]:
    """Each record's own setpoint, ``None`` for a record set from its inputs alone."""
    written = [
        e for e in wired_channels(records) if e["direction"] == "write" and not e.get("held")
    ]
    return {e["id"]: None if e.get("mixed") else e["address"] for e in written}


class TestOwnSetpointIsStated:
    """A record's one input is its setpoint; of several, only the one the record names."""

    def test_one_input_is_the_records_setpoint_wherever_its_channel_is(self):
        assert _owned([_quantity("q1", "PS:SP")]) == {"q1": "PS:SP"}

    def test_a_main_setpoint_with_a_trim_and_a_weighted_term_is_stated(self):
        inputs = ("Q1:SP", "Q1:TRIM", ("FF:SP", 0.1))
        served = wired_channels([_quantity("q1", *inputs, setpoint="Q1:SP")])
        assert _owned([_quantity("q1", *inputs, setpoint="Q1:SP")]) == {"q1": "Q1:SP"}
        assert [e["address"] for e in served if e.get("held")] == ["Q1:TRIM", "FF:SP"]
        assert served[0]["default"] == 1.5
        assert _owned([_quantity("q1", *inputs)]) == {"q1": None}

    @pytest.mark.parametrize("order", [("FAM:SP", "{}:SP"), ("{}:SP", "FAM:SP")])
    def test_a_family_supply_beside_each_magnets_own_follows_what_each_record_states(self, order):
        def magnets(stated: bool) -> list[dict[str, Any]]:
            return [
                _quantity(
                    name,
                    *(address.format(name.upper()) for address in order),
                    setpoint=f"{name.upper()}:SP" if stated else None,
                )
                for name in ("q1", "q2")
            ]

        assert _owned(magnets(stated=True)) == {"q1": "Q1:SP", "q2": "Q2:SP"}
        held = [e["address"] for e in wired_channels(magnets(stated=True)) if e.get("held")]
        assert held == ["FAM:SP"]
        # nothing is taken from the order of the inputs or of the records
        assert _owned(magnets(stated=False)) == {"q1": None, "q2": None}

    def test_a_supply_elsewhere_with_a_trim_is_the_setpoint_only_when_stated(self):
        assert _owned([_quantity("q1", "PS:SP", "Q1:TRIM")]) == {"q1": None}
        assert _owned([_quantity("q1", "PS:SP", "Q1:TRIM", setpoint="PS:SP")]) == {"q1": "PS:SP"}

    @pytest.mark.parametrize("first", [1.0, 0.5])
    def test_the_rows_of_a_matrix_have_no_setpoint_whatever_the_first_weight(self, first):
        rows = [
            _quantity("h", ("PS1", first), ("PS2", -first)),
            _quantity("v", ("PS1", first), ("PS2", first)),
        ]
        assert _owned(rows) == {"h": None, "v": None}
        assert [e["address"] for e in wired_channels(rows) if e.get("held")] == ["PS1", "PS2"]

    def test_a_matrix_row_of_one_supply_at_weight_1_has_it_as_its_setpoint(self):
        rows = [_quantity("h", ("PS1", 1.0)), _quantity("v", ("PS1", 1.0), ("PS2", 1.0))]
        assert _owned(rows) == {"h": "PS1", "v": None}
        assert [e["address"] for e in wired_channels(rows) if e.get("held")] == ["PS2"]

    def test_a_stated_setpoint_that_is_weighted_or_no_input_names_none(self):
        assert _owned([_quantity("q1", ("A", 0.5), "B", setpoint="A")]) == {"q1": None}
        assert _owned([_quantity("q1", "A", "B", setpoint="C")]) == {"q1": None}

    def test_no_served_entry_carries_the_records_setpoint_key(self):
        served = wired_channels([_quantity("q1", "A", "B", setpoint="A")])
        assert all("setpoint" not in entry for entry in served)


class TestInputsAreChannelsOfTheModel:
    def test_an_input_the_model_does_not_hold_is_refused(self):
        supplies = _supplies()[:4]
        with pytest.raises(ValueError, match=f"{NAMES[0]}.*{SUPPLIES[4]}"):
            PyATLatticeModel(_ring(), [*supplies, _strength(0)])

    def test_a_strength_is_no_input_of_another(self):
        other = _strength(1, inputs=(WeightedInput(SUPPLIES[0]), WeightedInput(NAMES[0])))
        with pytest.raises(ValueError, match=f"{NAMES[1]}.*{NAMES[0]}"):
            PyATLatticeModel(_ring(), [*_supplies(), _strength(0), other])


class TestAChannelThatSums:
    """A setpoint that is its own channel and sums further inputs."""

    def _summing(self, weight: float | str) -> StrengthVariable:
        record = TestTodaysRecords.written(
            [*TestTodaysRecords.RECORD["inputs"], {"address": "T:SP", "weight": weight}]
        )
        return StrengthVariable.from_wiring(record, deck_energy_gev=DECK_ENERGY_GEV)

    def test_it_builds_on_its_own_channel_and_a_held_input(self):
        trim = InputVariable(name="T:SP", default_value=0.0)
        model = PyATLatticeModel(_ring(), [self._summing(2.0), trim])
        model.set({"T:SP": 0.5})
        held = model.simulator.element("QF_01").PolynomB[1]
        assert held == pytest.approx(0.01 * (100.0 + 2.0 * 0.5), rel=BAND)

    def test_weighing_an_input_by_its_own_channel_is_refused(self):
        trim = InputVariable(name="T:SP", default_value=0.0)
        with pytest.raises(ValueError, match="Q:SP weighs an input by Q:SP, which sums"):
            PyATLatticeModel(_ring(), [self._summing("Q:SP"), trim])


class TestBuiltFromItsDump:
    """A setpoint validated from the mapping its dump gives: its inputs arrive as mappings."""

    @staticmethod
    def _dumped(setpoint: CalibratedSetpoint) -> dict[str, Any]:
        """The dump's fields, ``read_only`` left for the setpoint to work out from its inputs.

        ``variable_class`` is the name lume's dump adds, not a field.
        """
        dumped = setpoint.model_dump()
        del dumped["variable_class"], dumped["read_only"]
        assert all(isinstance(entry, dict) for entry in dumped["inputs"])
        return dumped

    def test_a_channel_stays_written(self):
        setpoint = StrengthVariable.from_wiring(
            TestTodaysRecords.written(), deck_energy_gev=DECK_ENERGY_GEV
        )
        again = StrengthVariable.model_validate(self._dumped(setpoint))
        assert again == setpoint
        assert again.read_only is False

    def test_a_strength_that_is_no_channel_stays_read_only(self):
        again = KickVariable.model_validate(self._dumped(_strength(0)))
        assert again.read_only is True
        assert again.inputs == _strength(0).inputs


class TestTodaysRecords:
    """A wiring record's written entry, read as weighted inputs."""

    RECORD: dict[str, Any] = {
        "inputs": [{"address": "Q:SP"}],
        "element": "QF_01",
        "engine": {"attribute": "PolynomB", "index": 1},
        "calibration": {"curve": {"linear": {"gain": 0.01, "offset": 0.0}}},
        "default": 100.0,
    }

    @classmethod
    def written(cls, inputs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """The record's written entry, the record stating ``inputs`` when given."""
        record = {"id": "RING/Q", **cls.RECORD, "inputs": inputs or cls.RECORD["inputs"]}
        if inputs:
            record["setpoint"] = inputs[0]["address"]
        return wired_channels([record])[0]

    def test_a_record_is_its_own_address_at_weight_one(self):
        setpoint = StrengthVariable.from_wiring(self.written(), deck_energy_gev=DECK_ENERGY_GEV)
        assert setpoint.inputs == (WeightedInput("Q:SP", 1.0),)
        assert setpoint.read_only is False

    def test_a_sum_is_the_records_own_address_and_then_its_terms(self):
        record = self.written(
            [{"address": "Q:SP"}, {"address": "T:SP"}, {"address": "F:SP", "weight": "G"}]
        )
        setpoint = StrengthVariable.from_wiring(record, deck_energy_gev=DECK_ENERGY_GEV)
        assert setpoint.inputs == (
            WeightedInput("Q:SP", 1.0),
            WeightedInput("T:SP", 1.0),
            WeightedInput("F:SP", "G"),
        )

    def test_a_setpoint_built_with_no_inputs_is_the_channel_of_its_name(self):
        setpoint = StrengthVariable(
            name="Q:SP",
            bindings=[ElementBinding(element_name="QF_01", attribute="PolynomB", index=1)],
            calibration=Linear(gain=0.01, offset=0.0),
            deck_energy_gev=DECK_ENERGY_GEV,
            default_value=100.0,
        )
        assert setpoint.inputs == (WeightedInput("Q:SP", 1.0),)
