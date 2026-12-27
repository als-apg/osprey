"""Environment files: parsing, channel-range expansion, and what they refuse."""

import pytest
from pydantic import ValidationError

from osprey_optimizer.environments.spec import (
    MAX_CHANNELS,
    MAX_PATTERN_LENGTH,
    EnvironmentFile,
    check_content,
    expand_channels,
    parse_environment,
)
from osprey_optimizer.models.protocols import (
    PVObservable,
    ReducedObservable,
    VariableMetadata,
)

VA_ORBIT = """
name: va_vertical_orbit
variables:
  SR:MAG:VCM:01:CURRENT:SP:
    readback: SR:MAG:VCM:01:CURRENT:RB
    min: -12
    max: 12
    step_size: 0.01
    units: A
observables:
  orbit_rms_y:
    reduce: rms
    channels: ["SR:DIAG:BPM:{01..72}:POSITION:Y"]
    direction: MINIMIZE
  current:
    channel: SR:DIAG:DCCT:01:CURRENT:RB
    selectable_as_objective: false
default_objective: orbit_rms_y
"""


def _minimal(**overrides):
    data = {
        "name": "env",
        "variables": {"A:SP": {"min": 0, "max": 1, "step_size": 0.1}},
        "observables": {"obj": {"channel": "OBJ"}},
    }
    data.update(overrides)
    return data


def test_range_expands_zero_padded():
    assert expand_channels("BPM:{01..03}:Y") == ["BPM:01:Y", "BPM:02:Y", "BPM:03:Y"]
    assert expand_channels("NO:RANGE") == ["NO:RANGE"]


def test_two_ranges_expand_as_a_product():
    assert expand_channels("C{1..2}:B{1..2}") == ["C1:B1", "C1:B2", "C2:B1", "C2:B2"]


def test_descending_range_is_refused():
    with pytest.raises(ValueError, match="Descending"):
        expand_channels("BPM:{03..01}")


@pytest.mark.parametrize("pattern", ["BPM:{0..99999999}", "C{1..1000}:B{1..1000}"])
def test_a_pattern_naming_too_many_channels_is_refused_unbuilt(pattern):
    with pytest.raises(ValueError, match=f"more than {MAX_CHANNELS} channels"):
        expand_channels(pattern)


def test_a_pattern_at_the_limit_expands():
    assert len(expand_channels(f"BPM:{{1..{MAX_CHANNELS}}}")) == MAX_CHANNELS


def test_text_an_expansion_produces_is_not_read_as_a_range():
    assert expand_channels("X{1..99999999{1..3}}") == [
        "X{1..999999991}",
        "X{1..999999992}",
        "X{1..999999993}",
    ]


def test_a_long_pattern_is_refused():
    with pytest.raises(ValueError, match=f"longer than {MAX_PATTERN_LENGTH} characters"):
        expand_channels("A" * (MAX_PATTERN_LENGTH + 1))


@pytest.mark.parametrize("split", ["one observable", "two observables"])
def test_observables_that_together_name_too_many_channels_are_refused(split):
    half = MAX_CHANNELS // 2 + 1
    first, second = f"A:{{1..{half}}}", f"B:{{1..{half}}}"
    if split == "one observable":
        observables = {"obj": {"reduce": "rms", "channels": [first, second]}}
    else:
        observables = {
            "obj": {"reduce": "rms", "channels": [first]},
            "other": {"reduce": "mean", "channels": [second]},
        }
    with pytest.raises(ValidationError, match=f"more than {MAX_CHANNELS} channels"):
        EnvironmentFile.model_validate(_minimal(observables=observables))


def test_va_orbit_file_loads():
    env = parse_environment(VA_ORBIT.encode())

    var = env.variable_metadata()["SR:MAG:VCM:01:CURRENT:SP"]
    assert var.setpoint_pv == "SR:MAG:VCM:01:CURRENT:SP"
    assert var.readback_pv == "SR:MAG:VCM:01:CURRENT:RB"
    assert (var.min_value, var.max_value, var.step_size) == (-12, 12, 0.01)

    obs = env.observable_metadata()
    rms = obs["orbit_rms_y"]
    assert isinstance(rms, ReducedObservable)
    assert len(rms.channels) == 72
    assert rms.channels[0] == "SR:DIAG:BPM:01:POSITION:Y"
    assert rms.channels[-1] == "SR:DIAG:BPM:72:POSITION:Y"
    assert isinstance(obs["current"], PVObservable)


def test_readback_defaults_to_setpoint():
    var = EnvironmentFile.model_validate(_minimal()).variable_metadata()["A:SP"]
    assert var.readback_pv == var.setpoint_pv == "A:SP"


def test_readback_tolerance_defaults_to_step_size():
    env = EnvironmentFile.model_validate(
        _minimal(
            variables={
                "A": {"min": 0, "max": 1, "step_size": 0.1},
                "B": {"min": 0, "max": 1, "step_size": 0.1, "readback_tolerance": 0.5},
            }
        )
    )
    assert env.readback_tolerance("A") == 0.1
    assert env.readback_tolerance("B") == 0.5


@pytest.mark.parametrize(
    "observable",
    [
        {},  # neither channel nor reduce
        {"channel": "X", "reduce": "rms", "channels": ["Y"]},  # both
        {"reduce": "rms"},  # reduce without channels
        {"channel": "X", "channels": ["Y"]},  # channels without reduce
        {"reduce": "median", "channels": ["Y"]},  # unknown reduction
    ],
)
def test_malformed_observables_are_refused(observable):
    with pytest.raises(ValidationError):
        EnvironmentFile.model_validate(_minimal(observables={"o": observable}))


def test_unknown_keys_are_refused():
    with pytest.raises(ValidationError):
        EnvironmentFile.model_validate(
            _minimal(variables={"A": {"min": 0, "max": 1, "step_size": 0.1, "maxx": 2}})
        )


def test_min_above_max_is_refused():
    with pytest.raises(ValidationError):
        EnvironmentFile.model_validate(
            _minimal(variables={"A": {"min": 2, "max": 1, "step_size": 0.1}})
        )


def test_default_objective_must_be_a_selectable_observable():
    with pytest.raises(ValidationError, match="not an observable"):
        EnvironmentFile.model_validate(_minimal(default_objective="nope"))
    with pytest.raises(ValidationError, match="not selectable"):
        EnvironmentFile.model_validate(
            _minimal(
                observables={"o": {"channel": "X", "selectable_as_objective": False}},
                default_objective="o",
            )
        )


def test_a_file_with_no_selectable_objective_is_refused():
    with pytest.raises(ValidationError, match="no observable is selectable"):
        EnvironmentFile.model_validate(
            _minimal(observables={"o": {"channel": "X", "selectable_as_objective": False}})
        )


def test_bad_range_fails_at_load():
    with pytest.raises(ValueError, match="Descending"):
        parse_environment(VA_ORBIT.replace("{01..72}", "{72..01}").encode())


@pytest.mark.parametrize("step", [None, 0, -0.1])
def test_a_variable_needs_a_positive_step_size(step):
    variable = {"min": 0, "max": 1} if step is None else {"min": 0, "max": 1, "step_size": step}
    with pytest.raises(ValidationError):
        EnvironmentFile.model_validate(_minimal(variables={"A": variable}))


def _knob(**fields):
    return {"min": 0, "max": 1, "step_size": 0.1, **fields}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["min", "max", "step_size", "readback_tolerance"])
def test_a_knob_number_that_is_not_finite_is_refused(field, value):
    with pytest.raises(ValidationError, match=rf"variables\.A:SP\.{field}\n.*finite"):
        EnvironmentFile.model_validate(_minimal(variables={"A:SP": _knob(**{field: value})}))


@pytest.mark.parametrize(
    "overrides",
    [
        {"observables": {"obj": {"channel": "OBJ", "target_value": float("nan")}}},
        {"settle_seconds": float("inf")},
        {"readback_timeout_seconds": float("inf")},
    ],
)
def test_every_other_number_must_be_finite(overrides):
    with pytest.raises(ValidationError, match="finite"):
        EnvironmentFile.model_validate(_minimal(**overrides))


@pytest.mark.parametrize(
    "override",
    [
        {"window_abs": float("inf")},
        {"window_fraction": float("inf")},
    ],
)
def test_a_preset_window_must_be_finite(override):
    with pytest.raises(ValidationError, match="preset 'p'.*'A:SP'.*finite"):
        EnvironmentFile.model_validate(
            _minimal(presets={"p": {"variable_overrides": {"A:SP": override}}})
        )


@pytest.mark.parametrize(
    "override, rule",
    [
        ({"min": 1}, "range is empty"),
        ({"min": 0.4, "max": 0.4}, "range is empty"),
        ({"step_size": 2}, "larger than the range"),
    ],
)
def test_a_preset_cannot_break_a_knobs_range(override, rule):
    with pytest.raises(ValidationError, match=f"preset 'p'.*'A:SP'.*{rule}"):
        EnvironmentFile.model_validate(
            _minimal(presets={"p": {"variable_overrides": {"A:SP": override}}})
        )


@pytest.mark.parametrize("low, high", [(1, 1), (2, 1)])
def test_an_empty_range_is_refused(low, high):
    with pytest.raises(ValidationError, match="variable 'A:SP': the range is empty"):
        EnvironmentFile.model_validate(_minimal(variables={"A:SP": _knob(min=low, max=high)}))


def test_a_step_larger_than_the_range_is_refused():
    with pytest.raises(ValidationError, match="variable 'A:SP': step_size .* larger than"):
        EnvironmentFile.model_validate(_minimal(variables={"A:SP": _knob(step_size=1.5)}))


def test_a_step_as_large_as_the_range_is_accepted():
    # 0.3 - 0.1 is just under 0.2 in floating point.
    EnvironmentFile.model_validate(
        _minimal(variables={"A:SP": {"min": 0.1, "max": 0.3, "step_size": 0.2}})
    )


@pytest.mark.parametrize(
    "overrides, entry",
    [
        ({"variables": {"  ": _knob()}}, "variable '  ': setpoint"),
        ({"variables": {"A": _knob(setpoint="")}}, "variable 'A': setpoint"),
        ({"variables": {"A": _knob(readback=" ")}}, "variable 'A': readback"),
        ({"observables": {"obj": {"channel": ""}}}, "observable 'obj': channel"),
        (
            {"observables": {"obj": {"reduce": "rms", "channels": ["X", " "]}}},
            "observable 'obj': channel",
        ),
    ],
)
def test_a_blank_channel_is_refused(overrides, entry):
    with pytest.raises(ValidationError, match=f"{entry}.*blank"):
        EnvironmentFile.model_validate(_minimal(**overrides))


@pytest.mark.parametrize("spelling", ["A:SP", " A:SP ", "ca://A:SP", "A:SP.VAL", "ca://A:SP.VAL"])
def test_a_setpoint_used_twice_is_refused(spelling):
    with pytest.raises(ValidationError, match="variables 'A:SP' and 'other'.*same setpoint"):
        EnvironmentFile.model_validate(
            _minimal(variables={"A:SP": _knob(), "other": _knob(setpoint=spelling)})
        )


def test_knobs_may_share_a_readback_and_differ_by_field():
    EnvironmentFile.model_validate(
        _minimal(variables={"A": _knob(readback="RB"), "A.HOPR": _knob(readback="RB")})
    )


@pytest.mark.parametrize(
    "field, rule", [("variables", "at least one knob"), ("observables", "at least one measurement")]
)
def test_an_environment_without_knobs_or_measurements_is_refused(field, rule):
    empty = _minimal(**{field: {}})
    missing = _minimal()
    del missing[field]
    for data in (empty, missing):
        with pytest.raises(ValidationError, match=rule):
            EnvironmentFile.model_validate(data)


@pytest.mark.parametrize(
    "variable, rule",
    [
        ({"min_value": float("nan")}, "min must be a finite number"),
        ({"max_value": float("inf")}, "max must be a finite number"),
        ({"max_value": 0.0}, "range is empty"),
        ({"step_size": 0.0}, "step_size must be a finite positive number"),
        ({"step_size": 2.0}, "larger than the range"),
        ({"max_step": float("nan")}, "max_step must be a finite positive number"),
        ({"setpoint_pv": " "}, "setpoint channel is blank"),
    ],
)
def test_content_rules_apply_to_engine_metadata(variable, rule):
    """An environment that is not a file is held to the same rules."""
    fields = {"min_value": 0.0, "max_value": 1.0, "setpoint_pv": "A", "readback_pv": "A"}
    metadata = VariableMetadata.model_construct(**{**fields, "step_size": 0.1, **variable})
    with pytest.raises(ValueError, match=f"variable 'knob': .*{rule}"):
        check_content({"knob": metadata}, {"obj": PVObservable(readback_pv="OBJ")})


def test_content_rules_need_a_knob_and_a_measurement():
    knob = VariableMetadata(min_value=0, max_value=1, setpoint_pv="A", readback_pv="A")
    with pytest.raises(ValueError, match="at least one knob"):
        check_content({}, {"obj": PVObservable(readback_pv="OBJ")})
    with pytest.raises(ValueError, match="at least one measurement"):
        check_content({"knob": knob}, {})
