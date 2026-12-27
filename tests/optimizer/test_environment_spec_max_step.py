"""The largest change per write a knob of an environment may name."""

import pytest
import yaml
from pydantic import ValidationError

from osprey_optimizer.environments.spec import (
    EnvironmentFile,
    parse_environment,
    read_environment_file,
    reason_of,
)


def _content(**knob):
    return {
        "name": "env",
        "variables": {"A:SP": {"min": 0.0, "max": 1.0, "step_size": 0.1, **knob}},
        "observables": {"obj": {"channel": "OBJ"}},
    }


def _stored(environment):
    """The content as the service stores it: only what was given."""
    return environment.model_dump(mode="json", exclude_unset=True)


def test_a_knob_names_its_largest_change():
    environment = parse_environment(yaml.safe_dump(_content(max_step=0.25)).encode())
    assert environment.variables["A:SP"].max_step == pytest.approx(0.25)
    assert environment.variable_metadata()["A:SP"].max_step == pytest.approx(0.25)


def test_the_largest_change_is_kept_when_stored():
    stored = _stored(EnvironmentFile.model_validate(_content(max_step=0.25)))
    assert stored["variables"]["A:SP"]["max_step"] == pytest.approx(0.25)
    assert _stored(EnvironmentFile.model_validate(stored)) == stored


@pytest.mark.parametrize("value", [0.01, 5.0])
def test_the_largest_change_is_independent_of_the_grid_and_the_range(value):
    """Below ``step_size`` a move takes several writes; above the range it never limits."""
    environment = EnvironmentFile.model_validate(_content(max_step=value))
    assert environment.variable_metadata()["A:SP"].max_step == pytest.approx(value)


@pytest.mark.parametrize("value", [0, -0.5])
def test_a_largest_change_not_above_zero_is_refused(value):
    with pytest.raises(ValidationError) as refused:
        EnvironmentFile.model_validate(_content(max_step=value))
    assert reason_of(refused.value) == (
        f"variable 'A:SP': max_step must be a finite positive number, got {float(value)}"
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), "fast"])
def test_a_largest_change_that_is_not_a_finite_number_is_refused(value):
    with pytest.raises(ValidationError) as refused:
        EnvironmentFile.model_validate(_content(max_step=value))
    assert reason_of(refused.value).startswith("variables.A:SP.max_step: ")
    assert "number" in reason_of(refused.value)


@pytest.mark.parametrize("value", ["0", "-1", ".nan", ".inf"])
def test_a_file_with_a_bad_largest_change_is_unusable_and_says_why(tmp_path, value):
    path = tmp_path / "env.yml"
    text = yaml.safe_dump(_content(max_step=0.125))
    path.write_text(text.replace("0.125", value))
    read = read_environment_file(path)
    assert read.spec is None
    assert read.name == "env"
    assert "A:SP" in read.error
    assert "max_step" in read.error


def test_an_environment_without_a_largest_change_reads_and_stores_as_before():
    content = _content()
    environment = parse_environment(yaml.safe_dump(content).encode())
    assert environment.variables["A:SP"].max_step is None
    assert environment.variable_metadata()["A:SP"].max_step is None
    assert _stored(environment) == content
