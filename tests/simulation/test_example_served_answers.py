"""The example facility's models answer as they did before wiring took its record form.

``fixtures/example_served_answers.json`` holds, for each pyAT model of the
example facility, every served value at start and again after three setpoints
are stepped: a horizontal corrector, a vertical corrector and a quadrupole. The
values were computed by the build that stated wiring one record per address,
from the same facility tree in that form. The models built from the tree as it
is stated now must serve the same addresses and give the same values, each
within a band relative to the size of the values of its model.

``python -m tests.simulation.test_example_served_answers --write`` retakes the
reference; a change that moves an answer of the example on purpose does so and
says why here.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "src" / "osprey" / "templates" / "facilities" / "example"
REFERENCE = Path(__file__).resolve().parent / "fixtures" / "example_served_answers.json"

#: The setpoints stepped, by the piece of an address that names the family, and the step.
STEPS: tuple[tuple[str, float, float], ...] = (
    (":MAG:HCM:", 1.0, 0.5),
    (":MAG:VCM:", 1.0, 0.5),
    (":MAG:QF:", 1.001, 0.0),
)

#: A value may differ from its reference by this share of the largest value of
#: its model at that reading: the solver's own repeatability, not a tolerance on physics.
BAND = 1e-9

#: Chromaticity has a band of its own, absolute and per component.
#:
#: pyAT computes the 6D chromaticity from tunes at two momentum offsets (step
#: 3e-6), each tune from a one-turn matrix that is itself a finite difference
#: around the closed orbit (step 3e-8). The closed orbit agrees between
#: platforms to the last bit, but the last bit of the linear solve differs
#: between LAPACK builds: Accelerate on macOS, OpenBLAS on Linux, and between
#: the OpenBLAS kernels chosen per CPU, so two Linux machines differ too.
#:
#: With the orbit off zero the two differences amplify that last bit: about
#: 1e-11 in the tune and, for the 0.56 mm orbit of the stepped state, up to
#: 1.6e-5 in chromaticity (standard deviation 7e-6 under last-place changes of
#: one setpoint). At zero orbit the difference is 1e-10, and the noise grows in
#: proportion to the orbit size. Two Linux CI runners of one run differed by
#: 1.3e-6.
#:
#: The value is not defined better than about 1e-5 by this method. 5e-5 is
#: three times the largest move measured, and far below what a wrong sextupole
#: or quadrupole wiring does. A stepped state with a larger orbit needs this
#: band looked at again.
CHROMATICITY_BAND = 5e-5


def _is_chromaticity(address: str) -> bool:
    """Whether ``address`` serves the chromaticity: the engine's output or a channel reading it."""
    return address == "chromaticity" or ":CHROM:" in address


def _band(address: str, scale: float) -> float:
    """How far a value of ``address`` may be from its reference, in a model of size ``scale``."""
    return CHROMATICITY_BAND if _is_chromaticity(address) else BAND * scale


pytestmark = [pytest.mark.slow]


def _scalars(values: dict[str, Any]) -> dict[str, list[float]]:
    return {
        address: np.asarray(value, dtype=float).ravel().tolist()
        for address, value in values.items()
    }


def answers(root: Path, steps: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    """Each pyAT model's served values at start and after the steps.

    Args:
        root: A directory to copy the example facility into and build it in.
        steps: Per model, the value each stepped setpoint is written with; the
            steps of :data:`STEPS` over the start values when not given.

    Returns:
        Per model, ``steps`` (address to written value), ``start`` and
        ``stepped`` (address to its values, a scalar as a list of one).
    """
    from osprey.facility.views.simulator import simulator_wiring
    from osprey.simulation.engines import pyat as engine
    from osprey_facility.build import build_facility
    from osprey_facility.records import FacilityRecords
    from tests._builds import FRAMEWORK_CHECKS

    facility = root / "facility"
    shutil.copytree(EXAMPLE, facility)
    document = build_facility(facility, project_name="example", extra_checks=FRAMEWORK_CHECKS)
    records = FacilityRecords(document)
    out: dict[str, Any] = {}
    for model in sorted(document["models"], key=lambda entry: str(entry["name"])):
        if model.get("engine") != "pyat":
            continue
        name = str(model["name"])
        built = engine.build(
            name, simulator_wiring(records, name), facility / model["deck"], model.get("settings")
        )
        addresses = sorted(built.supported_variables)
        start = _scalars(built.get(addresses))
        if steps is None:
            written = {}
            for piece, factor, shift in STEPS:
                setpoints = [a for a in addresses if piece in a and a.endswith(":SP")]
                if setpoints:
                    written[setpoints[0]] = start[setpoints[0]][0] * factor + shift
        else:
            written = dict(steps[name])
        built.set(written)
        out[name] = {
            "steps": written,
            "start": start,
            "stepped": _scalars(built.get(addresses)),
        }
    return out


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def served(reference: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    pytest.importorskip("at")
    steps = {name: model["steps"] for name, model in reference.items()}
    return answers(tmp_path_factory.mktemp("example-answers"), steps)


def test_the_example_serves_the_models_of_the_reference(
    served: dict[str, Any], reference: dict[str, Any]
) -> None:
    assert sorted(served) == sorted(reference)
    assert len(served) >= 4
    for name in reference:
        assert len(reference[name]["steps"]) >= 2, name


@pytest.mark.parametrize("reading", ["start", "stepped"])
def test_every_served_value_is_the_reference_within_the_band(
    served: dict[str, Any], reference: dict[str, Any], reading: str
) -> None:
    for name, expected in reference.items():
        got, want = served[name][reading], expected[reading]
        assert sorted(got) == sorted(want), name
        scale = max(abs(item) for values in want.values() for item in values)
        assert scale > 0, name
        off = {
            address: (got[address], want[address])
            for address in want
            if len(got[address]) != len(want[address])
            or any(
                abs(a - b) > _band(address, scale)
                for a, b in zip(got[address], want[address], strict=True)
            )
        }
        assert not off, f"{name} {reading}: {len(off)} off, e.g. {sorted(off.items())[:3]}"


def test_the_steps_move_the_readings(reference: dict[str, Any]) -> None:
    """The reference is no trivial one: the stepped setpoints change what the monitors read."""
    for name, expected in reference.items():
        start, stepped = expected["start"], expected["stepped"]
        scale = max(abs(item) for values in start.values() for item in values)
        moved = [
            address
            for address in start
            if address not in expected["steps"]
            and any(
                abs(a - b) > 1e-6 * scale
                for a, b in zip(start[address], stepped[address], strict=True)
            )
        ]
        assert len(moved) >= 2, name


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: python -m tests.simulation.test_example_served_answers --write")
    with tempfile.TemporaryDirectory() as scratch:
        taken = answers(Path(scratch))
    REFERENCE.write_text(json.dumps(taken, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {REFERENCE}")
