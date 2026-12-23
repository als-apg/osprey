"""What holds about the pyAML release OSPREY pins.

``osprey-framework`` declares ``accelerator-middle-layer-apg`` (pyAML, imported
as ``pyaml``) directly, next to ``pyaml-cs-osprey``, because the framework's own
code imports pyAML. ``pyaml-cs-osprey`` declares the same package for its
control-system backend.
The two specifiers must be string-equal: a drift between them would let one
package be built and tested against a pyAML the other refuses.

The release's ``MeasurementTool.save`` cannot write a measurement holding numpy
values as JSON, which is why the measurement script carries its own writer; its
test fails on the first pinned release that can. The release reads no kick held
in ``KickAngle``, which is why the pyAT plug-in copies kicks into polynomials;
its test fails on the first pinned release that reads it. The release drives a
magnet whose slices mix zero-length and thick elements with one coefficient in
every slice, which is why the pyAML view leaves such a magnet out; its test
fails on the first pinned release that refuses or drives it faithfully.
"""

from __future__ import annotations

import pathlib
import tomllib

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FRAMEWORK_PYPROJECT = REPO_ROOT / "pyproject.toml"
MEMBER_PYPROJECT = REPO_ROOT / "packages" / "pyaml-cs-osprey" / "pyproject.toml"
AML_PACKAGE = "accelerator-middle-layer-apg"


def _aml_requirement(pyproject: pathlib.Path) -> str | None:
    """Return the ``accelerator-middle-layer-apg`` entry of ``project.dependencies``.

    ``None`` when the package is not declared; several entries come back joined,
    so the comparison below fails with every one of them in its message.
    """
    dependencies = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    entries = [
        entry
        for entry in dependencies
        if canonicalize_name(Requirement(entry).name) == canonicalize_name(AML_PACKAGE)
    ]
    return "; ".join(entries) if entries else None


def test_framework_pin_equals_member_specifier() -> None:
    framework = _aml_requirement(FRAMEWORK_PYPROJECT)
    member = _aml_requirement(MEMBER_PYPROJECT)
    assert member is not None, (
        f"packages/pyaml-cs-osprey/pyproject.toml does not declare {AML_PACKAGE}; "
        f"framework pyproject.toml has {framework!r}"
    )
    assert framework == member, (
        f"{AML_PACKAGE} pins differ: framework pyproject.toml has {framework!r}, "
        f"packages/pyaml-cs-osprey/pyproject.toml has {member!r}"
    )


@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_pyaml_save_still_refuses_numpy_values(tmp_path: pathlib.Path) -> None:
    import numpy as np
    from pyaml.tuning_tools.measurement_tool import MeasurementTool

    class Tool(MeasurementTool):
        def measure(self) -> bool:
            self._init_measure()
            self.latest_measurement.update({"fit": np.array([1.5, -2.5]), "n_step": np.int64(5)})
            return True

    tool = Tool("canary")
    tool.measure()
    try:
        tool.save(tmp_path / "measurement.json", with_type="json")
    except TypeError as exc:
        assert "not JSON serializable" in str(exc), (
            f"the pinned pyAML's save raised a TypeError that is not the JSON gap: {exc}"
        )
        return
    pytest.fail(
        "the pinned pyAML saves a measurement holding numpy arrays and scalars as JSON: the "
        "measurement script calls tool.save(path, with_type='json'), and plain() and save() in "
        "osprey/mcp_server/python_executor/tools/_pyaml_measure_script.py go with "
        "test_a_measurement_holding_arrays_is_saved_as_json_lists, this test and its row in "
        "tests/infrastructure/test_stand_in_canaries.py"
    )


def test_pyaml_still_reads_no_kick_angle() -> None:
    import at
    import numpy as np
    from pyaml.lattice.abstract_impl import RWStrengthScalar
    from pyaml.lattice.polynom_info import PolynomInfo

    kick = np.array([1.0e-3, 2.0e-3])
    elements = {
        "a CorrectorPass corrector": at.Corrector(
            "corrector", 0.1, kick.copy(), PolynomA=np.zeros(1), PolynomB=np.zeros(1)
        ),
        "a multipole": at.Multipole("multipole", 0.1, [0.0], [0.0], KickAngle=kick.copy()),
    }
    read = sorted(
        name
        for name, element in elements.items()
        if RWStrengthScalar([element], PolynomInfo("PolynomB", 0), None).get() != 0.0
    )
    if not read:
        return
    pytest.fail(
        f"the pinned pyAML reads the kick held in KickAngle of {read}: "
        "packages/osprey-facility/src/osprey_facility/layers/pyaml/kicks.py, its README and "
        "pyproject.toml rows, polynomial_kicks and its __all__ entry in "
        "osprey/simulation/engines/pyat.py and osprey_dt4acc/engine.py, the "
        "EnginePlugin row in "
        "packages/osprey-connectors/src/osprey_connectors/simulation/engines.py, "
        "_design_lattice's call and engine-invalid stop "
        "in osprey/facility/views/pyaml.py (the view then writes the deck as it is), the mention "
        "in docs/source/contributing/extending-osprey.rst, "
        "tests/simulation/test_pyat_polynomial_kicks.py, the polynomial-kick tests in "
        "tests/facility/test_pyaml_view_lattice.py and tests/facility/test_pyaml_view.py, this "
        "test and its row in tests/infrastructure/test_stand_in_canaries.py go"
    )


def test_pyaml_still_round_trips_no_mixed_thin_thick_magnet() -> None:
    import at
    from pyaml.lattice.abstract_impl import RWStrengthScalar
    from pyaml.lattice.polynom_info import PolynomInfo

    gone = (
        "the marker and _mixes_thin_and_thick in osprey/facility/views/pyaml.py, the "
        "mixed-length note, "
        "test_a_magnet_split_across_thin_and_thick_elements_is_left_out_with_a_note in "
        "tests/facility/test_pyaml_view_calibration.py, the second note's sentence in "
        "docs/source/architecture/facility-file.rst, this test and its row in "
        "tests/infrastructure/test_stand_in_canaries.py go; if pyAML now refuses the group, "
        "the guard stays as pyAML's rule with a plain comment instead of the marker"
    )
    elements = [at.Multipole("thick", 0.1, [0.0], [0.0]), at.ThinMultipole("thin", [0.0], [0.0])]
    try:
        strength = RWStrengthScalar(elements, PolynomInfo("PolynomB", 0), None)
    except Exception as exc:
        pytest.fail(
            f"the pinned pyAML refuses a magnet whose slices mix zero-length and thick "
            f"elements ({exc}): {gone}"
        )
    strength.set(1.0e-4)
    integrated = sum(element.PolynomB[0] * (element.Length or 1.0) for element in elements)
    if integrated != pytest.approx(1.0e-4):
        return
    pytest.fail(
        "the pinned pyAML drives a magnet whose slices mix zero-length and thick elements "
        f"with its set strength: {gone}"
    )


def test_pinned_pyaml_ships_the_trajectory_tool() -> None:
    """Deployment applications drive first-turn trajectory correction through pyAML.

    ``pyaml.tuning_tools.trajectory`` is not in an upstream release yet, so the
    pin is the staging distribution that carries it; a pin without it would build
    an image whose trajectory application cannot import its solver.
    """
    from pyaml.tuning_tools.trajectory import Trajectory

    assert Trajectory is not None
