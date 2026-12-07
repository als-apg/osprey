"""The distribution's metadata: the engine it registers and what it depends on.

PyORBIT3 builds from source against FFTW, so the image that tracks a beam
installs it and the package never names it: a dependency on it would make
every install, including the facility build's, try to build it.
"""

from __future__ import annotations

import tomllib
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from osprey_pyorbit_tests._harness._paths import PACKAGE_ROOT

#: The entry-point group a facility build reaches an engine through.
ENGINE_GROUP = "osprey_connectors.simulation.engines"


def _project() -> dict[str, Any]:
    text = (PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)["project"]


def test_the_engine_registers_as_pyorbit() -> None:
    assert _project()["entry-points"][ENGINE_GROUP] == {"pyorbit": "osprey_pyorbit.engine"}


def test_the_dependencies_are_the_engine_contract_the_facility_package_and_numpy() -> None:
    names = {canonicalize_name(Requirement(spec).name) for spec in _project()["dependencies"]}
    assert names == {"osprey-connectors", "osprey-facility", "numpy"}


def test_no_requirement_names_pyorbit3() -> None:
    project = _project()
    specs = [*project["dependencies"]]
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    names = {canonicalize_name(Requirement(spec).name) for spec in specs}
    assert not names & {"pyorbit3", "pyorbit", "orbit"}
