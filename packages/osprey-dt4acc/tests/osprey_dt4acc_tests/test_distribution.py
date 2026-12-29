"""The distribution's metadata: the engine it registers and what it depends on.

dt4acc-lib is GPL-3.0, so no install of the package may pull it in: it is
named in no dependency and no extra, only in the non-default ``lib``
dependency group the package's own lane installs. An extra would also put its
pin into the deployment's constraint export, which exports every extra.
"""

from __future__ import annotations

import tomllib
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from osprey_dt4acc_tests._harness._paths import PACKAGE_ROOT

#: The entry-point group a facility build reaches an engine through.
ENGINE_GROUP = "osprey_connectors.simulation.engines"

#: The GPL library the engine solves with.
LIBRARY = "dt4acc-lib"


def _pyproject() -> dict[str, Any]:
    text = (PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def _names(specs: list[str]) -> set[str]:
    return {canonicalize_name(Requirement(spec).name) for spec in specs}


def test_the_engine_registers_as_dt4acc() -> None:
    entry_points = _pyproject()["project"]["entry-points"][ENGINE_GROUP]
    assert entry_points == {"dt4acc": "osprey_dt4acc.engine"}


def test_the_dependencies_are_the_engine_contract_the_facility_package_pyat_and_numpy() -> None:
    names = _names(_pyproject()["project"]["dependencies"])
    assert names == {"osprey-connectors", "osprey-facility", "accelerator-toolbox", "numpy"}


def test_no_dependency_or_extra_names_the_library() -> None:
    project = _pyproject()["project"]
    specs = [*project["dependencies"]]
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    assert LIBRARY not in _names(specs)


def test_only_the_lib_group_names_the_library_at_its_tested_pin() -> None:
    groups = _pyproject()["dependency-groups"]
    naming = {
        group
        for group, specs in groups.items()
        if LIBRARY in _names([spec for spec in specs if isinstance(spec, str)])
    }
    assert naming == {"lib"}
    assert groups["lib"] == ["dt4acc-lib==2.0.0a1"]
