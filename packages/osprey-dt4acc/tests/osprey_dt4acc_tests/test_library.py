"""The library gate: the one import of dt4acc-lib, its version check and ``run``."""

from __future__ import annotations

import asyncio
import inspect
import sys
import tomllib
import types
import warnings
from pathlib import Path

import pytest

from osprey_dt4acc import library
from osprey_facility.errors import FacilityBuildError

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


@pytest.fixture
def absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """dt4acc-lib as if not installed."""
    monkeypatch.setitem(sys.modules, library.MODULE, None)


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch):
    """A stand-in dt4acc-lib module; the test chooses the installed version."""
    module = types.ModuleType(library.MODULE)
    monkeypatch.setitem(sys.modules, library.MODULE, module)

    def at(version: str | None) -> types.ModuleType:
        monkeypatch.setattr(library, "_installed_version", lambda: version)
        return module

    return at


# -- load ------------------------------------------------------------------------------


@pytest.mark.usefixtures("absent")
def test_absent_library_names_the_requirement_line() -> None:
    with pytest.raises(FacilityBuildError) as caught:
        library.load()
    error = caught.value
    assert error.kind == "engine-missing"
    assert error.record_kind == "engine"
    assert error.record_id == "dt4acc"
    assert f"requirement: dt4acc-lib=={library.TESTED_VERSION}" in error.remedy
    assert "simulation/engines.yaml" in error.remedy
    assert "dt4acc-lib" in error.detail
    assert f"requirement: dt4acc-lib=={library.TESTED_VERSION}" in str(error)


@pytest.mark.usefixtures("absent")
def test_absent_library_chains_the_import_error() -> None:
    with pytest.raises(FacilityBuildError) as caught:
        library.load()
    assert isinstance(caught.value.__cause__, ModuleNotFoundError)


def test_a_missing_dependency_of_the_library_is_not_reported_as_the_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(_name: str) -> types.ModuleType:
        raise ModuleNotFoundError("No module named 'transitions'", name="transitions")

    monkeypatch.setattr(library.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError) as caught:
        library.load()
    assert caught.value.name == "transitions"


def test_tested_version_loads(installed) -> None:
    module = installed(library.TESTED_VERSION)
    assert library.load() is module


def test_other_version_is_refused_naming_both(installed) -> None:
    installed("0.9.0")
    with pytest.raises(FacilityBuildError) as caught:
        library.load()
    error = caught.value
    assert error.kind == "engine-invalid"
    assert error.record_id == "dt4acc"
    assert "0.9.0" in error.detail
    assert library.TESTED_VERSION in error.detail
    assert f"requirement: dt4acc-lib=={library.TESTED_VERSION}" in error.remedy


def test_unversioned_copy_is_refused(installed) -> None:
    installed(None)
    with pytest.raises(FacilityBuildError) as caught:
        library.load()
    assert caught.value.kind == "engine-invalid"
    assert "unversioned" in caught.value.detail


def test_installed_version_reads_distribution_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def version(name: str) -> str:
        asked.append(name)
        return "1.2.3"

    monkeypatch.setattr(library.metadata, "version", version)
    assert library._installed_version() == "1.2.3"
    assert asked == ["dt4acc-lib"]


def test_installed_version_is_none_without_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    def version(name: str) -> str:
        raise library.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(library.metadata, "version", version)
    assert library._installed_version() is None


def test_real_library_loads_at_the_tested_version(dt4acc_lib: types.ModuleType) -> None:
    assert library.load() is dt4acc_lib


# -- the pin ---------------------------------------------------------------------------


def test_lib_group_pins_the_tested_version() -> None:
    groups = tomllib.loads(PYPROJECT.read_text())["dependency-groups"]
    assert groups["lib"] == [f"dt4acc-lib=={library.TESTED_VERSION}"]


def test_library_is_not_a_package_dependency() -> None:
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    assert not any(dep.startswith("dt4acc-lib") for dep in project["dependencies"])
    assert "dt4acc-lib" not in str(project.get("optional-dependencies", {}))


# -- run -------------------------------------------------------------------------------


def test_run_returns_the_result() -> None:
    async def call() -> int:
        return 42

    assert library.run(call()) == 42


def test_run_propagates_the_coroutines_error() -> None:
    async def call() -> None:
        raise ValueError("refused")

    with pytest.raises(ValueError, match="refused"):
        library.run(call())


def test_run_refuses_a_suspending_coroutine_and_closes_it() -> None:
    closed: list[bool] = []

    async def call() -> int:
        try:
            await asyncio.sleep(0)
        finally:
            closed.append(True)
        return 1

    coroutine = call()
    with pytest.raises(RuntimeError, match="suspended"):
        library.run(coroutine)
    assert closed == [True]
    assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED


def test_run_starts_no_event_loop_and_works_inside_one() -> None:
    async def call() -> str:
        return "done"

    async def outer() -> str:
        return library.run(call())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert asyncio.run(outer()) == "done"
