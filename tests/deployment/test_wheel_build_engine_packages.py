"""The static engine-package checks of a build: wheel fitness and engines in ``dependencies:``.

A declared engine wheel installs into the virtual-accelerator image, whose
Python is not the project image's; a local ``dependencies`` entry registering an
engine would put a second engine runtime in the project image. Both are judged
from files alone, with no build code run and no container started.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest
from packaging.utils import parse_wheel_filename

from osprey.deployment import image_facts
from osprey.deployment.image_facts import IMAGE_PYTHON, VA_IMAGE_PYTHON
from osprey.deployment.wheel_build import (
    _refuse_unfit_wheel,
    refuse_dependency_engines_static,
    refuse_unfit_engine_wheels,
)
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.simulation.engines import ENGINE_GROUP
from osprey_facility.engine_packages import DECLARATION_FILE, read_declaration
from osprey_facility.errors import FacilityBuildError

_VA_DOCKERFILE = (
    Path(__file__).resolve().parents[2]
    / "src/osprey/templates/services/virtual_accelerator/Dockerfile"
)


# --- the VA image's Python -------------------------------------------------------------


def test_the_va_python_is_the_python_every_va_dockerfile_from_line_names() -> None:
    pythons = re.findall(r"^FROM \S*python:(\d+)\.(\d+)-slim\b", _VA_DOCKERFILE.read_text(), re.M)

    assert pythons, "the VA Dockerfile names no python:<major>.<minor>-slim base"
    assert {(int(major), int(minor)) for major, minor in pythons} == {VA_IMAGE_PYTHON}


# --- the project image's fitness check keeps its Python and its wording -----------------


def test_a_project_wheel_for_the_project_python_fits() -> None:
    wheel = f"knob-0.1.0-cp{IMAGE_PYTHON[0]}{IMAGE_PYTHON[1]}-none-any.whl"

    _refuse_unfit_wheel(Path(wheel), parse_wheel_filename(wheel)[3], Path("pkg"), None)


def test_a_project_wheel_for_another_python_is_refused_naming_the_project_image() -> None:
    wheel = "knob-0.1.0-cp39-cp39-manylinux_2_17_x86_64.whl"

    with pytest.raises(BuildProfileError) as refused:
        _refuse_unfit_wheel(Path(wheel), parse_wheel_filename(wheel)[3], Path("pkg"), "linux/amd64")

    message = str(refused.value)
    assert f"project image (CPython {IMAGE_PYTHON[0]}.{IMAGE_PYTHON[1]} on linux/amd64" in message
    assert "deployment package pkg" in message


# --- a declared engine wheel against the VA image ----------------------------------------


def _declare(root: Path, *entries: str) -> None:
    file = root / DECLARATION_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("packages:\n" + "".join(f"  - {entry}\n" for entry in entries))


def _wheel_file(root: Path, name: str) -> str:
    (root / "wheels").mkdir(exist_ok=True)
    (root / "wheels" / name).write_bytes(b"")
    return f"wheels/{name}"


_VA = f"cp{VA_IMAGE_PYTHON[0]}{VA_IMAGE_PYTHON[1]}"


@pytest.mark.parametrize(
    "name",
    [
        "eng-1.0-py3-none-any.whl",
        f"eng-1.0-{_VA}-{_VA}-manylinux_2_17_x86_64.whl",
        f"eng-1.0-{_VA}-abi3-linux_x86_64.whl",
    ],
)
def test_a_wheel_the_va_image_installs_passes(tmp_path: Path, name: str) -> None:
    _declare(tmp_path, f"wheel: {_wheel_file(tmp_path, name)}", "requirement: pytao==0.4.1")

    refuse_unfit_engine_wheels(read_declaration(tmp_path), "linux/amd64")


@pytest.mark.parametrize(
    ("name", "stated"),
    [
        # Fits the project image's Python, not the VA image's.
        (
            f"eng-1.0-cp{IMAGE_PYTHON[0]}{IMAGE_PYTHON[1]}-cp{IMAGE_PYTHON[0]}{IMAGE_PYTHON[1]}"
            "-manylinux_2_17_x86_64.whl",
            "linux/amd64",
        ),
        (f"eng-1.0-{_VA}-{_VA}-manylinux_2_17_aarch64.whl", "linux/amd64"),
        (f"eng-1.0-{_VA}-{_VA}-macosx_11_0_arm64.whl", "linux/arm64"),
    ],
)
def test_a_wheel_the_va_image_cannot_install_is_refused_by_entry_with_a_remedy(
    tmp_path: Path, name: str, stated: str
) -> None:
    fit = _wheel_file(tmp_path, "ok-1.0-py3-none-any.whl")
    unfit = _wheel_file(tmp_path, name)
    _declare(tmp_path, f"wheel: {fit}", f"wheel: {unfit}")

    with pytest.raises(FacilityBuildError) as refused:
        refuse_unfit_engine_wheels(read_declaration(tmp_path), stated)

    error = refused.value
    python = f"{VA_IMAGE_PYTHON[0]}.{VA_IMAGE_PYTHON[1]}"
    assert error.kind == "source-invalid"
    assert error.record_kind == "engine-package"
    assert error.record_id == "packages[1]"
    assert unfit in error.detail
    assert f"virtual-accelerator image (CPython {python} on {stated} (images.platform))" in (
        error.detail
    )
    assert f"CPython {python}" in error.remedy and "`path:`" in error.remedy
    assert error.sources == (f"facility/{DECLARATION_FILE}",)


def test_unstated_the_va_wheel_is_judged_against_this_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(image_facts.platform, "machine", lambda: "aarch64")
    unfit = _wheel_file(tmp_path, f"eng-1.0-{_VA}-{_VA}-manylinux_2_17_x86_64.whl")
    _declare(tmp_path, f"wheel: {unfit}")

    with pytest.raises(FacilityBuildError) as refused:
        refuse_unfit_engine_wheels(read_declaration(tmp_path), None)

    assert "linux/arm64 (this host; images.platform names another)" in refused.value.detail


def test_a_wheel_not_named_as_a_wheel_is_refused(tmp_path: Path) -> None:
    _declare(tmp_path, f"wheel: {_wheel_file(tmp_path, 'engine.whl')}")

    with pytest.raises(FacilityBuildError) as refused:
        refuse_unfit_engine_wheels(read_declaration(tmp_path), "linux/amd64")

    assert refused.value.record_id == "packages[0]"
    assert "not named as a wheel" in refused.value.detail


# --- an engine reaching the project image through dependencies: ---------------------------


def _source_package(
    root: Path, name: str, *, engines: tuple[str, ...] = (), extra: str = ""
) -> str:
    directory = root / "pkgs" / name
    directory.mkdir(parents=True)
    text = f'[project]\nname = "{name}"\nversion = "1.0"\n{extra}'
    if engines:
        text += f'\n[project.entry-points."{ENGINE_GROUP}"]\n'
        text += "".join(f'{engine} = "{name}:Engine"\n' for engine in engines)
    (directory / "pyproject.toml").write_text(text)
    return f"./pkgs/{name}"


def _built_wheel(root: Path, name: str, *, engines: tuple[str, ...] = ()) -> Path:
    wheel = root / f"{name}-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{name}/__init__.py", "")
        archive.writestr(f"{name}-1.0.dist-info/METADATA", f"Name: {name}\nVersion: 1.0\n")
        if engines:
            lines = "".join(f"{engine} = {name}:Engine\n" for engine in engines)
            archive.writestr(
                f"{name}-1.0.dist-info/entry_points.txt",
                f"[console_scripts]\n{name} = {name}:main\n\n[{ENGINE_GROUP}]\n{lines}",
            )
    return wheel


def test_dependencies_registering_no_engine_pass(tmp_path: Path) -> None:
    plain = _source_package(
        tmp_path, "plain", extra='\n[project.entry-points."other.group"]\nx = "plain:X"\n'
    )
    wheel = _built_wheel(tmp_path, "wheelish")

    refuse_dependency_engines_static(
        [plain, f"./{wheel.name}", "numpy==2.0", "missing-pkg @ file:///nowhere/at/all"],
        tmp_path,
    )


def test_a_local_path_registering_an_engine_is_refused_toward_the_declaration(
    tmp_path: Path,
) -> None:
    entry = _source_package(tmp_path, "tao", engines=("tao", "tao_fast"))

    with pytest.raises(BuildProfileError) as refused:
        refuse_dependency_engines_static(["numpy==2.0", entry], tmp_path)

    message = str(refused.value)
    assert f"{entry!r} (engine 'tao', 'tao_fast')" in message
    assert f"declare the package in facility/{DECLARATION_FILE}" in message
    assert "numpy" not in message


@pytest.mark.parametrize("spelling", ["./{name}", "eng @ file://{path}"])
def test_a_wheel_registering_an_engine_is_refused(tmp_path: Path, spelling: str) -> None:
    wheel = _built_wheel(tmp_path, "eng", engines=("eng",))
    entry = spelling.format(name=wheel.name, path=wheel)

    with pytest.raises(BuildProfileError) as refused:
        refuse_dependency_engines_static([entry], tmp_path)

    assert f"{entry!r} (engine 'eng')" in str(refused.value)
    assert f"facility/{DECLARATION_FILE}" in str(refused.value)


def test_a_setup_py_only_dependency_is_refused_by_name_with_the_remedy_to_declare_it(
    tmp_path: Path,
) -> None:
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "setup.py").write_text("raise SystemExit('never run on the host')\n")

    with pytest.raises(BuildProfileError) as refused:
        refuse_dependency_engines_static(["./legacy"], tmp_path)

    message = str(refused.value)
    assert "dependencies './legacy'" in message
    assert "build code" in message
    assert f"Declare the package in facility/{DECLARATION_FILE}" in message


def test_dynamic_entry_points_are_refused_as_unreadable(tmp_path: Path) -> None:
    entry = _source_package(tmp_path, "dyn", extra='dynamic = ["entry-points"]\n')

    with pytest.raises(BuildProfileError) as refused:
        refuse_dependency_engines_static([entry], tmp_path)

    assert f"dependencies {entry!r}: whether the package registers" in str(refused.value)


def test_every_offending_entry_is_named_in_one_refusal(tmp_path: Path) -> None:
    first = _source_package(tmp_path, "one", engines=("one",))
    second = _source_package(tmp_path, "two", engines=("two",))
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "setup.py").write_text("")

    with pytest.raises(BuildProfileError) as refused:
        refuse_dependency_engines_static([first, second, "./old"], tmp_path)

    message = str(refused.value)
    assert all(f"{entry!r}" in message for entry in (first, second, "./old"))
