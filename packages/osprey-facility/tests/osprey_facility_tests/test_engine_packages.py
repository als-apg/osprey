"""The engine declaration, ``simulation/engines.yaml``: its schema and static refusals.

A facility tree declares the engine packages its models run on: a source
directory in the tree, a wheel in the tree, or an exact pin. ``read_declaration``
validates the file and refuses every static defect naming the file, the entry
and a remedy; ``enumerate_engine_inputs`` lists the declared files without
validating, for fingerprint consumers that must never raise.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path, PurePosixPath

import pytest

from osprey_facility import source_tree
from osprey_facility.engine_packages import (
    DECLARATION_FILE,
    DECLARATION_SLOT,
    DeclaredPackage,
    EngineDeclaration,
    enumerate_engine_inputs,
    read_declaration,
    with_engine_paths,
)
from osprey_facility.errors import FacilityBuildError
from osprey_facility.roots import FacilityRoots, is_machine_entry

SHOWN = "facility/simulation/engines.yaml"


def _declare(root: Path, text: str) -> Path:
    target = root / "simulation" / "engines.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def _source_package(root: Path, rel: str, marker: str = "pyproject.toml") -> Path:
    where = root / rel
    (where / "src" / "eng").mkdir(parents=True)
    (where / marker).write_text("[project]\nname = 'eng'\n")
    (where / "src" / "eng" / "__init__.py").write_text("X = 1\n")
    return where


def _wheel(root: Path, rel: str, payload: bytes = b"PK wheel") -> Path:
    where = root / rel
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_bytes(payload)
    return where


def _refusal(root: Path) -> FacilityBuildError:
    with pytest.raises(FacilityBuildError) as caught:
        read_declaration(root)
    return caught.value


# --- the slot --------------------------------------------------------------------------


def test_the_slot_is_a_machine_fact_at_simulation_engines_yaml() -> None:
    assert DECLARATION_SLOT == "engine_packages"
    row = source_tree.slot(DECLARATION_SLOT)
    assert row.kind == source_tree.FILE
    assert not row.content
    assert DECLARATION_FILE == source_tree.path(DECLARATION_SLOT) == "simulation/engines.yaml"


# --- accepted declarations ---------------------------------------------------------------


def test_no_file_declares_nothing(tmp_path: Path) -> None:
    assert read_declaration(tmp_path) is None
    assert enumerate_engine_inputs(tmp_path) == ()


def test_every_form_is_read_in_order(tmp_path: Path) -> None:
    _source_package(tmp_path, "engines/tao")
    _source_package(tmp_path, "engines/legacy", marker="setup.py")
    _wheel(tmp_path, "wheels/eng-1.0-py3-none-any.whl")
    _declare(
        tmp_path,
        "packages:\n"
        "  - path: engines/tao\n"
        "    system:\n"
        "      build: [gfortran, libopenblas-dev]\n"
        "      run: [libgfortran5]\n"
        "  - path: engines/legacy\n"
        "  - wheel: wheels/eng-1.0-py3-none-any.whl\n"
        "  - requirement: pytao==0.4.1\n",
    )
    declaration = read_declaration(tmp_path)
    assert isinstance(declaration, EngineDeclaration)
    assert declaration.root == tmp_path
    assert declaration.source == "simulation/engines.yaml"
    assert declaration.packages == (
        DeclaredPackage(
            "path",
            "engines/tao",
            system_build=("gfortran", "libopenblas-dev"),
            system_run=("libgfortran5",),
        ),
        DeclaredPackage("path", "engines/legacy"),
        DeclaredPackage("wheel", "wheels/eng-1.0-py3-none-any.whl"),
        DeclaredPackage("requirement", "pytao==0.4.1"),
    )


def test_the_declaration_is_frozen(tmp_path: Path) -> None:
    _declare(tmp_path, "packages:\n  - requirement: a==1\n")
    declaration = read_declaration(tmp_path)
    assert declaration is not None
    with pytest.raises(dataclasses.FrozenInstanceError):
        declaration.source = "x"  # type: ignore[misc]


def test_a_requirement_with_extras_is_an_exact_pin(tmp_path: Path) -> None:
    _declare(tmp_path, "packages:\n  - requirement: 'eng[fast]==2.0.1'\n")
    declaration = read_declaration(tmp_path)
    assert declaration is not None
    assert declaration.packages[0].spec == "eng[fast]==2.0.1"


def test_inputs_name_the_file_and_every_path_and_wheel(tmp_path: Path) -> None:
    _source_package(tmp_path, "engines/tao")
    _wheel(tmp_path, "wheels/eng-1.0-py3-none-any.whl")
    _declare(
        tmp_path,
        "packages:\n"
        "  - path: engines/tao\n"
        "  - requirement: a==1\n"
        "  - wheel: wheels/eng-1.0-py3-none-any.whl\n",
    )
    declaration = read_declaration(tmp_path)
    assert declaration is not None
    expected = (
        ("simulation/engines.yaml", tmp_path / "simulation/engines.yaml"),
        ("engines/tao", tmp_path / "engines/tao"),
        ("wheels/eng-1.0-py3-none-any.whl", tmp_path / "wheels/eng-1.0-py3-none-any.whl"),
    )
    assert declaration.inputs() == expected
    assert enumerate_engine_inputs(tmp_path) == expected


# --- the digest ---------------------------------------------------------------------------


def _digest_tree(root: Path) -> EngineDeclaration:
    _source_package(root, "engines/tao")
    _wheel(root, "wheels/eng-1.0-py3-none-any.whl")
    _declare(
        root,
        "packages:\n"
        "  - path: engines/tao\n"
        "  - wheel: wheels/eng-1.0-py3-none-any.whl\n"
        "  - requirement: a==1\n",
    )
    declaration = read_declaration(root)
    assert declaration is not None
    return declaration


def test_the_digest_is_stable_across_trees(tmp_path: Path) -> None:
    one = _digest_tree(tmp_path / "one")
    two = _digest_tree(tmp_path / "two")
    assert one.digest() == two.digest()
    assert len(one.digest()) == 64


def test_the_digest_ignores_vcs_metadata_and_bytecode(tmp_path: Path) -> None:
    declaration = _digest_tree(tmp_path)
    before = declaration.digest()
    (tmp_path / "engines/tao/.git").mkdir()
    (tmp_path / "engines/tao/.git/HEAD").write_text("ref")
    (tmp_path / "engines/tao/src/eng/__pycache__").mkdir()
    (tmp_path / "engines/tao/src/eng/__pycache__/x.pyc").write_bytes(b"\0")
    assert declaration.digest() == before


@pytest.mark.parametrize(
    "change",
    [
        lambda root: (root / "engines/tao/src/eng/__init__.py").write_text("X = 2\n"),
        lambda root: (root / "engines/tao/src/eng/new.py").write_text(""),
        lambda root: (root / "wheels/eng-1.0-py3-none-any.whl").write_bytes(b"other"),
    ],
)
def test_the_digest_moves_with_declared_content(tmp_path: Path, change) -> None:
    declaration = _digest_tree(tmp_path)
    before = declaration.digest()
    change(tmp_path)
    assert declaration.digest() != before


def test_the_digest_moves_with_the_pins_and_the_cutoff(tmp_path: Path) -> None:
    declaration = _digest_tree(tmp_path)
    repinned = dataclasses.replace(
        declaration,
        packages=(*declaration.packages[:2], DeclaredPackage("requirement", "a==2")),
    )
    assert repinned.digest() != declaration.digest()
    assert declaration.digest(cutoff="2026-11-27T00:00:00Z") != declaration.digest()
    assert declaration.digest(cutoff="2026-11-27T00:00:00Z") == declaration.digest(
        cutoff="2026-11-27T00:00:00Z"
    )


# --- static refusals ----------------------------------------------------------------------


def _assert_names(error: FacilityBuildError, entry: str, *words: str) -> None:
    text = str(error)
    assert error.kind == "source-invalid"
    assert error.record_kind == "engine-package"
    assert error.record_id == entry
    assert SHOWN in text, text
    assert entry in text, text
    assert "fix: " in text and error.remedy, text
    assert error.sources and error.sources[0].endswith("simulation/engines.yaml")
    for word in words:
        assert word in text, text


@pytest.mark.parametrize(
    ("text", "entry", "words"),
    [
        pytest.param(
            "packages:\n  - path: engines/absent\n",
            "packages[0]",
            ("engines/absent", "does not exist"),
            id="a_missing_path",
        ),
        pytest.param(
            "packages:\n  - requirement: a==1\n  - system: {run: [libx]}\n",
            "packages[1]",
            ("path", "wheel", "requirement"),
            id="an_entry_with_no_form",
        ),
        pytest.param(
            "packages:\n  - requirement: 'not a == pin ]'\n",
            "packages[0]",
            ("==",),
            id="an_unparseable_requirement",
        ),
        pytest.param(
            "packages:\n  - wheel: wheels/eng-1.0-py3-none-any.whl\n",
            "packages[0]",
            ("does not exist",),
            id="a_missing_wheel",
        ),
        pytest.param(
            "packages:\n  - requirement: a==1\n    url: x\n",
            "packages[0]",
            ("url",),
            id="an_unknown_entry_key",
        ),
        pytest.param(
            "packages:\n  - a==1\n",
            "packages[0]",
            ("mapping",),
            id="an_entry_that_is_not_a_mapping",
        ),
        pytest.param(
            "packages:\n  - requirement: a==1\n  - requirement: a==1\n  - path: x\n",
            "packages[2]",
            (),
            id="the_first_defect_names_its_entry",
        ),
    ],
)
def test_a_malformed_entry_is_refused(
    tmp_path: Path, text: str, entry: str, words: tuple[str, ...]
) -> None:
    _declare(tmp_path, text)
    _assert_names(_refusal(tmp_path), entry, *words)


def test_a_path_that_is_not_a_python_package_is_refused(tmp_path: Path) -> None:
    (tmp_path / "engines/bare").mkdir(parents=True)
    _declare(tmp_path, "packages:\n  - path: engines/bare\n")
    _assert_names(_refusal(tmp_path), "packages[0]", "pyproject.toml", "setup.py")


@pytest.mark.parametrize(
    ("form", "rel", "word"),
    [
        pytest.param("path", "engines/file.py", "not a directory", id="a_path_that_is_a_file"),
        pytest.param("wheel", "wheels/eng-1.0.tar.gz", ".whl", id="a_wheel_that_is_not_a_whl"),
    ],
)
def test_a_file_of_the_wrong_kind_is_refused(
    tmp_path: Path, form: str, rel: str, word: str
) -> None:
    _wheel(tmp_path, rel)
    _declare(tmp_path, f"packages:\n  - {form}: {rel}\n")
    _assert_names(_refusal(tmp_path), "packages[0]", word)


@pytest.mark.parametrize("spec", ["../outside", "/abs/engine"])
def test_a_path_outside_the_root_is_refused(tmp_path: Path, spec: str) -> None:
    root = tmp_path / "facility"
    root.mkdir()
    _source_package(tmp_path, "outside")
    _declare(root, f"packages:\n  - path: {spec}\n")
    _assert_names(_refusal(root), "packages[0]", "outside the facility tree")


def test_a_symlink_out_of_the_root_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "facility"
    root.mkdir()
    outside = _source_package(tmp_path, "outside")
    (root / "engines").mkdir()
    os.symlink(outside, root / "engines/linked")
    _declare(root, "packages:\n  - path: engines/linked\n")
    _assert_names(_refusal(root), "packages[0]", "outside the facility tree")


def test_a_symlinked_wheel_out_of_the_root_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "facility"
    root.mkdir()
    outside = _wheel(tmp_path, "eng-1.0-py3-none-any.whl")
    (root / "wheels").mkdir()
    os.symlink(outside, root / "wheels/eng-1.0-py3-none-any.whl")
    _declare(root, "packages:\n  - wheel: wheels/eng-1.0-py3-none-any.whl\n")
    _assert_names(_refusal(root), "packages[0]", "outside the facility tree")


def test_an_entry_with_two_forms_is_refused(tmp_path: Path) -> None:
    _source_package(tmp_path, "engines/tao")
    _declare(tmp_path, "packages:\n  - path: engines/tao\n    requirement: a==1\n")
    _assert_names(_refusal(tmp_path), "packages[0]", "exactly one")


@pytest.mark.parametrize("pin", ["a>=1", "a~=1.0", "a", "a==1.*", "a===1", "a==1,!=2", "a!=1"])
def test_a_requirement_that_is_not_one_exact_pin_is_refused(tmp_path: Path, pin: str) -> None:
    _declare(tmp_path, f"packages:\n  - requirement: '{pin}'\n")
    _assert_names(_refusal(tmp_path), "packages[0]", "==")


@pytest.mark.parametrize(
    "pin",
    [
        "eng @ https://example.org/eng-1.0-py3-none-any.whl",
        "eng @ git+https://example.org/eng.git@v1",
        "git+https://example.org/eng.git",
        "https://example.org/eng-1.0.tar.gz",
    ],
)
def test_a_url_or_vcs_requirement_is_refused(tmp_path: Path, pin: str) -> None:
    _declare(tmp_path, f"packages:\n  - requirement: '{pin}'\n")
    _assert_names(_refusal(tmp_path), "packages[0]", "URL")


def test_a_wheel_that_is_a_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "wheels/eng-1.0-py3-none-any.whl").mkdir(parents=True)
    _declare(tmp_path, "packages:\n  - wheel: wheels/eng-1.0-py3-none-any.whl\n")
    _assert_names(_refusal(tmp_path), "packages[0]", "not a file")


@pytest.mark.parametrize(
    ("system", "words"),
    [
        ("[gfortran]", ("system",)),
        ("{build: gfortran}", ("system.build",)),
        ("{run: [1]}", ("system.run",)),
        ("{run: ['bad name']}", ("system.run", "bad name")),
        ("{run: ['-flag']}", ("system.run",)),
        ("{install: [gfortran]}", ("system", "install")),
    ],
)
def test_a_malformed_system_list_is_refused(
    tmp_path: Path, system: str, words: tuple[str, ...]
) -> None:
    _declare(tmp_path, f"packages:\n  - requirement: a==1\n    system: {system}\n")
    _assert_names(_refusal(tmp_path), "packages[0]", *words)


@pytest.mark.parametrize("form", ["path", "wheel", "requirement"])
def test_a_form_that_is_not_a_string_is_refused(tmp_path: Path, form: str) -> None:
    _declare(tmp_path, f"packages:\n  - {form}: [x]\n")
    _assert_names(_refusal(tmp_path), "packages[0]", form)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "packages: []\n",
        "packages: x\n",
        "- requirement: a==1\n",
        "packages: []\nmore: 1\n",
        pytest.param("packages: [\n", id="a_file_that_does_not_parse"),
    ],
)
def test_a_malformed_document_is_refused(tmp_path: Path, text: str) -> None:
    _declare(tmp_path, text)
    _assert_names(_refusal(tmp_path), "packages", "packages")


# --- enumeration never validates ------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "packages: [\n",
        "",
        "packages: x\n",
        "- 1\n",
        "packages:\n  - 3\n  - path: [x]\n  - requirement: 'a>=1'\n",
    ],
)
def test_enumeration_of_a_malformed_file_names_only_the_file(tmp_path: Path, text: str) -> None:
    _declare(tmp_path, text)
    assert enumerate_engine_inputs(tmp_path) == (
        ("simulation/engines.yaml", tmp_path / "simulation/engines.yaml"),
    )


def test_enumeration_lists_declared_files_that_do_not_validate(tmp_path: Path) -> None:
    _declare(
        tmp_path,
        "packages:\n"
        "  - path: engines/absent\n"
        "    wheel: two-forms.whl\n"
        "  - wheel: wheels/not-a-wheel.tgz\n"
        "  - path: ../outside\n"
        "  - path: /abs\n",
    )
    assert enumerate_engine_inputs(tmp_path) == (
        ("simulation/engines.yaml", tmp_path / "simulation/engines.yaml"),
        ("engines/absent", tmp_path / "engines/absent"),
        ("two-forms.whl", tmp_path / "two-forms.whl"),
        ("wheels/not-a-wheel.tgz", tmp_path / "wheels/not-a-wheel.tgz"),
    )


def test_enumeration_normalises_and_dedupes_paths(tmp_path: Path) -> None:
    _declare(tmp_path, "packages:\n  - path: ./engines/tao/\n  - path: engines/tao\n")
    assert enumerate_engine_inputs(tmp_path) == (
        ("simulation/engines.yaml", tmp_path / "simulation/engines.yaml"),
        ("engines/tao", tmp_path / "engines/tao"),
    )


# --- the roots carry the declared paths -------------------------------------------------


def test_with_engine_paths_fills_the_roots_from_the_machine_root(tmp_path: Path) -> None:
    machine = tmp_path / "machine"
    _declare(machine, "packages:\n  - path: engines/tao\n  - wheel: w/e-1-py3-none-any.whl\n")
    roots = with_engine_paths(FacilityRoots(machine=machine, content=tmp_path / "facility"))
    assert roots.engine_paths == (
        PurePosixPath("engines/tao"),
        PurePosixPath("w/e-1-py3-none-any.whl"),
    )
    assert not is_machine_entry(roots, PurePosixPath("engines/tao/src/eng/__init__.py"))
    assert not is_machine_entry(roots, PurePosixPath("w/e-1-py3-none-any.whl"))
    assert is_machine_entry(roots, PurePosixPath("simulation/engines.yaml"))


def test_with_engine_paths_leaves_an_undeclared_tree_alone(tmp_path: Path) -> None:
    roots = FacilityRoots.single(tmp_path)
    assert with_engine_paths(roots) == roots
