"""The imports a file makes that the installed OSPREY does not have."""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import pytest

from osprey.apps.boundary import MissingImport, missing_imports


def _file(tmp_path: Path, source: str, name: str = "tool.py") -> Path:
    path = tmp_path / name
    path.write_text(source)
    return path


def _missing(tmp_path: Path, source: str) -> list[tuple[int, str, str | None]]:
    """The findings of one file, without the file."""
    return [(m.line, m.module, m.name) for m in missing_imports([_file(tmp_path, source)])]


@pytest.fixture
def framework_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Add a module to ``osprey_connectors`` for one test and return its dotted name."""
    import osprey_connectors

    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.setattr(osprey_connectors, "__path__", [*osprey_connectors.__path__, str(site)])

    def add(name: str, source: str) -> str:
        (site / f"{name}.py").write_text(source)
        # Setting before deleting records both the entry and the attribute an import
        # leaves behind, so the test's end removes them.
        monkeypatch.setitem(sys.modules, f"osprey_connectors.{name}", None)
        monkeypatch.delitem(sys.modules, f"osprey_connectors.{name}")
        monkeypatch.setattr(osprey_connectors, name, None, raising=False)
        monkeypatch.delattr(osprey_connectors, name)
        return f"osprey_connectors.{name}"

    return add


# --- what is reported --------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "module"),
    [
        ("import osprey.absent_module", "osprey.absent_module"),
        ("import osprey.absent_package.state as state", "osprey.absent_package.state"),
        ("from osprey_facility.absent_module import x", "osprey_facility.absent_module"),
        ("from osprey_connectors.absent_module import *", "osprey_connectors.absent_module"),
        ("def f():\n    import osprey.absent_module", "osprey.absent_module"),
    ],
)
def test_a_missing_module_is_reported(tmp_path: Path, source: str, module: str) -> None:
    [(_, found, name)] = _missing(tmp_path, source)

    assert (found, name) == (module, None)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("osprey", "absent_name"),
        ("osprey.apps.boundary", "absent_name"),
        ("osprey_connectors.config", "absent_name"),
        ("osprey_facility.kinds", "absent_name"),
    ],
)
def test_a_missing_name_is_reported(tmp_path: Path, module: str, name: str) -> None:
    assert _missing(tmp_path, f"from {module} import {name}") == [(1, module, name)]


def test_a_missing_module_is_reported_once_per_statement(tmp_path: Path) -> None:
    source = "from osprey.absent_module import a, b\nfrom osprey.absent_module import c\n"

    assert _missing(tmp_path, source) == [
        (1, "osprey.absent_module", None),
        (2, "osprey.absent_module", None),
    ]


def test_only_the_missing_name_of_a_mixed_import_is_reported(tmp_path: Path) -> None:
    source = "from osprey.apps.boundary import check_package, absent_name"

    assert _missing(tmp_path, source) == [(1, "osprey.apps.boundary", "absent_name")]


def test_findings_come_by_file_and_in_source_order(tmp_path: Path) -> None:
    first = _file(
        tmp_path, "def f():\n    import osprey.absent_a\nimport osprey.absent_b\n", "first.py"
    )
    second = _file(tmp_path, "import osprey.absent_a\n", "second.py")

    assert missing_imports([second, first]) == [
        MissingImport(second, 1, "osprey.absent_a", None),
        MissingImport(first, 2, "osprey.absent_a", None),
        MissingImport(first, 3, "osprey.absent_b", None),
    ]


# --- what is there, or is not OSPREY's -----------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "import osprey, osprey_connectors.config",
        "from osprey.apps.boundary import check_package, _Resolver",
        "from osprey.apps import boundary",
        "from osprey.apps.boundary import *",
        "import numpy_that_is_absent",
        "from numpy import absent_name",
        "import osprey_plugin_of_a_facility",
        "from . import absent_sibling",
        "from .osprey import absent_name",
    ],
)
def test_nothing_is_reported(tmp_path: Path, source: str) -> None:
    assert _missing(tmp_path, source) == []


def test_a_file_is_parsed_and_never_imported(tmp_path: Path) -> None:
    source = "raise SystemExit('imported')\nimport osprey.absent_module\n"

    assert _missing(tmp_path, source) == [(2, "osprey.absent_module", None)]


def test_a_module_with_getattr_answers_for_its_own_names(tmp_path: Path, framework_module) -> None:
    module = framework_module(
        "lazy_names",
        "def __getattr__(name):\n"
        "    if name == 'lazy':\n"
        "        return 1\n"
        "    raise AttributeError(name)\n",
    )

    assert _missing(tmp_path, f"from {module} import lazy, absent_name") == [
        (1, module, "absent_name")
    ]


# --- what cannot be told -------------------------------------------------------------


@pytest.mark.parametrize("error", ["RuntimeError('x')", "ModuleNotFoundError('x', name='x')"])
def test_a_module_that_fails_to_import_is_passed_over(
    tmp_path: Path, framework_module, error: str
) -> None:
    module = framework_module("broken_module", f"raise {error}\n")

    assert _missing(tmp_path, f"from {module} import anything\nimport {module}\n") == []


@pytest.mark.parametrize(
    "error", ["ModuleNotFoundError('x', name='x')", "ImportError('x')", "RuntimeError('x')"]
)
def test_a_getattr_that_fails_is_passed_over(tmp_path: Path, framework_module, error: str) -> None:
    module = framework_module("broken_getattr", f"def __getattr__(name):\n    raise {error}\n")

    assert _missing(tmp_path, f"from {module} import anything") == []


@pytest.mark.parametrize("content", [b"def broken(:\n", b"x = 1\x00\n", b"\xff\xfe\n"])
def test_a_file_that_does_not_parse_is_passed_over(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.py"
    path.write_bytes(content)

    assert missing_imports([path, tmp_path / "not_there.py"]) == []


# --- guarded imports -----------------------------------------------------------------


@pytest.mark.parametrize(
    "caught",
    [
        "except ImportError:",
        "except ModuleNotFoundError as exc:",
        "except (KeyError, ImportError):",
        "except builtins.ImportError:",
        "except Exception:",
        "except BaseException:",
        "except:",
        "except KeyError:\n    pass\nexcept ImportError:",
        "except* ImportError:",
    ],
)
def test_a_guarded_import_is_passed_over(tmp_path: Path, caught: str) -> None:
    source = f"try:\n    from osprey.absent_module import x\n{caught}\n    x = None\n"

    assert _missing(tmp_path, source) == []


def test_the_fallback_of_a_guarded_import_is_passed_over(tmp_path: Path) -> None:
    source = (
        "try:\n"
        "    from osprey.apps import boundary\n"
        "except ImportError:\n"
        "    from osprey.absent_module import boundary\n"
    )

    assert _missing(tmp_path, source) == []


@pytest.mark.parametrize("caught", ["except KeyError:", "except (KeyError, ValueError):", None])
def test_a_try_that_lets_an_import_error_through_guards_nothing(
    tmp_path: Path, caught: str | None
) -> None:
    source = f"try:\n    import osprey.absent_module\n{caught or 'finally:'}\n    pass\n"

    assert _missing(tmp_path, source) == [(2, "osprey.absent_module", None)]


# --- silence -------------------------------------------------------------------------


def test_nothing_an_import_logs_or_warns_reaches_the_user(
    tmp_path: Path, framework_module, caplog: pytest.LogCaptureFixture
) -> None:
    module = framework_module(
        "noisy_module",
        "import logging, warnings\n"
        "logging.getLogger('noisy').warning('Config file not found')\n"
        "warnings.warn('noisy')\n",
    )
    source = f"PATTERN = '\\d'\nfrom {module} import absent_name\n"
    before = logging.root.manager.disable

    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        assert _missing(tmp_path, source) == [(2, module, "absent_name")]

    assert warned == []
    assert caplog.records == []
    assert logging.root.manager.disable == before
