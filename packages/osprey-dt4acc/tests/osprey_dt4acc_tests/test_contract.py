"""``osprey_dt4acc.engine`` against the engine contract it states.

The module satisfies :class:`~osprey_connectors.simulation.engines.EnginePlugin`
and states exactly the optional names below: no more, so the facility build
never calls a function the engine does not mean to answer, and no fewer. Each
contract function the module states is exercised by another test module of
this suite. Every public name a module of the package lists in ``__all__``
exists on it.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil

import pytest

import osprey_dt4acc
from osprey_connectors.simulation.engines import OPTIONAL_NAMES, TIME_CONTRACT, EnginePlugin
from osprey_dt4acc import engine
from osprey_dt4acc.model import NoClosedOrbit, RequestRefused
from osprey_dt4acc_tests._harness._paths import PACKAGE_SRC, TESTS_ROOT

#: The functions every plug-in states (``EnginePlugin``).
REQUIRED = ("locate", "prepare", "start_values", "describe", "build")

#: The optional functions the engine states.
OPTIONAL_FUNCTIONS = (
    "deck_length",
    "element_index",
    "error_text",
    "error_variables",
    "polynomial_kicks",
    "response_matrix",
    "undefined",
)

#: The optional values the engine states.
OPTIONAL_VALUES = ("REFUSAL_ERRORS", "SOLVE_ERRORS", "deck_format")


def test_the_engine_satisfies_the_plugin_protocol() -> None:
    assert isinstance(engine, EnginePlugin)
    for name in REQUIRED:
        assert callable(getattr(engine, name)), name


def test_the_engine_states_exactly_the_optional_names_it_answers() -> None:
    stated = {name for name in OPTIONAL_NAMES if hasattr(engine, name)}
    assert stated == {*OPTIONAL_FUNCTIONS, *OPTIONAL_VALUES}
    for name in OPTIONAL_FUNCTIONS:
        assert callable(getattr(engine, name)), name


def test_the_engine_is_not_time_driven() -> None:
    assert not any(hasattr(engine, name) for name in TIME_CONTRACT)


def test_every_contract_name_is_public() -> None:
    assert {*REQUIRED, *OPTIONAL_FUNCTIONS, *OPTIONAL_VALUES} <= set(engine.__all__)


def test_the_error_tuples_name_the_engines_own_errors() -> None:
    assert engine.SOLVE_ERRORS == (NoClosedOrbit,)
    assert engine.REFUSAL_ERRORS == (RequestRefused,)
    assert engine.NoClosedOrbit is NoClosedOrbit
    assert engine.RequestRefused is RequestRefused
    assert issubclass(RequestRefused, ValueError)
    assert not issubclass(NoClosedOrbit, RequestRefused)
    assert not issubclass(RequestRefused, NoClosedOrbit)


def test_the_engine_names_itself_and_its_solve() -> None:
    assert engine.ENGINE == "dt4acc"
    assert engine.SOLVE == "periodic"


def test_response_matrix_takes_the_contract_arguments_and_kind() -> None:
    parameters = inspect.signature(engine.response_matrix).parameters
    assert list(parameters)[:5] == ["deck", "wiring", "settings", "correctors", "step"]
    assert parameters["kind"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["kind"].default == "orbit"


def _calls_engine_function(source: str, name: str) -> bool:
    """Whether *source* calls the engine's own *name*.

    A call counts when it goes through a package module the file imports from
    ``osprey_dt4acc`` (``engine.build(...)``, ``deck.locate(...)``), or is a
    bare call of the name the file imports from one; in both cases the object
    reached must be the engine module's function, so a same-named method of
    another object (``model.undefined()``) does not count.
    """
    function = getattr(engine, name)
    modules: set[str] = set()
    functions: set[str] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        if node.module != "osprey_dt4acc" and not node.module.startswith("osprey_dt4acc."):
            continue
        for alias in node.names:
            if node.module == "osprey_dt4acc":
                target = importlib.import_module(f"osprey_dt4acc.{alias.name}")
                if getattr(target, name, None) is function:
                    modules.add(alias.asname or alias.name)
            elif getattr(importlib.import_module(node.module), alias.name, None) is function:
                functions.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        if (
            isinstance(called, ast.Attribute)
            and called.attr == name
            and isinstance(called.value, ast.Name)
            and called.value.id in modules
        ):
            return True
        if isinstance(called, ast.Name) and called.id in functions:
            return True
    return False


@pytest.mark.parametrize("name", [*REQUIRED, *OPTIONAL_FUNCTIONS])
def test_each_contract_function_has_a_unit_test(name: str) -> None:
    here = TESTS_ROOT / "osprey_dt4acc_tests" / "test_contract.py"
    callers = [
        path.name
        for path in sorted((TESTS_ROOT / "osprey_dt4acc_tests").glob("test_*.py"))
        if path != here and _calls_engine_function(path.read_text(encoding="utf-8"), name)
    ]
    assert callers, f"no test module of the suite calls the engine's {name}"


def test_a_same_named_method_of_another_object_is_not_a_call_of_the_engine_function() -> None:
    method_only = "from osprey_dt4acc import engine\n\nmodel.undefined()\n"
    through_engine = "from osprey_dt4acc import engine\n\nengine.undefined(model)\n"
    imported = "from osprey_dt4acc.engine import undefined\n\nundefined(model)\n"

    assert not _calls_engine_function(method_only, "undefined")
    assert _calls_engine_function(through_engine, "undefined")
    assert _calls_engine_function(imported, "undefined")


def _modules() -> list[str]:
    return ["osprey_dt4acc"] + [
        info.name for info in pkgutil.walk_packages(osprey_dt4acc.__path__, "osprey_dt4acc.")
    ]


@pytest.mark.parametrize("module", _modules())
def test_every_listed_name_exists_and_the_list_is_literal(module: str) -> None:
    loaded = importlib.import_module(module)
    path = PACKAGE_SRC.joinpath(*module.split("."))
    path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (listed,) = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    ]
    assert isinstance(listed, (ast.List, ast.Tuple))
    names = [
        item.value
        for item in listed.elts
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    ]
    assert names == list(loaded.__all__)
    assert len(set(names)) == len(names)
    for name in names:
        assert hasattr(loaded, name), f"{module}.{name}"
