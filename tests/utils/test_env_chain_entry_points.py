"""Only process entry points load the env chain into ``os.environ``.

:func:`osprey_connectors.config.load_project_dotenv` applies a chain with
override, and ``ConfigBuilder`` calls it unless built with ``load_env=False``.
Library code that did either loaded the chain of whatever directory the process
stood in and left it in the caller's environment: an in-process ``osprey build``
gave a test process its working directory's ``.env.shared``. These checks read
the source, so a new library caller fails here instead of in someone's session.

* ``load_project_dotenv`` is called only from the modules in
  :data:`ENTRY_POINTS`, each of which is a process entry point or a verb that
  moves into the repository it operates on.
* Every ``ConfigBuilder(...)`` outside ``osprey_connectors.config`` passes
  ``load_env=False``. The one builder that loads the chain is the process's own
  default config, inside that module.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Source trees that ship code.
SOURCE_TREES = (ROOT / "src", *sorted((ROOT / "packages").glob("*/src")))

#: The home of the loader and of the process's default config.
CONFIG_MODULE = ROOT / "packages/osprey-connectors/src/osprey_connectors/config.py"

#: Modules allowed to call ``load_project_dotenv``, and why each is an entry point.
ENTRY_POINTS = {
    # The CLI's root group, before any subcommand runs.
    "src/osprey/cli/main.py",
    # `up`, `restart` and `down`, once they have moved into the repository.
    "src/osprey/cli/deploy_cmd.py",
    # The `users` verbs, once they have moved into the repository.
    "src/osprey/cli/users_cmd.py",
    # The web terminal server, at start-up.
    "src/osprey/interfaces/web_terminal/app.py",
    # The panel-library push verbs, a process of their own.
    "src/osprey/integrations/canopy/push/deployment.py",
    # ConfigBuilder(load_env=True), for the process's own config.
    "packages/osprey-connectors/src/osprey_connectors/config.py",
}


def _modules() -> Iterator[tuple[str, ast.Module]]:
    for tree in SOURCE_TREES:
        for path in sorted(tree.rglob("*.py")):
            yield path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _called_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _calls(module: ast.Module, name: str) -> Iterator[ast.Call]:
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and _called_name(node) == name:
            yield node


def test_only_entry_points_load_the_env_chain() -> None:
    callers = sorted(
        f"{path}:{call.lineno}"
        for path, module in _modules()
        if path not in ENTRY_POINTS
        for call in _calls(module, "load_project_dotenv")
    )

    assert callers == [], (
        "load_project_dotenv() is for process entry points only; read a config with "
        "load_project_config() or ConfigBuilder(..., load_env=False) instead"
    )


def test_every_library_config_builder_leaves_the_environment_alone() -> None:
    config_module = CONFIG_MODULE.relative_to(ROOT).as_posix()

    def loads_env(call: ast.Call) -> bool:
        for keyword in call.keywords:
            if keyword.arg == "load_env":
                return not (
                    isinstance(keyword.value, ast.Constant) and keyword.value.value is False
                )
        return True

    callers = sorted(
        f"{path}:{call.lineno}"
        for path, module in _modules()
        if path != config_module
        for call in _calls(module, "ConfigBuilder")
        if loads_env(call)
    )

    assert callers == [], (
        "ConfigBuilder() loads the working directory's env chain into os.environ; "
        "library code passes load_env=False or calls load_project_config()"
    )


def test_the_entry_point_list_names_no_module_that_is_gone() -> None:
    assert sorted(name for name in ENTRY_POINTS if not (ROOT / name).is_file()) == []
