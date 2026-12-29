"""The one place this package imports dt4acc-lib.

dt4acc-lib is GPL-3.0 and is not a dependency of the package: a machine that
runs the engine declares it in ``simulation/engines.yaml`` beside the engine
package, and every other module of the package imports where it is absent.
Code that solves calls :func:`load` for the library and :func:`run` for the
result of one of its coroutines.
"""

from __future__ import annotations

import importlib
from collections.abc import Coroutine
from importlib import metadata
from types import ModuleType
from typing import Any, TypeVar

from osprey_facility.errors import FacilityBuildError

__all__ = ["DISTRIBUTION", "ENGINE", "MODULE", "TESTED_VERSION", "load", "run"]

#: The engine's name in the ``osprey_connectors.simulation.engines`` group, and
#: the record a library stop names.
ENGINE = "dt4acc"

#: The distribution name of dt4acc-lib, as a requirement line names it.
DISTRIBUTION = "dt4acc-lib"

#: The module dt4acc-lib installs.
MODULE = "dt4acc_lib"

#: The one dt4acc-lib version the engine is tested with and accepts.
TESTED_VERSION = "2.0.0a1"

_REQUIREMENT = f"{DISTRIBUTION}=={TESTED_VERSION}"

_T = TypeVar("_T")


def load() -> ModuleType:
    """The ``dt4acc_lib`` module, at the version the engine is tested with.

    Returns:
        The imported ``dt4acc_lib`` module.

    Raises:
        FacilityBuildError: ``engine-missing`` when dt4acc-lib is not installed,
            naming the ``requirement`` line to add to ``simulation/engines.yaml``;
            ``engine-invalid`` when another version is installed, naming both.
        ImportError: dt4acc-lib is installed but one of its own imports fails.
    """
    try:
        module = importlib.import_module(MODULE)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".", 1)[0] != MODULE:
            raise
        raise FacilityBuildError(
            "engine-missing",
            ENGINE,
            [],
            f"add `- requirement: {_REQUIREMENT}` under `packages:` in simulation/engines.yaml",
            record_kind="engine",
            detail=f"the dt4acc engine solves with {DISTRIBUTION}, which is not installed here",
        ) from error
    installed = _installed_version()
    if installed != TESTED_VERSION:
        found = "an unversioned copy" if installed is None else f"version {installed}"
        raise FacilityBuildError(
            "engine-invalid",
            ENGINE,
            [],
            f"declare `- requirement: {_REQUIREMENT}` in simulation/engines.yaml",
            record_kind="engine",
            detail=(
                f"the dt4acc engine is tested with {DISTRIBUTION} {TESTED_VERSION}"
                f" and {found} is installed"
            ),
        )
    return module


def run(coroutine: Coroutine[Any, Any, _T]) -> _T:
    """The result of a dt4acc-lib coroutine, driven without an event loop.

    dt4acc-lib declares its backend calls ``async`` but does all their work
    synchronously, so one ``send`` finishes them. No event loop is started: the
    caller may already be inside one.

    Args:
        coroutine: A coroutine returned by a dt4acc-lib call.

    Returns:
        The coroutine's result.

    Raises:
        RuntimeError: The coroutine suspended; it is closed first.
        Exception: Whatever the coroutine raises, unchanged.
    """
    try:
        coroutine.send(None)
    except StopIteration as done:
        result: _T = done.value
        return result
    coroutine.close()
    raise RuntimeError(
        f"a {DISTRIBUTION} call suspended; the dt4acc engine drives it without an event loop"
    )


def _installed_version() -> str | None:
    """The installed dt4acc-lib version, or ``None`` when it has no metadata."""
    try:
        return metadata.version(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return None
