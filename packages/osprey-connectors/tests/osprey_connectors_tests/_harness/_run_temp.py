"""A run owns its temporary root; no other run touches it while it is in use.

Left to itself, pytest numbers every run's base temporary directory under the
shared ``{temproot}/pytest-of-<user>/`` and, when a run exits, deletes all but
the newest three entries there, along with any lock-less entry named
``pytest-*`` that is not a number. Two runs on one host would delete each
other's live trees. So the run gives itself a fresh directory as
``--basetemp`` before pytest's own temporary-path setup reads the option,
outside ``pytest-of-<user>`` and not named ``pytest-*``, in
``PYTEST_DEBUG_TEMPROOT`` or the system temp dir. An xdist run's workers each
get ``<root>/popen-gwN`` from their controller, so the whole run lives under
one root.

pytest never removes a given base temporary directory, so the run removes the
root it claimed itself, as ``tmp_path_retention_policy`` says: ``none`` always,
``failed`` after a green run, ``all`` never. A kept root is named once in the
terminal summary. A ``--basetemp`` the caller gives is used as is and never
removed.

A run that is red or killed leaves its root behind, so the next run to claim
one first removes the roots earlier runs left in the same place, once they are
older than ``OSPREY_TEST_ROOT_KEEP_DAYS`` (3 days unless set; 0 keeps them
all). Runs share a host, so age decides, never a count. A root's age is the
time since the newest change to it or to an entry directly in it: a serial run
makes its tests' directories in the root and a worker in ``popen-gwN``, so
either way a run in use changes one of the two with every test that asks for a
directory.

Both suites claim through :func:`claim` from their own ``pytest_configure``,
which runs ``tryfirst`` so the root is set before pytest reads ``--basetemp``;
a run that loads both conftests claims once. The release and the kept-root
line are this module's own hooks, registered once as a plugin. The release
wraps ``pytest_sessionfinish`` from the inside, so it reads the exit status
every conftest's ``pytest_sessionfinish`` has settled (the framework's turns a
relayed e2e refusal into a usage error) and runs before the terminal summary
that names a kept root.

Nothing here imports ``osprey`` or the framework's ``tests`` package.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import pytest

#: Prefix of every root a run claims.
ROOT_PREFIX = "osprey-tests-"

#: Line naming a root the run kept, followed by its path.
KEPT_LINE = "temporary files kept at"

#: Environment variable: days an earlier run's root stays unchanged before a run
#: removes it. 0 keeps every root.
KEEP_DAYS_KEY = "OSPREY_TEST_ROOT_KEEP_DAYS"

#: The days when the variable is not set.
KEEP_DAYS = 3.0

#: Name the release and summary hooks are registered under.
PLUGIN_NAME = "osprey-run-temp"

_OWNED_ROOT = pytest.StashKey[Path]()
_KEPT_ROOT = pytest.StashKey[Path]()
_REMOVED_LINE = pytest.StashKey[str]()


def claim(config: pytest.Config) -> None:
    """Give the run a fresh temporary root unless it was given one, once per run.

    An xdist worker is given ``<controller root>/popen-gwN`` by its controller
    and claims nothing. Registers this module's release and summary hooks.
    """
    if not config.pluginmanager.is_registered(sys.modules[__name__]):
        config.pluginmanager.register(sys.modules[__name__], PLUGIN_NAME)
    if _OWNED_ROOT in config.stash:
        return
    if config.option.basetemp or hasattr(config, "workerinput"):
        return
    temproot = os.environ.get("PYTEST_DEBUG_TEMPROOT") or tempfile.gettempdir()
    days = keep_days()
    removed = prune(Path(temproot), days)
    if removed:
        roots = "root" if removed == 1 else "roots"
        config.stash[_REMOVED_LINE] = (
            f"removed {removed} temporary {roots} of earlier runs, unchanged for {days:g} days"
        )
    root = Path(tempfile.mkdtemp(prefix=ROOT_PREFIX, dir=temproot)).resolve()
    config.option.basetemp = str(root)
    config.stash[_OWNED_ROOT] = root


def keep_days() -> float:
    """The days ``OSPREY_TEST_ROOT_KEEP_DAYS`` gives, or the default when it is not set."""
    text = os.environ.get(KEEP_DAYS_KEY)
    if text is None:
        return KEEP_DAYS
    with suppress(ValueError):
        days = float(text)
        if days >= 0:
            return days
    raise pytest.UsageError(f"{KEEP_DAYS_KEY} is a number of days, 0 or more, not {text!r}")


def prune(temproot: Path, days: float) -> int:
    """Remove the roots in *temproot* unchanged for more than *days*; how many went.

    0 days removes none. A root whose age cannot be read stays: another run may
    be working in it or removing it.
    """
    if not days:
        return 0
    oldest = time.time() - days * 86400
    removed = 0
    with suppress(OSError):
        for root in temproot.iterdir():
            if not root.name.startswith(ROOT_PREFIX) or root.is_symlink() or not root.is_dir():
                continue
            with suppress(OSError):
                if _last_change(root) < oldest:
                    _remove_tree(root)
                    removed += not root.exists()
    return removed


def _last_change(root: Path) -> float:
    """The newest modification time of *root* and the entries directly in it."""
    return max(path.lstat().st_mtime for path in (root, *root.iterdir()))


def _remove_tree(root: Path) -> None:
    """Remove *root*, write-protected folders included; what cannot be removed stays."""
    shutil.rmtree(root, ignore_errors=True)
    if not root.exists():
        return
    with suppress(OSError):
        root.chmod(0o700)
    for folder, names, _files in os.walk(root):
        for path in (Path(folder, name) for name in names):
            if not path.is_symlink():
                with suppress(OSError):
                    path.chmod(0o700)
    shutil.rmtree(root, ignore_errors=True)


def release(config: pytest.Config, exitstatus: int) -> None:
    """Remove the root this run claimed, as the retention policy says."""
    root = config.stash.get(_OWNED_ROOT, None)
    if root is None:
        return
    policy = config.getini("tmp_path_retention_policy")
    if policy == "none" or (policy == "failed" and exitstatus == 0):
        _remove_tree(root)
    if root.exists():
        config.stash[_KEPT_ROOT] = root


def kept_root(config: pytest.Config) -> Path | None:
    """The root this run claimed and kept, if any."""
    return config.stash.get(_KEPT_ROOT, None)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_sessionfinish(session: pytest.Session):
    """Release the root after every other ``pytest_sessionfinish`` settled the exit status."""
    result = yield
    release(session.config, session.exitstatus)
    return result


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    """Say how many earlier roots the run removed, and name the root it kept."""
    removed = config.stash.get(_REMOVED_LINE, None)
    if removed is not None:
        terminalreporter.write_line(removed)
    root = kept_root(config)
    if root is not None:
        terminalreporter.write_line(f"{KEPT_LINE} {root}")
