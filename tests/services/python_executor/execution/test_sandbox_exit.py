"""The sandbox process ends when its script and persistence are done.

A control-system client holds native state whose interpreter-shutdown hooks
can block or crash the process — pyepics' ``finalize_libca`` wedges after
Channel Access was used from a worker thread, which the EPICS connector always
does. The executor only sees a child that never closes its pipes, and reports a
run that finished in a second as a timeout ten minutes later. The wrapper
therefore leaves the way ``osprey_connectors.ipc._host`` does: streams flushed,
outputs persisted, then ``os._exit`` — no shutdown hook gets a say.

The stand-in for the wedging hook is an ``atexit`` handler registered by the
user code itself: exactly as blocking, and it needs no control system.
"""

from __future__ import annotations

import ast
import builtins
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from osprey.services.python_executor.execution.wrapper import _TAIL_BUILTINS, ExecutionWrapper
from tests.services.python_executor._child_env import child_env

#: Longer than the assertion below, shorter than any patience a CI runner has.
_HOOK_BLOCK_SECONDS = 45


def _run_wrapper(
    tmp_path: Path, user_code: str, *, mode: str
) -> tuple[subprocess.CompletedProcess, Path]:
    execution_folder = tmp_path / "exec"
    execution_folder.mkdir()
    # A readwrite run holds its control target's lock, kept under a deployment repo.
    (tmp_path / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    script = execution_folder / "wrapped_script.py"
    script.write_text(
        ExecutionWrapper(execution_mode=mode).create_wrapper(user_code, execution_folder),
        encoding="utf-8",
    )
    env = child_env()
    proc = subprocess.run(  # fixed argv, generated script
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=_HOOK_BLOCK_SECONDS + 30,
    )
    return proc, execution_folder


_BLOCKING_SHUTDOWN_HOOK = f"""
import atexit, time
atexit.register(lambda: time.sleep({_HOOK_BLOCK_SECONDS}))
print("script finished")
results = {{"answer": 42}}
"""


@pytest.mark.parametrize("mode", ["readonly", "readwrite"])
def test_sandbox_exits_without_waiting_for_shutdown_hooks(tmp_path, mode):
    started = time.monotonic()
    proc, folder = _run_wrapper(tmp_path, _BLOCKING_SHUTDOWN_HOOK, mode=mode)
    elapsed = time.monotonic() - started

    assert proc.returncode == 0, proc.stderr
    assert elapsed < _HOOK_BLOCK_SECONDS, f"sandbox waited on a shutdown hook for {elapsed:.0f}s"
    # The abrupt exit costs nothing the executor reads: outputs are persisted
    # and the pipes carry the script's own output.
    assert "script finished" in proc.stdout
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert metadata["success"] is True
    assert metadata["stdout"] == "script finished\n"
    assert json.loads((folder / "results.json").read_text()) == {"answer": 42}


def test_sandbox_still_reports_a_failed_script(tmp_path):
    """The abrupt exit must not swallow the failure record of a script that raised."""
    proc, folder = _run_wrapper(tmp_path, "raise ValueError('boom')", mode="readonly")

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert metadata["success"] is False
    assert "boom" in metadata["error"]
    assert "ValueError" in proc.stderr


#: Names a script may give to its data: modules and builtins that the end of a
#: run is tempted to look up in the namespace of the script.
_SHARED_NAMES = ("signal", "json", "os", "sys", "traceback", "Path", "plt", "list", "str", "type")


@pytest.mark.parametrize("name", _SHARED_NAMES)
def test_a_script_may_name_its_data_like_a_module_or_a_builtin(tmp_path, name):
    """The name costs the run neither its record, its output, its results nor its figures."""
    proc, folder = _run_wrapper(
        tmp_path,
        f"""
import matplotlib.pyplot
matplotlib.pyplot.plot([1, 2])
print("two readings")
{name} = [0.5, 1.0]
results = {{"readings": {name}}}
""",
        mode="readonly",
    )

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], metadata["stdout"]) == (True, "two readings\n")
    assert json.loads((folder / "results.json").read_text()) == {"readings": [0.5, 1.0]}
    assert [(folder / figure).is_file() for figure in metadata["figures_saved"]] == [True]


def test_a_script_that_raises_keeps_its_own_error_under_such_names(tmp_path):
    proc, folder = _run_wrapper(
        tmp_path,
        f"""
print("two readings")
{" = ".join(_SHARED_NAMES)} = [0.5, 1.0]
raise ValueError("the real error")
""",
        mode="readonly",
    )

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], metadata["stdout"]) == (False, "two readings\n")
    assert (metadata["error_type"], metadata["error"]) == ("ValueError", "the real error")
    assert 'raise ValueError("the real error")' in metadata["stderr"]


def test_a_tick_formatter_keeps_the_names_of_its_script(tmp_path):
    """The figure is saved after the script; what the script calls ``max`` is still there."""
    proc, folder = _run_wrapper(
        tmp_path,
        """
import matplotlib.pyplot as plt
max = 8.0
fig, ax = plt.subplots()
ax.plot([2.0, 4.0, 8.0])
ax.yaxis.set_major_formatter(lambda value, position: f"{value / max:.0%}")
""",
        mode="readonly",
    )

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["figures_saved"], metadata["figure_count"]) == (["figures/figure_01.png"], 1)


def test_a_result_is_written_with_the_functions_of_its_script(tmp_path):
    """The results are written after the script; what the script calls ``round`` is still there."""
    proc, folder = _run_wrapper(
        tmp_path,
        """
def round(value):
    return float(f"{value:.3g}")

class Reading:
    def __repr__(self):
        return f"Reading({round(1.23456)})"

results = {"reading": Reading()}
""",
        mode="readonly",
    )

    assert proc.returncode == 0, proc.stderr
    assert "Reading(1.23)" in (folder / "results.json").read_text()


def _builtins_used_after_the_script(source: str) -> set[str]:
    """The builtins that *source* looks up below its script, in the functions it calls too.

    A string counts as a name, because a function can be fetched by it from
    ``globals()``. Exception classes are left out: an ``except`` clause looks
    one up only after something was raised.
    """
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    (script,) = (
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == "the script"
    )
    used: set[str] = set()
    pending = [node for node in ast.walk(tree) if getattr(node, "lineno", 0) > script]
    while pending:
        node = pending.pop()
        name = node.id if isinstance(node, ast.Name) else getattr(node, "value", None)
        if not isinstance(name, str) or name in used:
            continue
        used.add(name)
        if name in functions:
            pending += ast.walk(functions[name])
    return {
        name
        for name in used & set(dir(builtins))
        if not (
            isinstance(kind := getattr(builtins, name), type) and issubclass(kind, BaseException)
        )
    }


def test_the_end_of_the_run_takes_back_the_builtins_that_it_uses():
    """No more, or a script loses names that it still needs; no less, or a run loses its record."""
    used: set[str] = set()
    for mode in ("readonly", "readwrite"):
        wrapper = ExecutionWrapper(execution_mode=mode, perimeter_denied_ports=(9,))
        used |= _builtins_used_after_the_script(
            wrapper.create_wrapper("'the script'", Path("/run"))
        )

    assert used == set(_TAIL_BUILTINS)
