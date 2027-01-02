"""The sandbox process ends when its script and persistence are done.

A control-system client holds native state whose interpreter-shutdown hooks
can block or crash the process — pyepics' ``finalize_libca`` wedges after
Channel Access was used from a worker thread, which the EPICS connector always
does. The executor only sees a child that never closes its pipes, and reports a
run that finished in a second as a timeout ten minutes later. The wrapper
therefore leaves the way ``osprey_connectors.ipc._host`` does: streams flushed,
outputs persisted, then ``os._exit`` — no shutdown hook gets a say. Processes
that the script forked and left running are ended before that, and named in the
run's stderr.

The stand-in for the wedging hook is an ``atexit`` handler registered by the
user code itself: exactly as blocking, and it needs no control system.
"""

from __future__ import annotations

import ast
import asyncio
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
    ``globals()``, and so does a name for what a function returned. Exception
    classes are left out: an ``except`` clause looks one up only after something
    was raised.
    """
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for node in tree.body:
        match node:
            case ast.Assign([ast.Name(name)], ast.Call(ast.Name(called))) if called in functions:
                functions[name] = functions[called]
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
            inside = list(ast.walk(functions[name]))
            own = {
                alias.name
                for part in inside
                if isinstance(part, ast.ImportFrom) and part.module == "builtins"
                for alias in part.names
            }
            pending += [part for part in inside if getattr(part, "id", None) not in own]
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


def _notices(metadata: dict) -> list[str]:
    """The lines of the run's stderr about processes that were still running at its end."""
    lines = metadata["stderr"].splitlines()
    return [line for line in lines if line.startswith("Still running when the script ended")]


@pytest.mark.parametrize("mode", ["readonly", "readwrite"])
def test_workers_that_the_script_waited_for_deliver_everything(tmp_path, mode):
    """Workers the script waits for do all their work, and the run has nothing to add."""
    proc, folder = _run_wrapper(
        tmp_path,
        """
import multiprocessing, os
from concurrent.futures import ProcessPoolExecutor

fork = multiprocessing.get_context("fork")

def square(value):
    return value * value

pid = os.fork()
if pid == 0:
    (_execution_dir / "os.fork").write_text("done")
    os._exit(0)
os.waitpid(pid, 0)
with fork.Pool(2) as pool:
    results = pool.map(square, range(20))
with ProcessPoolExecutor(2, mp_context=fork) as pool:
    results += pool.map(square, range(20))
pool = fork.Pool(2)
results += pool.map(square, range(20))
pool.close()
pool.join()
worker = fork.Process(target=(_execution_dir / "process").write_text, args=("done",))
worker.start()
worker.join()
""",
        mode=mode,
    )

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], _notices(metadata)) == (True, [])
    assert json.loads((folder / "results.json").read_text()) == [n * n for n in range(20)] * 3
    assert (folder / "process").read_text() == (folder / "os.fork").read_text() == "done"


def test_a_pool_left_open_is_named_and_loses_nothing(tmp_path):
    proc, folder = _run_wrapper(
        tmp_path,
        """
import multiprocessing
pool = multiprocessing.get_context("fork").Pool(2)
results = pool.map(abs, [-1, -2, -3])
""",
        mode="readonly",
    )

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert metadata["success"] is True
    assert json.loads((folder / "results.json").read_text()) == [1, 2, 3]
    (line,) = _notices(metadata)
    assert "ForkPoolWorker-1, ForkPoolWorker-2" in line
    assert "an idle pool loses nothing" in line


def test_a_program_that_the_script_started_is_not_waited_for(tmp_path):
    """A program started by exec, such as an EPICS helper, holds nothing of the run open."""
    release = tmp_path / "release"
    helper = (
        "import pathlib, time\n"
        f"while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.05)\n"
    )
    try:
        proc, folder = _run_wrapper(
            tmp_path,
            f"""
import subprocess, sys
null = subprocess.DEVNULL
subprocess.Popen([sys.executable, "-c", {helper!r}], stdin=null, stdout=null, stderr=null)
""",
            mode="readwrite",
        )
    finally:
        release.touch()

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], _notices(metadata)) == (True, [])


def test_a_forked_process_that_cannot_watch_its_run_does_not_start(tmp_path):
    proc, folder = _run_wrapper(
        tmp_path,
        """
import os, threading

def no_thread(self):
    raise RuntimeError("can't start new thread")

threading.Thread.start = no_thread
pid = os.fork()
if pid == 0:
    (_execution_dir / "ran").touch()
    os._exit(0)
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
""",
        mode="readonly",
    )

    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], metadata["stdout"]) == (True, "1\n"), proc.stderr
    assert not (folder / "ran").exists()


def test_a_fork_of_a_fork_keeps_the_files_it_was_given(tmp_path):
    """A forked process opens files, and its own fork finds each of them open."""
    proc, folder = _run_wrapper(
        tmp_path,
        """
import os
pid = os.fork()
if pid == 0:
    files = [open(_execution_dir / f"file{n}", "w") for n in range(10)]
    inner = os.fork()
    if inner == 0:
        for file in files:
            file.write("whole")
            file.close()
        os._exit(0)
    os._exit(os.waitstatus_to_exitcode(os.waitpid(inner, 0)[1]))
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
""",
        mode="readonly",
    )

    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], metadata["stdout"]) == (True, "0\n"), proc.stderr
    assert [(folder / f"file{n}").read_text() for n in range(10)] == ["whole"] * 10


def test_a_script_that_closes_every_descriptor_keeps_its_record(tmp_path):
    """Descriptors the script does not own are the run's too; closing them costs no record."""
    proc, folder = _run_wrapper(
        tmp_path, "import os\nos.closerange(3, 256)\nprint('done')\nresults = [1]", mode="readonly"
    )

    assert proc.returncode == 0, proc.stderr
    metadata = json.loads((folder / "execution_metadata.json").read_text())
    assert (metadata["success"], metadata["stdout"]) == (True, "done\n")
    assert json.loads((folder / "results.json").read_text()) == [1]


def test_this_python_has_the_asyncio_handler_that_the_wrapper_extends():
    """An interrupt ends the workers of a script inside ``asyncio.run`` through this handler.

    It is private to asyncio. On a Python without it the wrapper leaves it alone,
    and such a script ends its workers only when it ends itself.
    """
    assert callable(getattr(asyncio.Runner, "_on_sigint", None))
