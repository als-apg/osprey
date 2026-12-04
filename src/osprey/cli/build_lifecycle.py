"""Build lifecycle-phase execution helpers.

Runs the ``pre_build`` / ``post_build`` / ``validate`` command phases declared
in a build profile, with the shared subprocess environment (the repository's
merged env chain, the venv the build names on ``PATH`` when it names one,
``_mcp_servers`` on ``PYTHONPATH``), streaming and quiet output modes, timeout
handling, and the JUnit test-results summary.

Output here splits two ways. What a step's run looks like from outside -- the
phase header, the line naming a streamed step as it starts -- is phase record,
so it goes through the installed reporter and is silenced under ``--verbose``
with the rest of the record. What a step actually reported -- its child's
lines, its pass or failure, the tests it ran -- is the operator's answer, so it
goes through :mod:`osprey.cli.output` and prints whatever reporter is
installed. Everything else the module knows is a diagnostic and stays on the
logger.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

from rich.text import Text

from osprey.integrations.canopy.stage import STAGE_DIR_ENV
from osprey_connectors.config import apply_env_chain
from osprey_connectors.dotenv import chain_files
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger

from .output import fail, report, warn
from .phase_reporter import current_reporter
from .styles import Styles, data_table

logger = get_logger("build")


_SHELL_METACHARACTERS = ("|", "&&", "||", "$(", "`")

_EXIT_GRACE_SECONDS = 5.0
"""Seconds a streamed step's child gets to exit once its stdout has drained.

Some test frameworks (a Channel Access client context, for one) keep background
threads alive that stop the process exiting promptly after its last line.
"""

_DRAIN_SHUTDOWN_SECONDS = 5.0
"""Seconds the drain thread gets to notice its step is over and end."""

_DRAIN_THREAD_NAME = "osprey-lifecycle-drain"

JUNIT_RESULTS_FILENAME = "check_results.xml"
"""File a lifecycle step writes JUnit XML to, at the project root, to get a results table.

Checked after every step of every phase, from the project root whatever the
step's ``cwd``, and printed as the Integration Test Results table when that
step wrote it and it parses. Nothing removes it between steps, so a later step
can read the results an earlier one wrote. The build profile reference states
this name to profile authors, so renaming it is a documented change.
"""


def _format_junit_summary(xml_path: Path) -> None:
    """Parse JUnit XML and print a summary table of the test results.

    Report content, not phase record: the step ran these tests because the
    operator asked it to, so the answer prints whichever reporter is installed.
    It goes through the reporter's own console rather than a private one, which
    is what puts it ABOVE a mounted live region instead of inside it, and takes
    the CLI's one data-table look from :func:`~osprey.cli.styles.data_table`.

    A missing or unparseable file is not an error here: most steps produce no
    test results at all, and a step that failed on its way to writing them has
    already reported why.

    Args:
        xml_path: The JUnit XML a step may have left behind.
    """
    import xml.etree.ElementTree as ET

    if not xml_path.exists():
        return

    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return

    root = tree.getroot()

    table = data_table(title="Integration Test Results")
    table.add_column("Test", style=Styles.BOLD, no_wrap=True)
    table.add_column("Status", justify="center", width=6)
    table.add_column("Time", justify="right", width=8)

    for testsuite in root.iter("testsuite"):
        for testcase in testsuite.iter("testcase"):
            name = testcase.get("name", "unknown")
            time_s = testcase.get("time", "0")

            failure = testcase.find("failure")
            error = testcase.find("error")
            skipped = testcase.find("skipped")

            # Pre-styled cells rather than markup tags: the echo path prints
            # with markup off, so a `[red]` tag would reach the operator as
            # four literal characters.
            if failure is not None or error is not None:
                status = Text("✗", style=Styles.ERROR)
            elif skipped is not None:
                status = Text("skip", style=Styles.DIM)
            else:
                status = Text("✓", style=Styles.SUCCESS)

            table.add_row(name, status, f"{float(time_s):.2f}s")

    if table.row_count > 0:
        current_reporter().out().print(table)


def _results_fingerprint(xml_path: Path) -> tuple[int, int, int, int] | None:
    """Identify the state of the results file, so a step's write can be told apart.

    Inode, size and the modification and change times: an in-place rewrite
    moves the times, a write-and-rename moves the inode, and a step that leaves
    the file alone moves none of them. Content is not compared, because a step
    that re-ran the same tests and wrote identical XML still ran them. On a
    filesystem with coarse timestamps, a same-size in-place rewrite within one
    timestamp tick of the previous write reads as no write.

    Args:
        xml_path: The results file a step may write.

    Returns:
        ``(st_ino, st_size, st_mtime_ns, st_ctime_ns)``, or ``None`` when there
        is no file.
    """
    try:
        st = xml_path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _report_results_written(xml_path: Path, before: tuple[int, int, int, int] | None) -> None:
    """Print the results table when the step that just ran wrote the results file.

    The file is left where it is, because a later step may read it. A file the
    step did not touch holds an earlier step's results, already reported.

    Args:
        xml_path: The results file a step may write.
        before: Its fingerprint from before the step ran.
    """
    after = _results_fingerprint(xml_path)
    if after is None or after == before:
        return
    _format_junit_summary(xml_path)


def _drain_stdout(stdout: IO[str], stop: threading.Event) -> None:
    """Emit a streaming step's stdout, line by line, until ``stop`` is set.

    Reads with ``readline`` rather than iterating the file so the loop reaches
    the stop check once per line instead of once per read-ahead buffer, and
    checks the flag after the read as well as before it: the read is where this
    thread spends its time, so a line that only arrives once the step is over
    must be dropped rather than emitted over whatever the CLI draws next.

    Lines go through the installed reporter rather than ``print`` so they take
    the reporter's ordering like every other CLI line. A raw write from this
    thread would land inside a mounted live region instead of above it.

    They go through :meth:`~osprey.cli.phase_reporter.PhaseReporter.echo` and
    not ``emit``: this is the step's own output, which the operator asked for
    with ``--stream``, and the emit path is silenced under global ``--verbose``.
    ``osprey --verbose build --stream`` would then be the one invocation asking
    hardest for the child's lines and the one showing none of them. ``echo``
    gives the same console ordering without the silencing.

    Args:
        stdout: The child's piped stdout, in text mode.
        stop: Set once the step's result is decided: before the kill for a
            step that outlived its exit grace, and by :func:`_stop_drain`
            otherwise.
    """
    try:
        while not stop.is_set():
            line = stdout.readline()
            if not line:
                break
            if stop.is_set():
                break
            current_reporter().echo(f"    {line.rstrip()}")
    except (ValueError, OSError):
        # The pipe was closed under the read. The step is long over by then and
        # there is nobody left to tell.
        return


def _stop_drain(reader: threading.Thread, stop: threading.Event, stdout: IO[str]) -> None:
    """Retire a finished step's drain thread before its result is reported.

    The ordering here is load-bearing, and not the obvious one. Closing
    ``stdout`` to unblock the reader deadlocks the caller: a thread blocked in
    ``readline`` holds the buffered-IO lock, so ``close()`` from another thread
    waits for exactly the read it is trying to interrupt -- for as long as the
    child holds the pipe open. The child is therefore already dead by the time
    this is called (the caller's exit grace kills it), which drops the write end
    and lets the blocked ``readline`` return EOF; only then is the close free.

    The flag alone would not do either, since a reader blocked in a read that
    never returns never sees it. Together they bound the thread's life at
    ``_DRAIN_SHUTDOWN_SECONDS`` and, whether or not it ever ends, guarantee it
    emits nothing once its step has been reported. A caller that killed the
    step has already set the flag before the kill, and setting it again here
    is harmless.

    Args:
        reader: The drain thread for the step that just finished.
        stop: The stop flag that thread is watching.
        stdout: The child's piped stdout.
    """
    stop.set()
    reader.join(timeout=_DRAIN_SHUTDOWN_SECONDS)
    if reader.is_alive():
        # Still blocked on a pipe something outlived the child holding open --
        # a grandchild that inherited the write end. Leaving the descriptor to
        # the daemon thread is the honest trade: closing it here would hang the
        # CLI on the lock that thread holds, and with the flag set the thread is
        # already silent.
        logger.debug("Lifecycle drain thread outlived its step; left silenced")
        return
    # the pipe is at EOF by this point, so a close error is moot
    with contextlib.suppress(OSError):
        stdout.close()


def _run_lifecycle_phase(
    phase_name: str,
    steps: list[Any],
    default_cwd: Path,
    project_path: Path,
    *,
    venv: Path | None,
    repo_root: Path,
    abort_on_failure: bool = True,
    stream: bool = False,
    step_env: Mapping[str, str] | None = None,
) -> None:
    """Run lifecycle commands for a build phase.

    Args:
        phase_name: Phase name for display (pre_build, post_build, validate).
        steps: List of LifecycleStep objects.
        default_cwd: Default working directory for steps without explicit cwd.
        project_path: Project root path, substituted for `{project_root}`,
            exported to every step as ``OSPREY_BUILD_STAGE_DIR``, and the
            directory the JUnit results file is read from. A step's `run` may
            also name `{python}`, replaced with `sys.executable`; the
            replacement is plain text, so a step quotes it (`"{python}" -m ...`).
        venv: The venv whose ``bin/`` leads ``PATH``, or None to leave ``PATH``
            as the shell has it.
        repo_root: The repository root, the home of the env chain every step
            sees.
        abort_on_failure: If True, raise BuildProfileError on failure.
            If False, warn and continue (used for validate phase).
        stream: If True, stream stdout/stderr in real-time instead of capturing.
        step_env: What the build tells every step of the profile it builds,
            as variables set over the env chain; an empty value sets none.
    """
    # Apply the repository's env chain to the subprocess environment through
    # the one loader every launch path uses: `.env` wins over `.env.shared`,
    # and the shell-only launch variables keep the shell's value.
    env_files = chain_files(repo_root)
    sub_env = dict(os.environ)
    applied = apply_env_chain(sub_env, env_files)
    if env_files:
        logger.info(
            "Loaded %d vars from %s into lifecycle environment",
            len(applied),
            ", ".join(str(path) for path in env_files),
        )

    # Every step learns the stage directory of the render being built, the one
    # place a step may write into the render: the swap makes it `build/`.
    sub_env[STAGE_DIR_ENV] = str(project_path)
    # What the build itself states wins over the shell and the env chain: a
    # step reads the profile being built, not a value left in the environment.
    for name, value in (step_env or {}).items():
        if value:
            sub_env[name] = value
        else:
            sub_env.pop(name, None)

    # The caller names the venv, and nothing here looks for one: with a venv
    # named, its `bin/` leads PATH so `python` is that venv's interpreter.
    if venv is not None:
        venv_bin = venv / "bin"
        sub_env["PATH"] = f"{venv_bin}{os.pathsep}{sub_env.get('PATH', '')}"
        logger.info("Prepended project venv to lifecycle PATH: %s", venv_bin)

    # Prepend _mcp_servers to PYTHONPATH so lifecycle commands can
    # ``import integration_tests`` (and other MCP server packages)
    # without manual PYTHONPATH wrappers in profile YAML.
    mcp_servers_dir = project_path / "_mcp_servers"
    if mcp_servers_dir.is_dir():
        existing = sub_env.get("PYTHONPATH", "")
        sub_env["PYTHONPATH"] = (
            f"{mcp_servers_dir}{os.pathsep}{existing}" if existing else str(mcp_servers_dir)
        )
        logger.info("Prepended _mcp_servers to lifecycle PYTHONPATH: %s", mcp_servers_dir)

    junit_results = project_path / JUNIT_RESULTS_FILENAME

    # Phase record: what the build is doing right now, in the same voice as the
    # phases around it, and silenced with the rest of the record under
    # `--verbose` (where the logger below is carrying the detail instead).
    current_reporter().emit(f"  Running {phase_name} commands...")
    for step in steps:
        # `{python}` is the interpreter running this build — the one that has
        # `osprey` importable — which the venv prepended to PATH above is not.
        cmd_str = step.run.replace("{project_root}", str(project_path)).replace(
            "{python}", sys.executable
        )

        # Resolve cwd
        if step.cwd:
            cwd_str = step.cwd.replace("{project_root}", str(project_path))
            cwd = (default_cwd / cwd_str).resolve()
        else:
            cwd = default_cwd

        # Detect shell metacharacters
        use_shell = any(meta in cmd_str for meta in _SHELL_METACHARACTERS)

        results_before = _results_fingerprint(junit_results)
        t0 = time.monotonic()
        try:
            cmd = cmd_str if use_shell else shlex.split(cmd_str)

            if stream or step.stream:
                # Stream mode: show output in real-time, prefix with step name.
                # Uses a threaded reader so proc.wait(timeout=...) can enforce
                # the timeout even when the subprocess stalls mid-output.
                # Also phase record: it names the step whose lines are about to
                # arrive, and says nothing the lines themselves will not.
                current_reporter().emit(f"  > {step.name}")
                proc = subprocess.Popen(
                    cmd,
                    shell=use_shell,
                    cwd=cwd,
                    env=sub_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                assert proc.stdout is not None

                stop_drain = threading.Event()
                reader = threading.Thread(
                    target=_drain_stdout,
                    args=(proc.stdout, stop_drain),
                    name=_DRAIN_THREAD_NAME,
                    daemon=True,
                )
                reader.start()
                # Wait for stdout to drain (tests finished) with the full
                # timeout, then give the process a short grace period to exit.
                reader.join(timeout=step.timeout)
                try:
                    proc.wait(timeout=_EXIT_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    # Killing the step decides it, so its reader is silenced first: nothing
                    # the step leaves behind on the inherited pipe prints once the kill starts.
                    stop_drain.set()
                    proc.kill()
                    proc.wait()
                # The step is decided: retire its reader before the result line
                # is printed, so nothing of this step can print after it.
                _stop_drain(reader, stop_drain, proc.stdout)
                elapsed = time.monotonic() - t0
                if proc.returncode != 0:
                    msg = f"Lifecycle {phase_name} step '{step.name}' failed (exit {proc.returncode}, {elapsed:.1f}s)"
                    if abort_on_failure:
                        # No cause under the summary: the child's own output is
                        # already on the screen above it, streamed line by line.
                        fail(msg)
                        _report_results_written(junit_results, results_before)
                        raise BuildProfileError(msg)
                    warn(msg)
                else:
                    report(f"  ✓ {step.name} ({elapsed:.1f}s)", style=Styles.SUCCESS)
                # Show the JUnit summary if this step wrote test results
                _report_results_written(junit_results, results_before)
            else:
                # Quiet mode: capture output, show one-line summary
                result = subprocess.run(
                    cmd,
                    shell=use_shell,
                    cwd=cwd,
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    timeout=step.timeout,
                )
                elapsed = time.monotonic() - t0

                if result.returncode != 0:
                    output = (result.stdout + result.stderr).strip()
                    headline = f"Lifecycle {phase_name} step '{step.name}' failed (exit {result.returncode}, {elapsed:.1f}s)"
                    msg = f"{headline}:\n{output}" if output else headline
                    if abort_on_failure:
                        # The captured output is the cause, printed under the
                        # summary rather than run into it: nobody streamed it,
                        # so this is the operator's only sight of it.
                        fail(headline, output)
                        _report_results_written(junit_results, results_before)
                        raise BuildProfileError(msg)
                    warn(headline, output)
                else:
                    success_msg = f"  ✓ {step.name} ({elapsed:.1f}s)"
                    output = (result.stdout + result.stderr).strip()
                    if output:
                        summary = output.rstrip().rsplit("\n", 1)[-1].strip()
                        if summary:
                            success_msg += f": {summary}"
                    report(success_msg, style=Styles.SUCCESS)
                # Show the JUnit summary if this step wrote test results
                _report_results_written(junit_results, results_before)

        except subprocess.TimeoutExpired as e:
            elapsed = time.monotonic() - t0
            headline = f"Lifecycle {phase_name} step '{step.name}' timed out ({elapsed:.0f}s)"
            msg = headline
            # Show partial output captured before timeout (quiet mode only;
            # stream mode already printed output in real-time).
            _out = (
                e.stdout.decode(errors="replace")
                if isinstance(e.stdout, bytes)
                else (e.stdout or "")
            )
            _err = (
                e.stderr.decode(errors="replace")
                if isinstance(e.stderr, bytes)
                else (e.stderr or "")
            )
            partial = _out + _err
            cause = ""
            if partial.strip():
                tail = "\n".join(partial.strip().splitlines()[-20:])
                cause = f"Last output:\n{tail}"
                msg += f"\n  {cause}"
            if abort_on_failure:
                fail(headline, cause)
                _report_results_written(junit_results, results_before)
                raise BuildProfileError(msg) from None
            warn(headline, cause)
            _report_results_written(junit_results, results_before)
        except OSError as exc:
            msg = f"Lifecycle {phase_name} step '{step.name}' failed to start"
            if abort_on_failure:
                fail(msg, str(exc))
                raise BuildProfileError(f"{msg}: {exc}") from exc
            warn(msg, str(exc))
