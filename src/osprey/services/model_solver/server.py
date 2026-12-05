"""The model solver's HTTP server: one child interpreter per solve.

Standard library only. A request is validated, its model's engine module is
resolved from the render the server reads and the registry of the Python it
runs in, and :func:`osprey.simulation.response.solve_and_print` runs in a child
interpreter of that same Python. The child is killed — with every process it
started — when the request's ``deadline_s`` passes or the caller hangs up, and
at most ``max_children`` children run at once; a request waiting for a slot
spends its own deadline waiting. A deadline above the server's ceiling is
refused, so every slot is back within that ceiling. Closing the server kills
every child still running.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any, TypeGuard

from osprey.services.model_solver import HEALTH_PATH, RESPONSE_MATRIX_PATH

__all__ = [
    "DEFAULT_MAX_CHILDREN",
    "DEFAULT_MAX_DEADLINE_S",
    "STDERR_TAIL_CHARS",
    "RequestError",
    "ModelSolverServer",
    "SolveOutcome",
    "create_server",
    "parse_request",
]

logger = logging.getLogger(__name__)

#: How many solves run at once when the command line names no bound.
DEFAULT_MAX_CHILDREN = 2

#: The longest ``deadline_s`` a request may ask for when the command line
#: names no ceiling: a slot held by a hung engine comes back within it.
DEFAULT_MAX_DEADLINE_S = 300.0

#: How much of a child's stderr a reply carries, from its end.
STDERR_TAIL_CHARS = 4000

#: The largest request body read; a solve request is a few kilobytes.
_MAX_BODY_BYTES = 1 << 20

#: How often a running child is checked against its deadline and its caller.
_POLL_S = 0.05


class RequestError(ValueError):
    """The request body is not a solve request; the text names the defect."""


@dataclass(frozen=True)
class SolveOutcome:
    """What one solve came to, as the reply states it."""

    line: dict[str, Any] | None
    stderr_tail: str
    timed_out: bool

    def reply(self) -> dict[str, Any]:
        """The ``200`` body."""
        return {"line": self.line, "stderr_tail": self.stderr_tail, "timed_out": self.timed_out}


def parse_request(body: Any, *, max_deadline_s: float = DEFAULT_MAX_DEADLINE_S) -> dict[str, Any]:
    """Validate a solve request body.

    Args:
        body: The decoded JSON body.
        max_deadline_s: The longest ``deadline_s`` accepted.

    Returns:
        ``{"model", "correctors", "steps", "kind", "deadline_s"}``, with ``kind``
        :data:`~osprey.simulation.response.DEFAULT_KIND` when absent.

    Raises:
        RequestError: A key is missing or of the wrong type, or ``deadline_s``
            is not a positive finite number at most *max_deadline_s*.
    """
    from osprey.simulation.response import DEFAULT_KIND

    if not isinstance(body, Mapping):
        raise RequestError("the body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RequestError("`model` must be a non-empty string")
    correctors = body.get("correctors")
    if not isinstance(correctors, list) or not all(isinstance(c, str) for c in correctors):
        raise RequestError("`correctors` must be a list of strings")
    steps = body.get("steps")
    if not isinstance(steps, Mapping) or not all(
        isinstance(key, str) and _is_number(value) for key, value in steps.items()
    ):
        raise RequestError("`steps` must map each address to a finite number")
    kind = body.get("kind", DEFAULT_KIND)
    if not isinstance(kind, str) or not kind:
        raise RequestError("`kind` must be a non-empty string")
    deadline = body.get("deadline_s")
    if not _is_number(deadline) or deadline <= 0:
        raise RequestError("`deadline_s` must be a positive number of seconds")
    if deadline > max_deadline_s:
        raise RequestError(
            f"`deadline_s` must be at most {max_deadline_s:g} seconds, this solver's ceiling"
        )
    return {
        "model": model,
        "correctors": list(correctors),
        "steps": {key: float(value) for key, value in steps.items()},
        "kind": kind,
        "deadline_s": float(deadline),
    }


def _is_number(value: Any) -> TypeGuard[int | float]:
    """A finite JSON number; ``NaN``, the infinities and overflowing integers are not."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _refusal(text: str, cause: str) -> dict[str, Any]:
    """A result line refusing the request, in the child's own shape."""
    return {"refused": text, "cause": cause}


def resolve_engine_module(
    render_root: Path, model: str
) -> tuple[str | None, dict[str, Any] | None]:
    """The module of *model*'s engine, or the result line refusing the request.

    The view is read on every request, so a rebuilt render is answered without
    a restart.

    Returns:
        ``(module, None)``, or ``(None, refusal line)``: cause ``facility`` when
        the render has no readable simulator view, ``request`` when it serves
        no such model or this image registers no engine by the model's name.
    """
    from osprey_connectors.simulation.engine_runtime import engine_module_name
    from osprey_connectors.simulation.view import NoSimulatorView, SimulatorView, ViewSchemaError

    try:
        view = SimulatorView.of_render(render_root)
    except (NoSimulatorView, ViewSchemaError) as exc:
        return None, _refusal(str(exc), "facility")
    try:
        engine = view.model(model).engine
    except KeyError:
        return None, _refusal(
            f"the render the model solver reads has no model {model!r}", "request"
        )
    module = engine_module_name(str(engine)) if engine else None
    if module is None:
        return None, _refusal(
            f"model {model!r} runs on engine {engine!r}, which the model solver's image "
            "does not register; declare its package in simulation/engines.yaml and "
            "run `osprey build`",
            "request",
        )
    return module, None


def _parse_line(stdout: str) -> dict[str, Any] | None:
    from osprey.simulation.model_request import result_line

    try:
        return result_line(stdout)
    except ValueError:
        return None


def _tail(stream: IO[bytes]) -> str:
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace")


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill *process* and every process it started, then reap it."""
    _kill_group(process)
    process.kill()
    process.wait()


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    """Kill whatever is left of *process*'s session; the child leads its own group."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


def _caller_gone(connection: socket.socket) -> bool:
    """Whether the caller closed its end; it sends nothing more after the request."""
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        if not readable:
            return False
        return connection.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


class _Solver:
    """The server's shared state: the render, the interpreter, the child bound."""

    def __init__(
        self, render_root: Path, max_children: int, python: str, max_deadline_s: float
    ) -> None:
        if max_children < 1:
            raise ValueError("max_children must be at least 1")
        if not math.isfinite(max_deadline_s) or max_deadline_s <= 0:
            raise ValueError("max_deadline_s must be a positive number of seconds")
        self.render_root = Path(render_root)
        self.python = python
        self.max_deadline_s = max_deadline_s
        self.slots = threading.BoundedSemaphore(max_children)
        self._children: set[subprocess.Popen[bytes]] = set()
        self._children_lock = threading.Lock()
        self._closed = False

    def stop_children(self) -> None:
        """Kill and reap every running child; no child starts afterwards."""
        with self._children_lock:
            self._closed = True
            children = list(self._children)
        for process in children:
            _kill(process)

    def solve(self, request: Mapping[str, Any], connection: socket.socket) -> SolveOutcome | None:
        """Solve *request*; ``None`` when the caller hung up first."""
        deadline = time.monotonic() + request["deadline_s"]
        module, refusal = resolve_engine_module(self.render_root, request["model"])
        if refusal is not None:
            return SolveOutcome(line=refusal, stderr_tail="", timed_out=False)
        while not self.slots.acquire(timeout=_POLL_S):
            if _caller_gone(connection):
                return None
            if time.monotonic() >= deadline:
                return SolveOutcome(line=None, stderr_tail="", timed_out=True)
        try:
            payload = {
                "render_root": str(self.render_root),
                "model": request["model"],
                "engine_module": module,
                "correctors": request["correctors"],
                "steps": request["steps"],
                "kind": request["kind"],
            }
            from osprey.simulation.model_request import solve_script

            return self._run_child(solve_script(payload), deadline, connection)
        finally:
            self.slots.release()

    def _run_child(
        self, script: str, deadline: float, connection: socket.socket
    ) -> SolveOutcome | None:
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            with self._children_lock:
                if self._closed:
                    raise RuntimeError("the model solver is shutting down")
                process = subprocess.Popen(
                    [self.python, "-c", script],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
                self._children.add(process)
            timed_out = False
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        _kill(process)
                        break
                    try:
                        process.wait(timeout=min(_POLL_S, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if _caller_gone(connection):
                        _kill(process)
                        return None
            finally:
                # Also on a normal exit: a process the child started outlives
                # it in the child's group unless the group is killed too.
                _kill(process)
                with self._children_lock:
                    self._children.discard(process)
            stderr = _tail(err)[-STDERR_TAIL_CHARS:]
            line = None if timed_out else _parse_line(_tail(out))
            return SolveOutcome(line=line, stderr_tail=stderr, timed_out=timed_out)


class _Handler(BaseHTTPRequestHandler):
    server_version = "osprey-model-solver"
    server: ModelSolverServer

    def do_GET(self) -> None:
        if self.path == HEALTH_PATH:
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": f"no such endpoint: {self.path}"})

    def do_POST(self) -> None:
        if self.path != RESPONSE_MATRIX_PATH:
            self._send(404, {"error": f"no such endpoint: {self.path}"})
            return
        solver = self.server.solver
        try:
            request = parse_request(self._body(), max_deadline_s=solver.max_deadline_s)
        except RequestError as exc:
            self._send(400, {"error": str(exc)})
            return
        try:
            outcome = solver.solve(request, self.connection)
        except Exception as exc:
            logger.exception("the solve for %s failed in the model solver", request["model"])
            self._send(500, {"error": f"the model solver failed: {type(exc).__name__}: {exc}"})
            return
        if outcome is None:
            logger.info("caller hung up; the solve for %s was stopped", request["model"])
            self.close_connection = True
            return
        self._send(200, outcome.reply())

    def _body(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise RequestError("the request needs a Content-Length") from None
        if length < 0 or length > _MAX_BODY_BYTES:
            raise RequestError(f"the body must be at most {_MAX_BODY_BYTES} bytes")
        try:
            return json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError) as exc:
            raise RequestError(f"the body is not JSON: {exc}") from None

    def _send(self, status: int, body: Mapping[str, Any]) -> None:
        data = json.dumps(body).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s %s", self.address_string(), format % args)


class ModelSolverServer(ThreadingHTTPServer):
    """The HTTP server; closing it kills every child still running."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], solver: _Solver) -> None:
        self.solver = solver
        super().__init__(address, _Handler)

    def server_close(self) -> None:
        super().server_close()
        self.solver.stop_children()


def create_server(
    host: str,
    port: int,
    *,
    render_root: Path | str,
    max_children: int = DEFAULT_MAX_CHILDREN,
    max_deadline_s: float = DEFAULT_MAX_DEADLINE_S,
    python: str = sys.executable,
) -> ModelSolverServer:
    """A bound, not yet serving, model solver.

    Args:
        host: The address to bind.
        port: The port to bind; ``0`` takes a free one (read it off
            ``server.server_address``).
        render_root: The render whose ``data/simulator`` view the solver reads;
            ``/`` in the container, where the render's ``data`` is ``/data``.
        max_children: How many solves run at once.
        max_deadline_s: The longest ``deadline_s`` a request may ask for.
        python: The interpreter each solve's child runs.

    Raises:
        ValueError: ``max_children`` is below one, or ``max_deadline_s`` is not
            a positive number.
    """
    solver = _Solver(Path(render_root), max_children, python, max_deadline_s)
    return ModelSolverServer((host, port), solver)
