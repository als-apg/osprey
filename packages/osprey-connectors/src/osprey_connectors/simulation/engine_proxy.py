"""An engine that runs in the engine runtime, called as if it were in process.

While a route is bound, :func:`~osprey_connectors.simulation.engine_runtime.lookup_engine`
answers a declared engine with a :class:`RemoteEngine`: a module whose
attributes are exactly the names the route's inventory states for it, so
``getattr(plugin, name, None)`` and ``isinstance(plugin, EnginePlugin)`` read
it as they read an engine module. Each function call crosses to the route's
engine host (:mod:`osprey_connectors.simulation._engine_host`) as one frame,
through :class:`EngineHostSession`: one host process per bound route, started
by the first call and stopped when the route's block exits.

An error the engine raises comes back as one class carrying every base its
memberships state, with every transported attribute set on the instance:

=====================  ========================================================
membership             base
=====================  ========================================================
``prepare_contract``   :class:`~osprey_connectors.simulation.engines.PrepareContractError`
``facility_build``     ``osprey_facility.errors.FacilityBuildError`` — or
                       :class:`~osprey_connectors.simulation.engines.FacilityDefectError`
                       where ``osprey_facility`` is not installed
``facility_defect``    :class:`~osprey_connectors.simulation.engines.FacilityDefectError`
``refusal``            :class:`_RemoteRefusal`, the proxy's ``REFUSAL_ERRORS``
``solve``              :class:`_RemoteSolveError`, the proxy's ``SOLVE_ERRORS``
none of the above      :class:`_EngineHostError`, with the remote traceback
``value``              :class:`ValueError`, beside whichever base the rest give
=====================  ========================================================

``osprey_facility.errors`` is imported only when an error needs it: the one
place the connectors read the facility package, and an optional one.

The module is pure stdlib at import time.
"""

from __future__ import annotations

import collections
import itertools
import json
import subprocess
import threading
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import IO, TYPE_CHECKING, Any, TypeAlias

from typing_extensions import override

from osprey_connectors.simulation._engine_wire import EngineWireError, decode, encode
from osprey_connectors.simulation.engines import FacilityDefectError, PrepareContractError

if TYPE_CHECKING:
    from osprey_connectors.simulation.engine_runtime import EngineRoute

__all__ = [
    "EngineHostSession",
    "RemoteEngine",
]

# A frame is a JSON object; its values are whatever the engine call carries.
_Frame: TypeAlias = dict[str, Any]  # type: ignore[explicit-any]
# A caller-side callable passed as an argument, called back while the call runs.
_Callback: TypeAlias = Callable[..., object]  # type: ignore[explicit-any]

_CALLBACK = "$callback"
#: The lines of the host's stderr kept for the message of a host that stops.
_STDERR_TAIL = 40
#: Seconds a host is given to exit once its stdin is closed.
_STOP_TIMEOUT = 30.0


class _EngineHostError(RuntimeError):
    """An engine call that failed with no meaning the caller reads.

    The engine raised an error that is not a refusal, a solve failure or a
    facility defect, or the host could not serve the call. The message holds
    the remote error and the host's traceback.
    """


class _RemoteRefusal(Exception):
    """A request the engine refused (one of its ``REFUSAL_ERRORS``)."""


class _RemoteSolveError(Exception):
    """A request the engine could not solve (one of its ``SOLVE_ERRORS``)."""


# -- Errors ------------------------------------------------------------------


def _facility_build_error() -> type[Exception]:
    """``osprey_facility``'s build stop; the defect base where it is not installed."""
    try:
        from osprey_facility.errors import FacilityBuildError
    except ImportError:
        return FacilityDefectError
    return FacilityBuildError


def _bases(memberships: frozenset[str]) -> tuple[type[Exception], ...]:
    bases: list[type[Exception]] = []
    if "prepare_contract" in memberships:
        bases.append(PrepareContractError)
    if "facility_build" in memberships:
        bases.append(_facility_build_error())
    if "facility_defect" in memberships:
        bases.append(FacilityDefectError)
    if "refusal" in memberships:
        bases.append(_RemoteRefusal)
    if "solve" in memberships:
        bases.append(_RemoteSolveError)
    if not bases:
        bases.append(_EngineHostError)
    if "value" in memberships:
        bases.append(ValueError)
    # A base another one already derives from adds nothing, and would break the MRO.
    return tuple(
        base
        for i, base in enumerate(bases)
        if not any(other is not base and issubclass(other, base) for other in bases)
        and base not in bases[:i]
    )


_classes: dict[tuple[str, frozenset[str]], type[Exception]] = {}
_classes_lock = threading.Lock()


def _remote_class(name: str, memberships: frozenset[str]) -> type[Exception]:
    """The one rebuilt class for a remote class name and membership set."""
    key = (name, memberships)
    with _classes_lock:
        found = _classes.get(key)
        if found is None:
            module, _, short = name.rpartition(".")
            found = type(
                short or name,
                _bases(memberships),
                {"__module__": module or "builtins", "__qualname__": short or name},
            )
            _classes[key] = found
        return found


def _rebuild_error(body: Mapping[str, Any], *, engine: str, fn: str) -> Exception:  # type: ignore[explicit-any]
    """The local exception for a result frame's ``error`` body.

    Args:
        body: ``{"class", "is", "attrs", "text", "error_text", "traceback"}``,
            as :func:`~osprey_connectors.simulation._engine_host.error_body`
            writes it.
        engine: The engine called, for the message of an :class:`_EngineHostError`.
        fn: The engine function called.

    Returns:
        An instance of the class the memberships give, its message the
        remote one and every transported attribute set on it. The remote
        class, the engine's ``error_text`` for it and the remote traceback are
        kept as ``remote_class``, ``remote_error_text`` and ``remote_traceback``.
    """
    name = str(body.get("class") or "_EngineHostError")
    memberships = frozenset(str(m) for m in body.get("is", ()) or ())
    cls = _remote_class(name, memberships)
    text = str(body.get("text", ""))
    traceback = str(body.get("traceback", ""))
    message = text
    if issubclass(cls, _EngineHostError):
        message = f"engine {engine} {fn}() raised {name}: {text}"
        if traceback:
            message = f"{message}\n--- engine host traceback ---\n{traceback.rstrip()}"
    error = cls.__new__(cls)
    Exception.__init__(error, message)
    attrs = body.get("attrs") or {}
    for attr, value in attrs.items():
        try:
            setattr(error, attr, decode(value, fn=fn))
        except (EngineWireError, AttributeError, TypeError):
            continue
    if "message" not in attrs and hasattr(type(error), "format_message"):
        # A facility error prints its ``message``; the remote one is its text.
        error.message = message  # type: ignore[attr-defined]
    error.remote_class = name  # type: ignore[attr-defined]
    error.remote_error_text = str(body.get("error_text", text))  # type: ignore[attr-defined]
    error.remote_traceback = traceback  # type: ignore[attr-defined]
    return error


# -- The host session --------------------------------------------------------


class EngineHostSession:
    """One engine host process for one bound route, spoken to frame by frame.

    The process is started by the first call and stopped by :meth:`stop`,
    which the route's block exit calls. Calls are answered one at a time.

    Args:
        route: The route whose ``launcher`` gives the host's argv.
    """

    def __init__(self, route: EngineRoute) -> None:
        self.route = route
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr: collections.deque[str] = collections.deque(maxlen=_STDERR_TAIL)
        self._stopped = False
        self._calling = threading.local()
        self._drainer: threading.Thread | None = None

    @property
    def running(self) -> bool:
        """Whether the host process is started and alive."""
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        """The host process id; ``None`` before the first call."""
        return None if self._process is None else self._process.pid

    def _start(self) -> subprocess.Popen[bytes]:
        if self._stopped:
            raise _EngineHostError(
                f"the engine host of route {self.route.image} is stopped: its route's block exited"
            )
        if self._process is None:
            argv = self.route.launcher(self.route)
            try:
                process = subprocess.Popen(
                    argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            except OSError as exc:
                raise _EngineHostError(
                    f"the engine host of route {self.route.image} cannot start ({argv[0]}): {exc}"
                ) from exc
            self._drainer = threading.Thread(
                target=self._drain, args=(process.stderr,), daemon=True
            )
            self._drainer.start()
            self._process = process
        return self._process

    def _drain(self, stream: IO[bytes] | None) -> None:
        if stream is None:
            return
        for line in iter(stream.readline, b""):
            self._stderr.append(line.decode("utf-8", "replace").rstrip("\n"))

    def _died(self, process: subprocess.Popen[bytes], what: str) -> _EngineHostError:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        if self._drainer is not None:
            self._drainer.join(timeout=5)
        tail = "\n".join(self._stderr)
        message = (
            f"the engine host of route {self.route.image} {what} (exit status {process.returncode})"
        )
        return _EngineHostError(
            f"{message}\n--- engine host stderr ---\n{tail}" if tail else message
        )

    def call(
        self,
        engine: str,
        fn: str,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
    ) -> object:
        """Call ``engine``'s ``fn`` in the host and return its result.

        A callable argument stays here: the host calls it back while the call
        runs.

        Args:
            engine: The engine name.
            fn: The function the engine states.
            args: The positional arguments.
            kwargs: The keyword arguments.

        Returns:
            The decoded result.

        Raises:
            Exception: The error the engine raised, rebuilt by :func:`_rebuild_error`;
                the exception a callback raised here, when the call failed after it.
            _EngineHostError: The host cannot start, or stops during the call.
            EngineWireError: An argument the wire cannot carry.
        """
        if getattr(self._calling, "active", False):
            raise _EngineHostError(
                f"engine {engine} {fn}() was called from inside another engine call's callback"
            )
        callbacks: list[_Callback] = []
        frame = {
            "engine": engine,
            "fn": fn,
            "args": [_argument(a, callbacks, fn) for a in args],
            "kwargs": {k: _argument(v, callbacks, fn) for k, v in kwargs.items()},
        }
        with self._lock:
            self._calling.active = True
            try:
                return self._exchange(frame, callbacks, engine, fn)
            finally:
                self._calling.active = False

    def _exchange(self, frame: _Frame, callbacks: list[_Callback], engine: str, fn: str) -> object:
        process = self._start()
        assert process.stdin is not None and process.stdout is not None
        call_id = next(self._ids)
        self._write(process, {"id": call_id, **frame})
        failed: BaseException | None = None
        while True:
            line = process.stdout.readline()
            if not line:
                raise self._died(process, f"stopped during {engine} {fn}()")
            reply = json.loads(line)
            if not isinstance(reply, dict) or reply.get("id") != call_id:
                raise _EngineHostError(
                    f"the engine host answered {engine} {fn}() with a frame not its own: {reply!r}"
                )
            if "callback" in reply:
                answer: _Frame = {"id": call_id}
                try:
                    target = callbacks[int(reply["callback"])]
                    args = decode(reply.get("args", []), fn=fn)
                    answer["result"] = encode(target(*args), fn=fn)  # type: ignore[misc]
                except Exception as exc:
                    failed = failed or exc
                    answer["error"] = f"{type(exc).__name__}: {exc}"
                self._write(process, answer)
                continue
            if "ok" in reply:
                return decode(reply["ok"], fn=fn)
            error = _rebuild_error(reply.get("error") or {}, engine=engine, fn=fn)
            if failed is not None:
                raise failed from error
            raise error

    def _write(self, process: subprocess.Popen[bytes], frame: _Frame) -> None:
        assert process.stdin is not None
        try:
            process.stdin.write((json.dumps(frame, allow_nan=False) + "\n").encode("utf-8"))
            process.stdin.flush()
        except OSError as exc:
            raise self._died(process, "stopped taking calls") from exc

    def stop(self) -> None:
        """Stop the host: close its stdin and wait for it; kill it if it lingers."""
        with self._lock:
            self._stopped = True
            process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()


def _argument(value: object, callbacks: list[_Callback], fn: str) -> object:
    """``value`` encoded for a call frame, each callable in it a ``$callback``."""
    kind = type(value)
    if callable(value) and not isinstance(value, type):
        callbacks.append(value)
        return {_CALLBACK: len(callbacks) - 1}
    if kind is list:
        return [_argument(item, callbacks, fn) for item in value]  # type: ignore[attr-defined]
    if kind is tuple:
        return {"$tuple": [_argument(item, callbacks, fn) for item in value]}  # type: ignore[attr-defined]
    if kind is dict and all(type(k) is str and not k.startswith("$") for k in value):  # type: ignore[attr-defined]
        return {k: _argument(v, callbacks, fn) for k, v in value.items()}  # type: ignore[attr-defined]
    return encode(value, fn=fn)


# -- The remote engine -------------------------------------------------------


class _RemoteFunction:
    """One function an engine states, called in the route's host."""

    def __init__(self, session: EngineHostSession, engine: str, fn: str) -> None:
        self._session = session
        self._engine = engine
        self.__name__ = self.__qualname__ = fn

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._session.call(self._engine, self.__name__, args, kwargs)

    @override
    def __repr__(self) -> str:
        return f"<remote function {self._engine}.{self.__name__}>"


def _error_text(exc: BaseException) -> str:
    """The engine's ``error_text`` for an error it raised; the error's text otherwise."""
    return str(getattr(exc, "remote_error_text", None) or exc)


class RemoteEngine(ModuleType):
    """A declared engine as a module whose functions run in the route's host.

    Its attributes are exactly the names the route's inventory states for the
    engine: each function a callable that crosses to the host;
    ``deckless_start_values`` and ``deck_format`` the stated values;
    ``REFUSAL_ERRORS`` and ``SOLVE_ERRORS`` the proxy's :class:`_RemoteRefusal`
    and :class:`_RemoteSolveError`; ``error_text`` the engine's text for an error
    it raised, carried with the error.

    Args:
        route: The bound route.
        name: The engine name, one the route declares and its inventory registers.
        session: The route's host session.
    """

    def __init__(self, route: EngineRoute, name: str, session: EngineHostSession) -> None:
        entry = route.inventory.engines[name]
        super().__init__(entry.module or name, f"engine {name} on route {route.image}")
        self.__engine_name__ = name
        self.__engine_session__ = session
        values = route.inventory.values.get(name, {})
        for attr in route.inventory.names.get(name, ()):
            if attr == "deckless_start_values":
                value: object = bool(values.get(attr, False))
            elif attr == "deck_format":
                value = values.get(attr)
            elif attr == "REFUSAL_ERRORS":
                value = (_RemoteRefusal,)
            elif attr == "SOLVE_ERRORS":
                value = (_RemoteSolveError,)
            elif attr == "error_text":
                value = _error_text
            else:
                value = _RemoteFunction(session, name, attr)
            setattr(self, attr, value)

    @override
    def __repr__(self) -> str:
        return f"<remote engine {self.__engine_name__!r} ({self.__name__})>"
