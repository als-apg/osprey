"""The engine host: this Python's engine plug-ins, answered over frames.

``python -m osprey_connectors.simulation._engine_host --inventory`` writes one
JSON object stating what this Python registers and exits:

``{"protocol", "osprey", "connectors", "engines": {name: {"distribution",
"version", "module", "names": [...], "values": {"deckless_start_values",
"deck_format" when stated}}}, "registrants": {name: [distribution, ...]},
"declared_distributions": [...], "declaration_digest"}``

— read back by :func:`~osprey_connectors.simulation.engine_runtime.parse_inventory`.
``registrants`` lists every distribution registering each engine name, so a
name two distributions register is visible; ``declared_distributions`` and
``declaration_digest`` are what the image's install layer recorded in
:data:`DECLARATION_RECORD` (``[]`` and ``null`` without one).

``python -m osprey_connectors.simulation._engine_host --serve`` answers engine
calls: one JSON frame per line, requests on stdin, replies on the original
stdout, which from start-up is reserved for frames — file descriptor 1 is
pointed at stderr, so whatever an engine prints is diagnostics, never a
broken frame.

=====================  ========================================================
call                   ``{"id", "engine", "fn", "args", "kwargs"}``; a
                       callable argument travels as ``{"$callback": k}``
callback request       ``{"id", "callback": k, "args"}``, sent by the host
                       while the call runs; answered ``{"id", "result"}``
result                 ``{"id", "ok": value}``, or ``{"id", "error": {"class",
                       "is", "attrs", "text", "error_text", "traceback"}}``
=====================  ========================================================

Values travel through :mod:`osprey_connectors.simulation._engine_wire`.
``prepare`` answers with its return checked by
:func:`~osprey_connectors.simulation.engines.prepared_facts`, so it arrives as
a ``PreparedFacts`` record. An error states every membership that holds of it
(``prepare_contract``, ``facility_build``, ``facility_defect``, ``value``,
``refusal``, ``solve``), every public instance attribute of the exception, the
engine's ``error_text`` for it and the host's traceback. Every call gets a
reply.

The module is pure stdlib at import time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import IO, Any, TypeAlias

from osprey_connectors.simulation._engine_wire import _type_name, decode, encode
from osprey_connectors.simulation.engine_runtime import (
    available_engines,
    engine_module_name,
    engine_registrants,
    lookup_engine,
)
from osprey_connectors.simulation.engines import (
    ENGINE_HOST_PROTOCOL,
    OPTIONAL_NAMES,
    EnginePlugin,
    FacilityDefectError,
    PrepareContractError,
    prepared_facts,
)

__all__ = [
    "CONTRACT_NAMES",
    "DECLARATION_RECORD",
    "EngineHostFault",
    "error_body",
    "inventory",
    "main",
    "serve",
]

# A frame is a JSON object; its values are whatever the engine call carries.
_Frame: TypeAlias = dict[str, Any]  # type: ignore[explicit-any]
# A caller-side callable, standing in for the argument the caller passed.
_Callback: TypeAlias = Callable[..., object]  # type: ignore[explicit-any]

#: Where the image's install layer records the declared engine distributions
#: and the declaration's digest: ``{"distributions": [...], "digest": str}``.
DECLARATION_RECORD = Path("/opt/osprey/engine-packages.json")

#: Every name a plug-in may state: :class:`EnginePlugin`'s, then the optional ones.
CONTRACT_NAMES: tuple[str, ...] = (
    *(name for name in vars(EnginePlugin) if not name.startswith("_")),
    *OPTIONAL_NAMES,
)

_CALLBACK = "$callback"
_FACILITY_BUILD = ("osprey_facility.errors", "FacilityBuildError")


class EngineHostFault(RuntimeError):
    """A request the host cannot serve: a malformed frame, an unknown engine or name."""


# -- Inventory ---------------------------------------------------------------


def _version(distribution: str) -> str:
    if not distribution:
        return ""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return ""


def _declaration(record: Path) -> tuple[list[str], str | None]:
    if not record.is_file():
        return [], None
    data = json.loads(record.read_text(encoding="utf-8"))
    distributions = data.get("distributions", []) if isinstance(data, dict) else None
    digest = data.get("digest") if isinstance(data, dict) else None
    if not isinstance(distributions, list) or not all(isinstance(d, str) for d in distributions):
        raise ValueError(f"{record}: `distributions` is not a list of distribution names")
    if digest is not None and not isinstance(digest, str):
        raise ValueError(f"{record}: `digest` is not a string")
    return distributions, digest


def _values(plugin: object) -> dict[str, object]:
    """The values a plug-in states: ``deckless_start_values`` always, ``deck_format`` when stated."""
    values: dict[str, object] = {
        "deckless_start_values": bool(getattr(plugin, "deckless_start_values", False))
    }
    deck_format = getattr(plugin, "deck_format", None)
    if deck_format is not None:
        values["deck_format"] = str(deck_format)
    return values


def inventory(*, record: Path | None = None) -> dict[str, object]:
    """What this Python registers, as the inventory JSON states it.

    Every registered engine is imported, to read the names it states.

    Args:
        record: The install layer's declaration record; :data:`DECLARATION_RECORD`
            when ``None``. An absent record declares nothing.

    Returns:
        The inventory object.

    Raises:
        ImportError: A registered engine cannot be imported; the message names it.
        ValueError: The declaration record is malformed.
    """
    engines: dict[str, object] = {}
    for name, distribution in available_engines().items():
        try:
            plugin = lookup_engine(name)
        except Exception as exc:
            raise ImportError(
                f"engine {name!r} registered by {distribution or 'an unnamed distribution'} "
                f"cannot be imported: {exc}"
            ) from exc
        engines[name] = {
            "distribution": distribution,
            "version": _version(distribution),
            "module": engine_module_name(name) or "",
            "names": [n for n in CONTRACT_NAMES if hasattr(plugin, n)],
            "values": _values(plugin),
        }
    declared, digest = _declaration(DECLARATION_RECORD if record is None else record)
    return {
        "protocol": ENGINE_HOST_PROTOCOL,
        "osprey": _version("osprey-framework"),
        "connectors": _version("osprey-connectors"),
        "engines": engines,
        "registrants": {name: list(found) for name, found in engine_registrants().items()},
        "declared_distributions": declared,
        "declaration_digest": digest,
    }


# -- Errors ------------------------------------------------------------------


def _memberships(exc: BaseException, plugin: object) -> list[str]:
    facility = sys.modules.get(_FACILITY_BUILD[0])
    build_error = getattr(facility, _FACILITY_BUILD[1], None)
    held = {
        "prepare_contract": isinstance(exc, PrepareContractError),
        "facility_build": isinstance(build_error, type) and isinstance(exc, build_error),
        "facility_defect": isinstance(exc, FacilityDefectError),
        "value": isinstance(exc, ValueError),
        "refusal": _is_one_of(exc, getattr(plugin, "REFUSAL_ERRORS", ())),
        "solve": _is_one_of(exc, getattr(plugin, "SOLVE_ERRORS", ())),
    }
    return [name for name, holds in held.items() if holds]


def _is_one_of(exc: BaseException, classes: object) -> bool:
    try:
        return isinstance(exc, classes)  # type: ignore[arg-type]
    except TypeError:
        return False


def _attributes(exc: BaseException, fn: str | None) -> dict[str, object]:
    """Every public instance attribute the wire carries; one it cannot is left out."""
    found: dict[str, object] = {}
    for name, value in vars(exc).items():
        if name.startswith("_"):
            continue
        try:
            found[name] = encode(value, fn=fn)
        except Exception:  # an attribute the wire cannot carry stays here
            continue
    return found


def _error_text(exc: BaseException, plugin: object) -> str:
    text = getattr(plugin, "error_text", None)
    if callable(text):
        try:
            return str(text(exc))
        except Exception:  # the exception's own text stands in
            pass
    return str(exc)


def error_body(exc: BaseException, plugin: object = None, *, fn: str | None = None) -> _Frame:
    """The ``error`` body of a result frame for ``exc``.

    Args:
        exc: The exception the call raised.
        plugin: The engine that raised it, read for ``REFUSAL_ERRORS``,
            ``SOLVE_ERRORS`` and ``error_text``; ``None`` when there is none.
        fn: The engine function called, named in a wire refusal.

    Returns:
        ``{"class", "is", "attrs", "text", "error_text", "traceback"}``.
    """
    return {
        "class": _type_name(type(exc)),
        "is": _memberships(exc, plugin),
        "attrs": _attributes(exc, fn),
        "text": str(exc),
        "error_text": _error_text(exc, plugin),
        "traceback": "".join(traceback.format_exception(exc)),
    }


# -- Serving -----------------------------------------------------------------


class _Session:
    """One serving session: requests read from ``requests``, frames sent by ``send``."""

    def __init__(self, requests: IO[bytes], send: Callable[[_Frame], None]) -> None:
        self._requests = requests
        self._send = send
        self._plugins: dict[str, object] = {}

    def run(self) -> None:
        while True:
            line = self._requests.readline()
            if not line:
                return
            if not line.strip():
                continue
            self._answer(line)

    def _answer(self, line: bytes) -> None:
        call_id: object = None
        plugin: object = None
        fn: str | None = None
        try:
            frame = json.loads(line)
            if not isinstance(frame, dict):
                raise EngineHostFault("an engine call frame is not a JSON object")
            call_id = frame.get("id")
            engine, fn = frame.get("engine"), frame.get("fn")
            if not isinstance(engine, str) or not isinstance(fn, str):
                raise EngineHostFault("an engine call frame names no `engine` and `fn` strings")
            plugin = self._plugin(engine)
            target = getattr(plugin, fn, None) if fn in CONTRACT_NAMES else None
            if not callable(target):
                raise EngineHostFault(f"engine {engine!r} states no function {fn!r}")
            args = self._arguments(frame.get("args", []), call_id, fn)
            kwargs = self._arguments(frame.get("kwargs", {}), call_id, fn)
            if not isinstance(args, list) or not isinstance(kwargs, dict):
                raise EngineHostFault(
                    "an engine call frame's `args` is not a list or `kwargs` not an object"
                )
            value = target(*args, **kwargs)
            if fn == "prepare":
                model = kwargs.get("model")
                value = prepared_facts(
                    value, engine=engine, model="" if model is None else str(model)
                )
            reply: _Frame = {"id": call_id, "ok": encode(value, fn=fn)}
        except Exception as exc:
            reply = {"id": call_id, "error": error_body(exc, plugin, fn=fn)}
        self._send(reply)

    def _plugin(self, engine: str) -> object:
        if engine not in self._plugins:
            plugin = lookup_engine(engine)
            if plugin is None:
                raise EngineHostFault(f"no simulation engine {engine!r} is registered here")
            self._plugins[engine] = plugin
        return self._plugins[engine]

    def _arguments(self, value: object, call_id: object, fn: str) -> object:
        """Decode a call's arguments, turning each ``$callback`` into a callable."""
        if isinstance(value, list):
            return [self._arguments(item, call_id, fn) for item in value]
        if isinstance(value, dict):
            if len(value) == 1 and _CALLBACK in value:
                return self._callback(value[_CALLBACK], call_id, fn)
            if len(value) == 1 and "$tuple" in value and isinstance(value["$tuple"], list):
                return tuple(self._arguments(item, call_id, fn) for item in value["$tuple"])
            if not any(isinstance(k, str) and k.startswith("$") for k in value):
                return {k: self._arguments(v, call_id, fn) for k, v in value.items()}
        return decode(value, fn=fn)

    def _callback(self, key: object, call_id: object, fn: str) -> _Callback:
        def callback(*args: object) -> object:
            self._send({"id": call_id, "callback": key, "args": [encode(a, fn=fn) for a in args]})
            line = self._requests.readline()
            if not line:
                raise EngineHostFault(f"the caller closed the channel during callback {key!r}")
            reply = json.loads(line)
            if not isinstance(reply, dict) or reply.get("id") != call_id:
                raise EngineHostFault(
                    f"callback {key!r} of call {call_id!r} got no reply of its own"
                )
            if "result" not in reply:
                raise EngineHostFault(
                    f"callback {key!r} failed on the caller's side: {reply.get('error')}"
                )
            return decode(reply["result"], fn=fn)

        return callback


def serve(requests: IO[bytes], send: Callable[[_Frame], None]) -> None:
    """Answer every engine call read from ``requests`` until it ends.

    Args:
        requests: Newline-delimited call frames, and the replies to callback
            requests.
        send: Sends one frame to the caller.
    """
    _Session(requests, send).run()


def _claim_frame_channel() -> int:
    """Keep the original stdout for frames alone; point descriptor 1 at stderr."""
    sys.stdout.flush()
    channel = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return channel


def _writer(fd: int) -> Callable[[_Frame], None]:
    def send(frame: _Frame) -> None:
        try:
            payload = json.dumps(frame, allow_nan=False)
        except (TypeError, ValueError) as exc:
            payload = json.dumps(
                {
                    "id": frame.get("id"),
                    "error": error_body(EngineHostFault(f"reply cannot be sent: {exc}")),
                }
            )
        view = memoryview((payload + "\n").encode("utf-8"))
        while view:
            view = view[os.write(fd, view) :]

    return send


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m osprey_connectors.simulation._engine_host``."""
    parser = argparse.ArgumentParser(prog="python -m osprey_connectors.simulation._engine_host")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true", help="write the inventory JSON and exit")
    mode.add_argument("--serve", action="store_true", help="answer engine calls on stdin/stdout")
    options = parser.parse_args(argv)
    send = _writer(_claim_frame_channel())
    if options.inventory:
        try:
            found = inventory()
        except (ImportError, ValueError, OSError) as exc:
            sys.stderr.write(f"engine host: {exc}\n")
            return 1
        send(found)
        return 0
    serve(sys.stdin.buffer, send)
    return 0


if __name__ == "__main__":
    sys.exit(main())
