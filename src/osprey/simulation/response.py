"""A served model's response, solved in the process that imports this module.

The ``model_response_matrix`` tool runs :func:`solve_and_print` in a sandbox
child, so the engine's solve can be stopped at the executor's timeout without
taking the server with it. The module imports neither the MCP server nor its
dependencies: the child loads the simulator view, the model's engine plug-in
and nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

__all__ = [
    "CAUSES",
    "COLUMN_POSITIONS_KEY",
    "DEFAULT_KIND",
    "RESPONSE_KINDS",
    "RESULT_TAG",
    "ROW_POSITIONS_KEY",
    "solve_and_print",
]

#: The tag of the child's one result line.
RESULT_TAG = "OSPREY_MODEL_RESPONSE_MATRIX"

#: Why no matrix was answered: the request is one the engine does not answer,
#: the facility file is defective, the whole request has no solve, or the
#: model solver that solves a declared engine's model could not be asked.
CAUSES: tuple[str, ...] = ("request", "facility", "solve", "service")

#: The responses a request may ask for: the orbit readbacks' response, or the
#: first-turn response of the monitors' turn-buffer records.
RESPONSE_KINDS: tuple[str, ...] = ("orbit", "trajectory")

#: The result line's keys, and the engine answer's attributes, holding each
#: row's and each column's position along the lattice.
ROW_POSITIONS_KEY = "row_positions"
COLUMN_POSITIONS_KEY = "column_positions"

#: The kind asked for when none is named; an engine whose ``response_matrix``
#: takes no ``kind`` answers this one only.
DEFAULT_KIND = RESPONSE_KINDS[0]


def _thaw(value: Any) -> Any:
    """A plain JSON copy of a value the view froze."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _cause(exc: Exception, engine: Any) -> str | None:
    """The :data:`CAUSES` entry *exc* states for *engine*, or ``None`` for a failure."""
    from osprey_connectors.simulation.engines import FacilityDefectError

    if isinstance(exc, getattr(engine, "REFUSAL_ERRORS", ())):
        return "request"
    if isinstance(exc, FacilityDefectError):
        return "facility"
    if isinstance(exc, getattr(engine, "SOLVE_ERRORS", ())):
        return "solve"
    return None


#: How a ``response_matrix`` takes ``kind``: a parameter its signature names.
_NAMED = "named"
#: How a ``response_matrix`` takes ``kind``: through ``**kwargs``, forwarded to a
#: function this process cannot inspect (a routed engine's call crosses to its
#: host), so whether ``kind`` is taken is learned from the call.
_FORWARDED = "forwarded"


def _kind_taking(function: Any) -> str | None:
    """How *function* takes a ``kind`` keyword: :data:`_NAMED`, :data:`_FORWARDED` or ``None``."""
    import inspect

    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        return None
    if any(
        parameter.name == "kind"
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for parameter in parameters
    ):
        return _NAMED
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return _FORWARDED
    return None


def _print_refused(text: str, cause: str) -> None:
    """Print the result line refusing the request with *cause*."""
    print(RESULT_TAG, json.dumps({"refused": text, "cause": cause}), flush=True)  # noqa: T201 -- stdout carries the result line the parent reads


#: The text of the call error of a ``response_matrix`` taking no ``kind``.
_NO_KIND_TEXT = "response_matrix() got an unexpected keyword argument 'kind'"


def _rejects_kind(exc: Exception) -> bool:
    """Whether *exc* is a ``response_matrix`` refusing the ``kind`` keyword at its call.

    A routed engine's call error comes back rebuilt, its class named by
    ``remote_class``; a local one is the :class:`TypeError` itself.
    """
    name = getattr(exc, "remote_class", None)
    is_type_error = name == "TypeError" if name is not None else isinstance(exc, TypeError)
    return is_type_error and _NO_KIND_TEXT in str(exc)


def _kind_refusal(engine_module: str, kind: str) -> str:
    """The ``request`` refusal of a kind other than the default by an engine taking none."""
    return (
        f"the engine plug-in {engine_module} answers only the {DEFAULT_KIND} "
        f"response: its response_matrix takes no kind, so the {kind} response cannot "
        "be asked of it"
    )


def _positions(result: Any, name: str, count: int, engine_module: str) -> list[int] | None:
    """The engine's *name* positions as whole numbers, ``None`` when it states none.

    Raises:
        ValueError: The engine states positions that do not line up with its
            rows or columns.
    """
    stated = getattr(result, name, None)
    if stated is None:
        return None
    positions = [int(position) for position in stated]
    if len(positions) != count:
        raise ValueError(
            f"the engine plug-in {engine_module} states {len(positions)} {name} for {count} of them"
        )
    return positions


def _forwarded(engine: Any, arguments: tuple[Any, ...], kind: str, engine_module: str) -> Any:
    """The answer of a ``response_matrix`` that forwards ``kind`` to a function unseen here.

    The call carries ``kind``; one refused at the call because the function
    behind it takes none is answered as an engine taking none is: called
    again without it for the :data:`DEFAULT_KIND`, any other kind refused as a
    ``request`` naming the engine, its result line printed and ``None``
    returned.
    """
    try:
        return engine.response_matrix(*arguments, kind=kind)
    except Exception as exc:
        if not _rejects_kind(exc):
            raise
    if kind == DEFAULT_KIND:
        return engine.response_matrix(*arguments)
    _print_refused(_kind_refusal(engine_module, kind), "request")
    return None


def solve_and_print(payload: Mapping[str, Any]) -> None:
    """Solve one request and print its :data:`RESULT_TAG` line.

    Prints ``{"refused", "cause"}`` with the engine's own text when the
    engine answers no matrix: ``cause`` is ``request`` for one of the
    engine's ``REFUSAL_ERRORS``, ``facility`` for a ``FacilityDefectError``,
    ``solve`` for one of its ``SOLVE_ERRORS``. Otherwise prints ``{"rows",
    "columns", "matrix", "missing", "row_positions", "column_positions"}``:
    ``columns`` the solved correctors, possibly none, ``matrix`` one column
    each, ``missing`` each corrector whose step has no solve mapped to the
    engine's text; a line with no column carries the map of every corrector
    asked, and the tool answers it as ``nothing_answered``. The two position
    lists are the engine's, one whole number per row and per column, each
    ``null`` when the engine's answer states none. Any other exception
    raises, and no result line is printed; an engine whose positions do not
    line up with its rows or columns raises so.

    The engine decides which kinds its model serves: its ``response_matrix``
    is called with ``kind`` when it takes one, and a kind it does not serve is
    its own ``request`` refusal. One that takes none is called as it always
    was for the :data:`DEFAULT_KIND`, and any other kind is refused as a
    ``request`` naming the engine. A routed engine's ``response_matrix`` takes
    any keyword here and forwards it to its host, so whether it takes ``kind``
    is learned from the call: one refusing the keyword is answered as one
    taking none.

    Args:
        payload: ``render_root``, ``model``, ``engine_module``, ``correctors``,
            ``steps`` (each corrector's full step width in its hardware
            unit) and ``kind``, one of :data:`RESPONSE_KINDS`;
            :data:`DEFAULT_KIND` when absent.
    """
    import importlib

    from osprey_connectors.simulation.view import SimulatorView

    view = SimulatorView.of_render(payload["render_root"])
    model = view.model(payload["model"])
    engine = importlib.import_module(payload["engine_module"])
    kind = str(payload.get("kind", DEFAULT_KIND))
    taking = _kind_taking(engine.response_matrix)
    if taking is None and kind != DEFAULT_KIND:
        _print_refused(_kind_refusal(str(payload["engine_module"]), kind), "request")
        return
    arguments = (
        model.deck,
        [_thaw(binding.record) for binding in model.bindings],
        _thaw(model.settings),
        list(payload["correctors"]),
        dict(payload["steps"]),
    )
    try:
        if taking is None:
            result = engine.response_matrix(*arguments)
        elif taking == _NAMED:
            result = engine.response_matrix(*arguments, kind=kind)
        else:
            result = _forwarded(engine, arguments, kind, str(payload["engine_module"]))
            if result is None:
                return
    except Exception as exc:
        cause = _cause(exc, engine)
        if cause is None:
            raise
        _print_refused(str(exc), cause)
        return
    rows = [str(row) for row in result.rows]
    columns = [str(column) for column in result.columns]
    module = str(payload["engine_module"])
    line = {
        "rows": rows,
        "columns": columns,
        "matrix": [[float(value) for value in row] for row in result.matrix],
        "missing": {str(address): str(text) for address, text in result.unsolved.items()},
        ROW_POSITIONS_KEY: _positions(result, ROW_POSITIONS_KEY, len(rows), module),
        COLUMN_POSITIONS_KEY: _positions(result, COLUMN_POSITIONS_KEY, len(columns), module),
    }
    print(RESULT_TAG, json.dumps(line), flush=True)  # noqa: T201 -- stdout carries the result line the parent reads
