"""A simulated model's response request, resolved against the render it runs in.

The ``model_response_matrix`` tool and the application SDK's
``model_response_matrix`` both resolve their call here and run the same child
script, so the two answer one question one way. Everything is read from the
render: the simulator view's ``decks/<model>.json``, the model's wiring and
settings and its served status, and the step from the model's measurement file
in ``facility.json``. The step is the measurement file's ``corrector_delta``,
the kick-angle change ``pyaml_measure`` ``orm`` applies, converted per
corrector to the hardware width the plug-in takes through that corrector's
wiring calibration, so the physics span of every column is exactly
``corrector_delta``.

A request that cannot be resolved raises :class:`ModelRequestRefused`, which
carries the message and the remedy; each caller words it its own way.

A deployment that declares its own engine packages writes
``engine-packages.json`` into the render; a model on a declared engine is
solved by the deployment's ``model_solver`` service (the ``service`` route),
since the declared engine is installed in the engine image and not in the
caller's Python. Every other model is solved in a child of the caller (the
``local`` route). :func:`child_script` is the one switch between the two.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn

from osprey.simulation.response import (
    CAUSES,
    COLUMN_POSITIONS_KEY,
    DEFAULT_KIND,
    RESPONSE_KINDS,
    RESULT_TAG,
    ROW_POSITIONS_KEY,
)

__all__ = [
    "COLUMN_POSITIONS_KEY",
    "DEFAULT_KIND",
    "RESPONSE_KINDS",
    "RESULT_TAG",
    "ROW_POSITIONS_KEY",
    "SERVICE_DEADLINE_GRACE_S",
    "SOLVER_URL_ENV_VAR",
    "STEP_KEY",
    "UNSOLVED_KEY",
    "ModelRequest",
    "ModelRequestRefused",
    "child_payload",
    "child_script",
    "device_of",
    "engine_module",
    "line_positions",
    "resolve_model_request",
    "result_line",
    "service_body",
    "solve_script",
]

#: The measurement-file key holding the kick-angle change, in radians.
STEP_KEY = "corrector_delta"

#: The key of a solved result line mapping each unsolved corrector to its text.
UNSOLVED_KEY = "missing"

#: The variable naming the model solver's URL outright, set by a compose service
#: that reaches the solver from a network of its own (an application container).
SOLVER_URL_ENV_VAR = "MODEL_SOLVER_URL"

#: How much longer than the caller's own kill the model solver lets a solve
#: run: the caller always stops first, and the solver's kill only stops a solve
#: whose caller vanished without hanging up.
SERVICE_DEADLINE_GRACE_S = 5.0

#: How much longer than the solver's deadline the service client waits on its
#: socket for the reply; the caller's kill comes first in any case.
_REPLY_MARGIN_S = 10.0

#: The planes a corrector setpoint steers, in column order when none are named.
_PLANES = ("x", "y")

#: The keys of a child's result line for a solve.
_SOLVED_KEYS = frozenset({"rows", "columns", "matrix", UNSOLVED_KEY})


class ModelRequestRefused(ValueError):
    """A request that names no solvable response.

    Attributes:
        message: What is wrong, naming the argument, the model or the file.
        suggestion: The one remedy.
    """

    def __init__(self, message: str, suggestion: str) -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion


@dataclass(frozen=True)
class ModelRequest:
    """A resolved response request.

    Attributes:
        render_root: The directory holding the rendered ``config.yml``.
        model: The simulated model solved.
        engine_module: The module of the model's engine plug-in; ``None`` on
            the ``service`` route, where the model solver resolves it.
        correctors: The corrector setpoint addresses, one column each, in order.
        corrector_delta: The kick-angle change of every column, in radians.
        steps: Each corrector's full step width in its hardware unit.
        devices: Each corrector's device id, ``None`` when it is on none.
        view: The render's simulator view the request was resolved against.
        kind: The response asked for, one of :data:`RESPONSE_KINDS`.
        route: ``local`` when a child of the caller solves, ``service`` when
            the deployment's model solver does.
        service_url: The model solver's base URL on the ``service`` route,
            chosen for where the caller runs; ``None`` on the ``local`` route.
    """

    render_root: Path
    model: str
    engine_module: str | None
    correctors: tuple[str, ...]
    corrector_delta: float
    steps: Mapping[str, float]
    devices: Mapping[str, str | None]
    view: Any = field(default=None, repr=False, compare=False)
    kind: str = DEFAULT_KIND
    route: Literal["local", "service"] = "local"
    service_url: str | None = None


#: The remedy for a facility file the request cannot read.
_REBUILD = "Run `osprey build`; the facility file is written by the build."

#: The remedy for an engine record the request cannot read.
_REBUILD_RECORD = "Run `osprey build`; the engine record is written by the build."


def _refuse(message: str, suggestion: str) -> NoReturn:
    raise ModelRequestRefused(message, suggestion)


def engine_module(engine: str) -> str:
    """The module the engine's plug-in entry point names, without importing it.

    Raises:
        ModelRequestRefused: No plug-in is installed for ``engine``.
    """
    from osprey_connectors.simulation.engine_runtime import engine_module_name

    module = engine_module_name(engine)
    if module is None:
        _refuse(
            f"no simulation engine plug-in is installed for engine {engine!r}",
            "Install the engine's plug-in and rebuild.",
        )
    return str(module)


def _engine_record(render_root: Path) -> dict[str, Any] | None:
    """The render's engine record; ``None`` when the deployment declares no engine."""
    from osprey.deployment.engine_image import ENGINE_RECORD_FILE

    path = Path(render_root) / ENGINE_RECORD_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        _refuse(f"{path} cannot be read: {exc}", _REBUILD_RECORD)
    try:
        record = json.loads(text)
    except ValueError as exc:
        _refuse(f"{path} is not JSON: {exc}", _REBUILD_RECORD)
    if not isinstance(record, dict) or not isinstance(record.get("engines"), dict):
        _refuse(f"{path} names no declared engines", _REBUILD_RECORD)
    return record


def _url_key(render_root: Path) -> str:
    """Which of the solver's URLs a caller here dials: ``host_url`` or ``docker_url``.

    The render's ``health.auto.mcp.url_key`` is where a deployment states the
    network position of the processes its agent runs in (a web terminal is in
    a container on the host's network, where no compose name resolves). A
    render that states none is read by where this process runs: on the host,
    the loopback publish; in a container, the compose name.
    """
    import yaml

    from osprey.health.derive import in_container

    try:
        config = yaml.safe_load((Path(render_root) / "config.yml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        config = None
    stated: Any = config
    for key in ("health", "auto", "mcp", "url_key"):
        stated = stated.get(key) if isinstance(stated, Mapping) else None
    if stated in ("host_url", "docker_url"):
        return str(stated)
    return "docker_url" if in_container() else "host_url"


def _service_url(render_root: Path, record: Mapping[str, Any], model: str, engine: str) -> str:
    """The model solver URL this caller dials for *model*, chosen here, in the parent."""
    source = str(record.get("source") or "simulation/engines.yaml")
    solver = record.get("solver")
    if not isinstance(solver, Mapping):
        _refuse(
            f"model {model!r} runs on engine {engine!r}, which {source} declares, and this "
            "deployment runs no model_solver to solve it: the virtual accelerator is not deployed",
            "Deploy the virtual accelerator and run `osprey build`; model_solver runs beside it.",
        )
    stated = os.environ.get(SOLVER_URL_ENV_VAR)
    if stated:
        return stated.rstrip("/")
    url = solver.get(_url_key(render_root))
    if not isinstance(url, str) or not url:
        _refuse(f"the engine record names no model_solver URL for {model!r}", _REBUILD_RECORD)
    return url.rstrip("/")


def device_of(view: Any, address: str) -> str | None:
    """The device id the view puts ``address`` on, ``None`` when it is on none."""
    try:
        on = view.channel(address).on
    except KeyError:
        return None
    if on is None:
        return None
    device = on.get("device")
    return str(device) if device is not None else None


def _model(view: Any, model: object) -> Any:
    candidates = [entry for entry in view.physics_models() if entry.deck is not None]
    listed = ", ".join(entry.name for entry in candidates)
    if not candidates:
        _refuse("this render serves no model with a deck", "Serve a deck model and rebuild.")
    if model is None:
        if len(candidates) > 1:
            _refuse(
                f"model is omitted and this render serves more than one deck model: {listed}",
                f"Pass model as one of: {listed}.",
            )
        return candidates[0]
    for entry in candidates:
        if entry.name == model:
            return entry
    _refuse(
        f"model {model!r} is not a served deck model of this render; the served ones: {listed}",
        f"Pass model as one of: {listed}.",
    )


def _corrector_delta(render_root: Path, model: str) -> float:
    from osprey_facility import FACILITY_FILE, source_tree
    from osprey_facility.errors import FacilityFileError
    from osprey_facility.reading import load_facility

    path = render_root / FACILITY_FILE
    try:
        document = load_facility(path)
    except FileNotFoundError:
        _refuse(f"{path} does not exist", _REBUILD)
    except FacilityFileError as exc:
        _refuse(str(exc), _REBUILD)
    record: dict[str, Any] = next(
        (entry for entry in document.get("models") or [] if entry.get("name") == model), {}
    )
    measurement = record.get("measurement") or {}
    value = measurement.get(STEP_KEY)
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value == 0
    ):
        source = source_tree.keyed_file("measurement", model)
        _refuse(
            f"{source} states no {STEP_KEY}, the kick-angle step the response is solved at",
            f"Add {STEP_KEY} (radians) to {source} and rebuild.",
        )
    return float(value)


def _correctors(model: Any, correctors: object) -> dict[str, Any]:
    """The named correctors' wiring records, in column order."""
    wired = {
        binding.address: binding
        for binding in model.bindings
        if binding.engine_role == "setpoint" and binding.plane in _PLANES
    }
    if correctors is None:
        chosen = [
            binding.address
            for plane in _PLANES
            for binding in model.bindings
            if binding.address in wired and binding.plane == plane
        ]
        if not chosen:
            _refuse(
                f"{model.name} wires no corrector setpoint",
                "Wire a corrector setpoint in the model and rebuild.",
            )
        return {address: wired[address].record for address in chosen}
    if isinstance(correctors, str | bytes) or not isinstance(correctors, Sequence):
        _refuse(
            f"correctors must be a list of setpoint addresses, got {correctors!r}",
            "Pass correctors as a list of corrector setpoint addresses.",
        )
    if not correctors:
        _refuse(
            "correctors is empty",
            "Name the corrector setpoints to step, or omit correctors to step every one.",
        )
    chosen_records: dict[str, Any] = {}
    for address in correctors:
        if not isinstance(address, str) or address not in wired:
            _refuse(
                f"{address} is no corrector setpoint {model.name} wires",
                f"Use the corrector setpoint addresses {model.name} wires.",
            )
        if address in chosen_records:
            _refuse(
                f"corrector setpoint {address} appears more than once in correctors",
                "Name each corrector once.",
            )
        chosen_records[address] = wired[address].record
    return chosen_records


def _hardware_width(address: str, record: Mapping[str, Any], delta: float) -> float:
    """The hardware step whose physics span about the held value is ``delta``."""
    from osprey_connectors.simulation.engines import (
        NoInverse,
        curve_from_record,
        to_hardware,
        to_physics,
    )

    calibration = record.get("calibration") or {}
    try:
        curve = curve_from_record(calibration.get("curve"))
        inverse = curve_from_record(calibration.get("inverse"))
        held = float(record.get("default") or 0.0)
        centre = to_physics(curve, held)
        width = to_hardware(curve, inverse, centre + 0.5 * delta) - to_hardware(
            curve, inverse, centre - 0.5 * delta
        )
    except (NoInverse, ValueError, TypeError) as exc:
        _refuse(
            f"corrector {address}: its calibration gives no hardware step for "
            f"{STEP_KEY} {delta}: {exc}",
            "State an inverse for the corrector's calibration and rebuild.",
        )
    if not math.isfinite(width) or width == 0.0:
        _refuse(
            f"corrector {address}: {STEP_KEY} {delta} converts to hardware step {width}",
            f"Check the corrector's calibration and {STEP_KEY}.",
        )
    return float(width)


def _kind(kind: object) -> str:
    if not isinstance(kind, str) or kind not in RESPONSE_KINDS:
        kinds = " or ".join(repr(known) for known in RESPONSE_KINDS)
        _refuse(
            f"kind {kind!r} is not a response kind; the kinds: {kinds}",
            f"Pass kind as {kinds}, or omit it for {DEFAULT_KIND!r}.",
        )
    return kind


def resolve_model_request(
    model: object, correctors: object, *, render_root: Path, kind: object = DEFAULT_KIND
) -> ModelRequest:
    """Resolve a response request against the render it runs in.

    Args:
        model: A served deck model, or ``None`` when the render serves exactly one.
        correctors: Corrector setpoint addresses the model wires, or ``None`` for
            every one, horizontal then vertical, in wiring order.
        render_root: The directory holding the rendered ``config.yml``.
        kind: The response asked for, one of :data:`RESPONSE_KINDS`; any
            other value is refused before anything is read.

    Returns:
        The resolved request.

    A render carrying an engine record (the deployment declares engine
    packages) routes a model whose engine the record declares to the model
    solver: the caller needs no plug-in for it. A model on an engine neither
    declared nor installed here is refused naming the declaration. A render
    without an engine record resolves every model to the ``local`` route.

    Raises:
        ModelRequestRefused: The kind is unknown, the view is missing or
            defective, the engine is neither declared nor installed, or the
            argument, the model, the facility file or the engine record is at
            fault; the message names which.
    """
    chosen_kind = _kind(kind)
    from osprey_connectors.simulation.view import NoSimulatorView, SimulatorView, ViewSchemaError

    try:
        view = SimulatorView.of_render(render_root)
    except (NoSimulatorView, ViewSchemaError) as exc:
        _refuse(str(exc), "Run `osprey build`; the simulator view is written by the build.")
    chosen = _model(view, model)
    delta = _corrector_delta(Path(render_root), chosen.name)
    records = _correctors(chosen, correctors)
    steps = {
        address: _hardware_width(address, record, delta) for address, record in records.items()
    }
    engine = str(chosen.engine)
    engines = _engine_record(Path(render_root))
    module: str | None = None
    url: str | None = None
    if engines is not None and engine in engines["engines"]:
        url = _service_url(Path(render_root), engines, chosen.name, engine)
    else:
        try:
            module = engine_module(engine)
        except ModelRequestRefused:
            if engines is None:
                raise
            source = str(engines.get("source") or "simulation/engines.yaml")
            _refuse(
                f"model {chosen.name!r} runs on engine {engine!r}, which {source} does not "
                "declare and no installed plug-in registers",
                f"Declare the engine's package in {source} and run `osprey build`.",
            )
    return ModelRequest(
        render_root=Path(render_root),
        model=chosen.name,
        engine_module=module,
        correctors=tuple(records),
        corrector_delta=delta,
        steps=steps,
        devices={address: device_of(view, address) for address in records},
        view=view,
        kind=chosen_kind,
        route="local" if url is None else "service",
        service_url=url,
    )


def child_payload(request: ModelRequest) -> dict[str, Any]:
    """What the child solves, as ``osprey.simulation.response.solve_and_print`` reads it."""
    return {
        "render_root": str(request.render_root),
        "model": request.model,
        "engine_module": request.engine_module,
        "correctors": list(request.correctors),
        "steps": dict(request.steps),
        "kind": request.kind,
    }


def service_body(request: ModelRequest, *, timeout_s: float) -> dict[str, Any]:
    """The model solver's request body for *request*, solved within *timeout_s*.

    ``deadline_s`` is *timeout_s* plus :data:`SERVICE_DEADLINE_GRACE_S`, held
    to the solver's ceiling, so the caller's own kill fires first.
    """
    from osprey.services.model_solver.server import DEFAULT_MAX_DEADLINE_S

    return {
        "model": request.model,
        "correctors": list(request.correctors),
        "steps": dict(request.steps),
        "kind": request.kind,
        "deadline_s": min(float(timeout_s) + SERVICE_DEADLINE_GRACE_S, DEFAULT_MAX_DEADLINE_S),
    }


#: The service client: the standard library only, its inputs baked in as
#: literals. It prints the solver's result line verbatim; a solver it cannot
#: reach or that refuses the call prints a ``service`` refusal; a solve the
#: solver stopped at its deadline, or one that ended without a line, prints
#: nothing and exits nonzero with the reason on stderr.
_SERVICE_CLIENT = """\
import json, sys, urllib.error, urllib.request
URL = {url}
BODY = json.loads({body})
TAG = {tag}

def refuse(text):
    print(TAG, json.dumps({{"refused": text, "cause": "service"}}), flush=True)
    sys.exit(0)

request = urllib.request.Request(
    URL, data=json.dumps(BODY).encode("ascii"),
    headers={{"Content-Type": "application/json"}}, method="POST",
)
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
    with opener.open(request, timeout={timeout}) as response:
        reply = json.loads(response.read())
except urllib.error.HTTPError as exc:
    try:
        text = json.loads(exc.read()).get("error") or exc.reason
    except Exception:
        text = exc.reason
    refuse(f"the model_solver at {{URL}} refused the request ({{exc.code}}): {{text}}")
except (urllib.error.URLError, OSError, ValueError) as exc:
    reason = getattr(exc, "reason", exc)
    refuse(f"the model_solver at {{URL}} cannot be reached: {{reason}}")
if reply.get("timed_out"):
    sys.stderr.write("the model_solver stopped the solve at its deadline\\n")
    sys.exit(3)
line = reply.get("line")
if line is None:
    sys.stderr.write(str(reply.get("stderr_tail") or ""))
    sys.exit(4)
print(TAG, json.dumps(line), flush=True)
"""


def child_script(request: ModelRequest, *, timeout_s: float | None = None) -> str:
    """The script a child interpreter runs, killed by its caller at *timeout_s*.

    On the ``local`` route, one call to the child's solve. On the ``service``
    route, a standard-library client posting :func:`service_body` to the model
    solver the resolver chose, printing the solver's result line verbatim.

    Raises:
        ValueError: A ``service`` request is given no *timeout_s*: the solver's
            deadline is derived from it.
    """
    if request.route == "service":
        if timeout_s is None:
            raise ValueError("a service request's child script needs the caller's timeout_s")
        from osprey.services.model_solver import RESPONSE_MATRIX_PATH

        body = service_body(request, timeout_s=timeout_s)
        return _SERVICE_CLIENT.format(
            url=repr(f"{request.service_url}{RESPONSE_MATRIX_PATH}"),
            body=repr(json.dumps(body, ensure_ascii=True)),
            tag=repr(RESULT_TAG),
            timeout=repr(float(body["deadline_s"]) + _REPLY_MARGIN_S),
        )
    return solve_script(child_payload(request))


def solve_script(payload: Mapping[str, Any]) -> str:
    """The script that solves *payload* (a :func:`child_payload`) in this interpreter."""
    return (
        "from osprey.simulation.response import solve_and_print\n"
        f"solve_and_print({json.dumps(dict(payload), ensure_ascii=True)})\n"
    )


def result_line(stdout: str) -> dict[str, Any] | None:
    """The child's last :data:`RESULT_TAG` line, parsed; ``None`` when it printed none.

    A refusal line counts only with a cause of :data:`CAUSES`; a solved line
    only with ``rows``, ``columns``, ``matrix`` and :data:`UNSOLVED_KEY`. The
    positions are no condition: read them with :func:`line_positions`.

    Raises:
        ValueError: The last tagged line is not JSON.
    """
    prefix = RESULT_TAG + " "
    lines = [line[len(prefix) :] for line in stdout.splitlines() if line.startswith(prefix)]
    if not lines:
        return None
    value = json.loads(lines[-1])
    if not isinstance(value, dict):
        return None
    if "refused" in value:
        return value if value.get("cause") in CAUSES else None
    if value.keys() >= _SOLVED_KEYS:
        return value
    return None


def line_positions(line: Mapping[str, Any]) -> tuple[list[int] | None, list[int] | None]:
    """A solved line's row and column positions, each ``None`` when the line states none.

    A position is a lattice element index: counted from the deck's first
    element for the ``orbit`` kind, from the injection element in the order
    the bunch meets the elements for the ``trajectory`` kind. A line without
    the key, with ``null``, or with a list that does not line up with its
    rows or columns states none; nothing is filled in.

    Args:
        line: A solved line, as :func:`result_line` returns it.

    Returns:
        ``(row_positions, column_positions)``, aligned with the line's
        ``rows`` and ``columns``.
    """

    def stated(key: str, count: int) -> list[int] | None:
        value = line.get(key)
        if not isinstance(value, list) or len(value) != count:
            return None
        if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            return None
        return list(value)

    return (
        stated(ROW_POSITIONS_KEY, len(line["rows"])),
        stated(COLUMN_POSITIONS_KEY, len(line["columns"])),
    )
