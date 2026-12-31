"""The queueserver RE-worker startup script: devices, plans, and the document plane.

A copy of this file, staged in a directory of its own by
:func:`stage_startup_script`, is handed to ``start-re-manager`` in the
``queueserver`` container as its ``--startup-script``. The manager spawns the RE
worker, which ``exec``s this file into the worker's namespace (with
``__name__`` patched to ``"__main__"``) and then scans that namespace for the
``RE`` instance, the plans, and the devices it will expose over its 0MQ
control channel. Everything the worker can ever run therefore has to be built
here, in this process — the bridge is a client of the manager, not its parent.

Three things are assembled, in this order:

1. **Devices** — the connector-mediated plan devices
   ``devices.connector.build_devices`` builds from the device file named by
   ``BLUESKY_DEVICES_FILE``, exactly as the bridge's in-process wiring built
   them: every plan read goes
   through ``connector.read_channel`` and every plan write through
   ``connector.write_channel_checked``. Moving execution out of the bridge
   moves the reference monitor here with it — there is no raw Channel Access
   in this process either.
2. **Plans** — the bridge's own layered plan catalog (``plan_loader``, driven
   by the same ``BLUESKY_PLAN_DIRS`` the bridge reads), each catalog entry
   exposed as a named generator function whose ``**kwargs`` are validated
   back into that plan's ``PARAMS`` model and whose device names resolve
   against the device set built in step 1.
3. **The document plane** — a ``TiledWriter`` subscription (gated on
   ``BLUESKY_TILED_URI``) for durable run data, and a
   ``bluesky.callbacks.zmq`` ``Publisher`` (gated on
   ``BLUESKY_ZMQ_PUBLISH_ADDR``) that streams every document to the
   ``zmq.Proxy`` the bridge runs, which is how the bridge's live-row buffer
   sees a run it is no longer executing itself. Both subscriptions are
   fault-isolated: a Tiled outage or a dead proxy degrades telemetry, it never
   aborts a plan.

**Browse-only is the failure mode.** With no readable device file — the mock
connector case — no devices are built, no plans are registered, and the
namespace ends up holding only ``RE``. The script does not raise: the manager
comes up healthy with an empty allowed-plan list, so the queue surface is
fail-closed (nothing to enqueue) instead of offering plans that would fail at
execution time against devices that were never built.

Self-contained on purpose: this module reads its own env and builds its own
connector rather than importing the bridge's in-process runner wiring, which
the queue backend replaces. It runs in a different container from ``app.py``
and must keep working when that wiring is gone. The one thing it does import
from the bridge's side is ``queue_backend``'s lane resolver — which machine
this worker binds to is the same question the bridge answers on its capability
record, and one ladder is what keeps the two containers from describing the
lane differently.

**NEVER use a relative import in this file — not even inside a function.** In
production this module is not imported at all: it is the manager's
``--startup-script``, and upstream's ``load_startup_script`` ``exec``s the file
with ``__name__`` patched to ``"__main__"`` and no ``__package__``, so ``from
.devices import ...`` raises ``ImportError: attempted relative import with no
known parent package`` and the worker environment never opens. Spell every
import absolutely (``from osprey.services.bluesky_bridge... import``). The unit
tests import this module normally, as a package member, where relative imports
resolve fine — so they cannot catch a regression here; the AST pin in
``tests/services/bluesky_bridge/test_qserver_startup.py`` is what does.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger("osprey.services.bluesky_bridge.qserver_startup")

DEVICES_FILE_ENV = "BLUESKY_DEVICES_FILE"
"""Path to the worker's device file, as mounted into this container.

Its presence *is* the substrate switch. The file lists every channel this
worker exposes as a scan device, so a deploy that mounts one gets real
connector-mediated devices and a deploy that does not is browse-only — there is
no separate on/off flag to keep in step with it. Unset, or naming something
this process cannot read as a file, means no devices are built."""

TILED_URI_ENV = "BLUESKY_TILED_URI"
"""Tiled server URI. Absent means no ``TiledWriter`` subscription at all."""

TILED_API_KEY_ENV = "BLUESKY_TILED_API_KEY"
"""Tiled API key. Grants catalog access only, never launch authority."""

ZMQ_PUBLISH_ADDR_ENV = "BLUESKY_ZMQ_PUBLISH_ADDR"
"""Address of the bridge's ``zmq.Proxy`` in-side, which this process's
``Publisher`` connects to. Absent means no document publishing — the bridge
then has no live rows for a run, and falls back to Tiled."""

ZMQ_CURVE_SECRET_KEY_ENV = "BLUESKY_ZMQ_CURVE_SECRET_KEY"  # noqa: S105 -- names an environment variable, holds no secret
"""Path to *this* process's CURVE secret certificate (the ``ClientCurve``
client half). Set together with :data:`ZMQ_CURVE_SERVER_PUBLIC_KEY_ENV`."""

ZMQ_CURVE_SERVER_PUBLIC_KEY_ENV = "BLUESKY_ZMQ_CURVE_SERVER_PUBLIC_KEY"
"""Path to the bridge proxy's public CURVE certificate. Set together with
:data:`ZMQ_CURVE_SECRET_KEY_ENV`; setting exactly one of the two is a
misconfiguration and is refused rather than silently publishing unencrypted."""

CONNECT_TIMEOUT = 30.0
"""Seconds :func:`create_connector` waits for the control system to connect.
Generous enough for real Channel Access connects (IOC startup, network
hiccups), bounded so a dead IOC fails the environment open instead of hanging
the manager forever. It covers the connect alone: reading a facility's device
file and building its devices asks nothing of the control system, and takes as
long as the file is large."""


def resolve_control_system_type() -> str:
    """The connector type this worker builds, by the lane resolution ladder.

    A single-lane deployment — every project rendered before the lane axis
    existed — declares no target, and the ladder's first rung is then exactly
    what this function has always answered: ``control_system.type``, fail-SAFE
    to the factory's own fallback when the config cannot be read at all — the
    simulator, which an unreadable config serves in process, so it never
    touches Channel Access. A lane that DOES declare a target
    resolves through it instead, which is how two lanes over one mounted
    config.yml build two different connectors.

    Delegated to ``queue_backend`` rather than restated here even though this
    module is otherwise self-contained: the ladder decides which machine this
    worker's devices bind to, and the bridge beside it publishes the same
    answer on its capability record. Two spellings of that is one of them
    being wrong about a machine somebody can move.
    """
    from osprey.services.bluesky_bridge.queue_backend import resolve_lane_connector_type

    return resolve_lane_connector_type()[0]


def worker_writes_enabled() -> bool:
    """Whether this worker could be allowed to write to the machine its lane addresses.

    The startup half of the write verdict
    (:func:`~osprey.services.bluesky_bridge.queue_backend.lane_tier_allows`):
    :func:`osprey_connectors.posture_store.backstop_verdict` allows (the run is
    not read-only and the login tier allows writes), and the lane is not
    degraded. Stated at startup so a worker that can never write says so,
    rather than leaving an operator to discover it on a refused write.

    It is not the decision on any write. Each write a plan makes is decided by
    the connector's own verdict, for the owner the plan wrapper bound from the
    queue item, with that owner's switch read at the moment of the write.

    A DEGRADED lane (rung 3 of the ladder) is always ``False``: it was built as
    the deployment baseline while addressing a machine this deployment cannot
    resolve, and the connector refuses each of its writes for that reason.

    False whenever the config cannot be read.
    """
    from osprey.services.bluesky_bridge.queue_backend import lane_tier_allows
    from osprey_connectors.config import get_config_value

    try:
        section = get_config_value("control_system", {})
    except (FileNotFoundError, KeyError, RuntimeError):
        return False
    return lane_tier_allows(section)


def build_connector_config(control_system_type: str, section: Any) -> dict[str, Any]:
    """The ``type_config`` mapping ``ConnectorFactory`` consumes for ``control_system_type``.

    *section* is the deployment's ``control_system:`` mapping, which together
    with the type decides the connector's wire
    (:func:`osprey_connectors.types.connector_transport`). A connector that
    speaks Channel Access gets a gateway-less config with a connect timeout: a gateway-less config makes
    ``connect()`` skip the block that sets process-wide ``EPICS_CA_*`` env, so
    the compose-inherited ``EPICS_CA_NAME_SERVERS`` survives untouched. Anything
    else is forwarded through with no type-specific config but its venue — the
    simulator served in process keeps ``serving: in_process`` — so an unrecognized
    value surfaces as ``ConnectorFactory``'s own "Unknown control system type"
    error rather than being silently mis-wired to a connector nobody asked for.

    Forwarding is not an offer to run plans on it: this connector type does not
    execute plans. What keeps such a type away from a worker is the lane
    renderer, which never renders one for it, and the sentence an operator reads
    about it is the lane's capability report
    (``REASON_UNSUPPORTED_CONNECTOR`` in
    :mod:`osprey.services.bluesky_bridge.queue_backend`).
    """
    from osprey_connectors.call_timeout import DEFAULT_TIMEOUT_S, TIMEOUT_KEY
    from osprey_connectors.types import (
        IN_PROCESS,
        SERVING_LEAF,
        TRANSPORT_CA,
        TRANSPORT_IN_PROCESS,
        connector_transport,
    )

    transport = connector_transport(section, control_system_type)
    if transport == TRANSPORT_CA:
        return {
            "type": control_system_type,
            "connector": {control_system_type: {TIMEOUT_KEY: DEFAULT_TIMEOUT_S}},
        }
    # The venue travels with the type, so the factory builds the simulator the
    # section serves in process rather than its container.
    block = {SERVING_LEAF: IN_PROCESS} if transport == TRANSPORT_IN_PROCESS else {}
    return {"type": control_system_type, "connector": {control_system_type: block}}


async def create_connector() -> Any:
    """Construct and connect the worker's single long-lived OSPREY connector.

    One connector per worker process, shared by every device: the same
    "connector is the single control-system interface" shape the bridge used
    when it executed plans in-process.
    """
    from osprey.services.bluesky_bridge.queue_backend import (
        require_lane_target,
        resolve_lane_connector_type,
    )
    from osprey_connectors.config import get_config_value
    from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

    control_system_type, lane_degraded = resolve_lane_connector_type()
    if lane_degraded:
        logger.warning("qserver_startup: %s", lane_degraded)
    try:
        section = get_config_value("control_system", {})
    except (FileNotFoundError, KeyError, RuntimeError):
        section = {}
    register_builtin_connectors()  # idempotent; must run before create
    # A degraded lane was built as the baseline type while addressing a
    # machine this config never tied to that type, so the type's limits block
    # does not describe it. `per_type_limits=False` leaves the instance without a
    # type stamp, and that changes two things `connect()` does: the limits
    # validator it loads keys on the deployment-wide
    # `control_system.limits_checking` block, the only limits posture the
    # config has ever stated about this lane, and the limits refusals and
    # warnings name those deployment-wide keys. Nothing else moves: `connect()`
    # takes its gateways and timeouts from `type_config`, which is the same
    # either way.
    #
    # The TARGET stamp is kept, and it is what refuses a degraded lane's
    # writes: rung 3 is reached precisely because the lane declared a target
    # this deployment cannot resolve, so the connector's verdict answers each
    # write `target_unknown`, which is also what `worker_writes_enabled`
    # reports.
    connector, type_config = ConnectorFactory.build_control_system_connector(
        build_connector_config(control_system_type, section),
        # This lane's OWN target, not the deployment baseline: a two-lane
        # deployment is exactly where the two differ, and the machine this
        # worker drives is the one its lane declares.
        control_target=require_lane_target("build the worker's connector"),
        per_type_limits=not lane_degraded,
    )
    try:
        await asyncio.wait_for(connector.connect(type_config), CONNECT_TIMEOUT)
    except TimeoutError as exc:
        raise TimeoutError(
            f"the {control_system_type} control system did not connect within {CONNECT_TIMEOUT:g} s"
        ) from exc
    logger.info(
        "qserver_startup: connected the worker's OSPREY connector (type=%s, %s, %s)",
        control_system_type,
        type(connector).__name__,
        "write tier allows writes; each write still needs its owner's switch"
        if worker_writes_enabled()
        else "cannot write (tier never, read-only run, or degraded lane)",
    )
    return connector


async def build_devices(
    env: Mapping[str, str] | None = None, *, connector: Any = None
) -> dict[str, Any]:
    """Build the worker's connector-mediated device set from the device file.

    The substrate is enabled exactly when :data:`DEVICES_FILE_ENV` is set *and*
    names a file this process can read — file presence is the switch, so there
    is no second flag that can disagree with it.

    Returns an empty mapping when the substrate is disabled (browse-only) or
    when the device file names no devices at all. A caller treats an empty
    result as "this worker cannot execute plans", which is exactly what
    :func:`build_namespace` does with it.

    Args:
        env: Environment mapping to read; defaults to ``os.environ``.
        connector: An already-connected OSPREY connector to mediate every
            device's reads and writes. Defaults to constructing one via
            :func:`create_connector`.

    Returns:
        Mapping of device name to connected device.

    Raises:
        ValueError: ``BLUESKY_SETTLE_TIMEOUT_S`` or ``BLUESKY_SETTLE_TOLERANCE``
            is set to a value the settle loop cannot use. A worker that came up
            anyway would carry the fault to the first write of the first plan
            and abort it there, so an unusable budget fails the boot instead.
    """
    env = os.environ if env is None else env
    devices_file = (env.get(DEVICES_FILE_ENV) or "").strip()
    if not devices_file:
        logger.info(
            "qserver_startup: %s is not set — building no devices (browse-only worker)",
            DEVICES_FILE_ENV,
        )
        return {}

    path = Path(devices_file)
    if not path.is_file() or not os.access(path, os.R_OK):
        logger.warning(
            "qserver_startup: %s names %r, which this worker cannot read as a file — "
            "building no devices (browse-only worker)",
            DEVICES_FILE_ENV,
            devices_file,
        )
        return {}

    # Absolute, not relative — see the module docstring: this file is exec'd as
    # a script with no package context, so `from .devices import ...` cannot
    # resolve and takes the whole worker environment down with it.
    from osprey.services.bluesky_bridge.devices import connector as connector_devices
    from osprey.services.bluesky_bridge.devices._specs_from_file import specs_from_file

    # The settle budgets every ConnectorSettable.set() reads per move, parsed
    # once here: they are read inside the RunEngine, where a ValueError aborts
    # a plan an operator is waiting on.
    connector_devices.settle_timeout_s()
    connector_devices.settle_tolerance()

    specs = specs_from_file(path)
    if not (specs.settables or specs.readables or specs.triggerables or specs.detectors):
        logger.warning(
            "qserver_startup: device file %r names no devices; this worker will expose no plans",
            devices_file,
        )
        return {}

    if connector is None:
        connector = await create_connector()

    from osprey_connectors.types import is_simulated

    devices = dict(
        await connector_devices.build_devices(
            specs.settables,
            specs.readables,
            connector,
            simulated=is_simulated(resolve_control_system_type()),
            triggerables=specs.triggerables,
            detectors=specs.detectors,
        )
    )
    logger.info(
        "qserver_startup: built %d connector-mediated device(s) "
        "(%d setpoint(s), %d triggerable(s), %d readback(s), %d detector(s))",
        len(devices),
        len(specs.settables),
        len(specs.triggerables),
        len(specs.readables),
        len(specs.detectors),
    )
    return devices


def _declared_devices(schema: Any, params: Any, devices: Mapping[str, Any]) -> dict[str, Any]:
    """The devices one plan may resolve: the channels its params *declare*.

    A plan's ``PARAMS`` model declares, per field, whether the channels named
    there are movable (the plan drives them), triggered (it fires them, waits
    and records them) or readable (it records them).
    That declaration is the plan's whole claim on this worker, so it is also
    the bound: the mapping built here holds the declared channels and nothing
    else, and a plan reaching for a device it never declared finds it absent
    however many devices the worker actually built.

    Names the worker did not build are simply left out rather than raising —
    the wrapper's own handler is what turns that into a legible failure, and it
    treats both misses the same way.
    """
    # Absolute, not relative — see the module docstring.
    from osprey.services.bluesky_bridge.plan_fields import declared_channels

    return {name: devices[name] for name in declared_channels(schema, params) if name in devices}


def _make_plan_function(
    spec: Any, devices: Mapping[str, Any]
) -> Callable[..., Generator[Any, Any, Any]]:
    """Wrap one catalog ``PlanSpec`` as a qserver-executable plan function.

    The wrapper is a *generator function* by necessity, not by style:
    queueserver's namespace scan (``existing_plans_and_devices_from_nspace``)
    only recognizes generator functions as plans and silently ignores everything
    else, so a plain function returning ``spec.plan(...)`` would make the plan
    invisible to the manager. The consequence is that ``**kwargs`` validation
    happens on first iteration — when the RunEngine starts the item — rather
    than at call time; queueserver reports that as a failed item with the
    pydantic error attached, which is the legible outcome either way.

    ``**kwargs`` (VAR_KEYWORD) is the whole parameter surface: the queue item's
    ``kwargs`` ARE the plan's ``PARAMS`` fields, reconstructed here via
    ``spec.schema.model_validate``. That keeps one schema — the plan's own
    pydantic model, already served to the panels by ``GET /plans`` — as the
    single validation authority, instead of restating it as a Python signature
    for queueserver to re-derive. An item the bridge queued states every
    parameter (`plan_fields.resolve_plan_args`), so validation here fills no
    default and calls no factory; it is what refuses an item put on the queue
    outside the bridge, whose defaults it fills.

    Device names inside ``params`` are resolved against ``devices`` by
    ``spec.plan`` itself — but only against the channels the params *declare*
    (see :func:`_declared_devices`), never the worker's whole device set. A
    name the plan cannot resolve surfaces as a ``KeyError`` saying which of the
    two reasons applies — the worker never built it, or the parameter naming it
    declares no channel role — and listing what this worker actually has,
    rather than a bare key.

    A declared device the plan triggers -- one whose ``trigger_writes()`` states
    a write -- must be named under a triggered field and under no other; the
    wrapper refuses the run before the plan is built otherwise
    (``preflight.refuse_misdeclared_triggers``). Two declared devices that record
    one data key -- a detector and a readable of one of its results -- refuse
    the run there too, before anything is written
    (``preflight.refuse_colliding_data_keys``).

    Those declared channels are also what the run's pre-flight probes: the last
    thing the wrapper does before the plan is built is ask the connector
    whether every address they touch answers, and refuse the run if any does
    not (``preflight.probe_before_motion``, shared with the session-plan
    wrapper so the two cannot refuse an operator differently).

    **The whole body runs inside ``bind_owner``.** A queued item carries the
    person it belongs to as ``RESERVED_OWNER_KWARG``, and that key is what lets
    the write monitor gate this run against *their* tier and switch rather
    than against the worker account's. ``bind_owner`` pops it before
    ``model_validate`` ever sees the kwargs — so a plan is never handed an
    argument it does not declare — and holds it as context for the body.

    The block has to span the generator, not just the call: a generator's body
    is entered on the first ``next`` and re-entered at every message after it,
    so ``return (yield from plan)`` inside the ``with`` is what keeps the owner
    set across every yield, and closing the generator — which is what an
    aborted run does — is what resets it. The context variable is set in
    whichever context advances the generator, which for a run is the
    RunEngine's own thread: everything the RunEngine schedules from there
    (including the task a device's ``AsyncStatus`` wraps a write into) inherits
    it, and the gate is decided on that async path, never after a thread or
    executor hop that would start from a fresh context.

    A refused write earns exactly one warning line, naming who the refusal was
    decided for, and is then re-raised untouched: queueserver reports it as the
    item's ``Plan failed: {ex}`` and the bridge publishes that as the run's
    error, so the reference monitor's own wording is what reaches the operator.
    The line is written by ``preflight.warn_if_write_refused``, shared with the
    session-plan wrapper for the same reason the pre-flight is, and it is that
    seam — not this handler — that knows a refusal out of a device's ``set()``
    reaches a plan wrapped in the RunEngine's own failure rather than as
    itself.

    **A launch writes only what its plan declares.** The plan runs through
    ``plan_writes.held_to_declaration``, shared with the session-plan wrapper:
    every message's writes are read from its device's own statement before the
    RunEngine sees it, a device that can write but states nothing refuses the
    launch, and a plan whose metadata does not say ``writes: true`` is refused
    at its first write, before that write is sent. A plan with no authoring
    metadata declares no writes and is refused the same way. The run's write
    authorization is surveyed from the same statements, after the declaration
    check (``write_grant.run_under_grant``), so a launch refused for a write
    asks nobody.

    **No trigger writes after the run ends.** Every end of the generator other
    than the plan's own return -- an abort, a stop, a close, an exception --
    cancels every declared device's unfinished trigger before it travels on
    (``preflight.cancel_unfinished_triggers``). The plan's own return cancels
    nothing.

    **No move is left unstopped while the run may still write.** The plan the
    grant runs is the plan inside ``preflight.stopping_unfinished_moves``: when
    it returns or raises, every declared positioner with an unfinished move is
    stopped while the run's write authorization still stands, and a stop that
    was refused or failed ends the run with ``preflight.PositionerStopError``
    naming the positioner, raised from what ended the plan. A refusal that
    ended the plan is still logged as the refusal it is.
    """
    # Absolute, not relative — see the module docstring. Imported at wrapper
    # build time rather than inside the generator so a missing pre-flight is a
    # startup failure, not a surprise on the first run.
    from osprey.services.bluesky_bridge.preflight import (
        PositionerStopError,
        available_devices_phrase,
        cancel_unfinished_triggers,
        probe_before_motion,
        refuse_colliding_data_keys,
        refuse_misdeclared_triggers,
        stopping_unfinished_moves,
        warn_if_write_refused,
    )
    from osprey.services.bluesky_bridge.write_grant import run_under_grant
    from osprey_connectors.posture_store import bind_owner, current_owner

    declares_writes = spec.metadata is not None and spec.metadata.writes

    def plan_function(**kwargs: Any) -> Generator[Any, Any, Any]:
        with bind_owner(kwargs) as clean:
            params = spec.schema.model_validate(clean)
            declared = _declared_devices(spec.schema, params, devices)
            refuse_misdeclared_triggers(spec.name, spec.schema, params, declared)
            refuse_colliding_data_keys(spec.name, declared)
            yield from probe_before_motion(spec.name, declared)
            try:
                plan = spec.plan(declared, params)
            except KeyError as exc:
                missing = exc.args[0] if exc.args else "<unknown>"
                if missing in devices:
                    raise KeyError(
                        f"plan {spec.name!r} referenced device {missing!r}, which its parameters "
                        f"do not declare as a movable, triggered or readable channel — a plan "
                        f"resolves only the channels it declares; available devices: "
                        f"{available_devices_phrase(devices)}"
                    ) from exc
                raise KeyError(
                    f"plan {spec.name!r} referenced device {missing!r}, which this worker "
                    f"did not build; available devices: {available_devices_phrase(devices)}"
                ) from exc
            try:
                try:
                    return (
                        yield from run_under_grant(
                            spec.name,
                            declares_writes,
                            lambda: spec.plan(declared, params),
                            stopping_unfinished_moves(spec.name, declared, plan),
                        )
                    )
                except Exception as exc:
                    # Everything, because a refusal wears two shapes and the seam
                    # that knows both is the one that decides whether this is one
                    # — catching by class here would mean naming the RunEngine's
                    # wrapper exception in both wrappers and catching the shape
                    # rather than the event. The owner is asked as the ladder
                    # answers it, which is the owner the verdict was decided for.
                    # Nothing is handled: whatever this is travels on untouched.
                    cause = exc.__cause__
                    stopped = isinstance(exc, PositionerStopError) and cause is not None
                    refusal = cause if stopped and cause is not None else exc
                    warn_if_write_refused(logger, spec.name, current_owner(), refusal)
                    raise
            except BaseException:
                # Every end of the run but the plan's own return: an abort, a
                # stop, a close, a failure. No unfinished trigger may write
                # after it.
                cancel_unfinished_triggers(declared)
                raise

    plan_function.__name__ = spec.name
    plan_function.__qualname__ = spec.name
    plan_function.__doc__ = spec.description or f"OSPREY catalog plan {spec.name!r}."
    # REAL annotation objects, not the PEP 563 strings this module's
    # `from __future__ import annotations` would otherwise leave behind.
    # Upstream builds each plan's validation model straight off
    # `inspect.signature`, wrapping a VAR_KEYWORD parameter's annotation as
    # `typing.Dict[str, <annotation>]` and handing it to `pydantic.create_model`.
    # A STRING there is an unresolvable forward reference in pydantic's own
    # namespace, and the manager then refuses EVERY enqueue with
    # "`Model` is not fully defined; you should define `Any`" — a failure that
    # looks like a plan problem and is really an annotation-representation
    # problem. Rebinding here keeps the future-import (which the rest of the
    # file wants) without making this one wrapper uninspectable.
    plan_function.__annotations__ = {"kwargs": Any, "return": Generator[Any, Any, Any]}
    return plan_function


def build_plan_functions(
    devices: Mapping[str, Any], plans: Mapping[str, Any] | None = None
) -> dict[str, Callable[..., Generator[Any, Any, Any]]]:
    """Expose every catalog plan as a named, queueserver-executable plan function.

    Args:
        devices: The worker's device set; each plan function closes over it.
        plans: Catalog to expose, as ``plan_loader``'s ``{name: PlanSpec}``.
            Defaults to ``get_facility_plans().plans`` — the same layered
            catalog (``shipped``/``preset``/``facility``/``session``, driven by
            ``BLUESKY_PLAN_DIRS``) the bridge serves from ``GET /plans``, so the
            two surfaces cannot drift.

    Returns:
        Mapping of plan name to generator function, ready to drop into the
        worker namespace. A plan whose name is not a Python identifier is
        skipped with a warning: the namespace key IS the name queueserver
        exposes, and a non-identifier key would be unreachable anyway.
    """
    if plans is None:
        # Absolute, not relative — see the module docstring.
        from osprey.services.bluesky_bridge.plan_loader import get_facility_plans

        plans = get_facility_plans().plans

    functions: dict[str, Callable[..., Generator[Any, Any, Any]]] = {}
    for name, spec in plans.items():
        if not name.isidentifier():
            logger.warning(
                "qserver_startup: skipping plan %r — not a valid Python identifier, "
                "so it cannot be exposed in the worker namespace",
                name,
            )
            continue
        functions[name] = _make_plan_function(spec, devices)
    return functions


PREVIEW_MOVE_CAP = 200
"""Most channel moves one :func:`preview_plan` response carries back.

A bound on the *payload*, not on the walk: past the cap the preview stops
collecting moves but keeps counting them, so ``total_moves`` is always the
exact number of moves the run would make and ``truncated`` says whether the
list is the whole trajectory or its opening slice.

Sized against what reads it. The one consumer is the approval prompt, which
names a handful of moves from each end of the trajectory and elides the middle
as a count, so a couple of hundred is already a generous slice and ten thousand
was payload nothing asked for. Keeping it small also keeps the *contract* cheap
to test: proving that the list truncates while the total stays exact needs a
plan of just over ``PREVIEW_MOVE_CAP`` moves, and the walk that proves it costs
in proportion. It says nothing about how large a plan can be previewed — the
walk runs to exhaustion whatever this is, and a plan too long to walk inside the
caller's budget comes back ``function_timeout`` regardless of the cap.
"""

PREVIEW_ERROR_CHARS = 2000
"""Length bound on a failed preview's ``error`` text. A pydantic validation
report over a deeply nested params model can run to many kilobytes, and this
payload crosses a 0MQ hop to end up in an operator's approval prompt; the head
of the message names the offending field, which is the part that is worth
carrying."""


def _preview_channel(obj: Any) -> str:
    """The channel label to report for a message's target object.

    ``name`` is what every device in this worker's namespace is keyed by, and
    it is the same string a plan's movable/readable fields name, so the
    trajectory joins directly to the params an operator is approving. Falls
    back to ``repr`` for a target that carries no name rather than dropping the
    move — a move whose channel cannot be labeled is still a move.
    """
    name = getattr(obj, "name", None)
    if isinstance(name, str) and name:
        return name
    return repr(obj)


_UNANSWERED_COMMANDS = frozenset({"read", "locate"})
"""The messages whose answer a plan may compute its next move from.

A RunEngine sends back what the device reported; a walk reads no device and
sends back nothing. They are the messages the write survey gets real answers
for (``write_grant.survey_writes``)."""


class _UnansweredWalkError(Exception):
    """A walked plan raised after the walk answered a device message with nothing.

    The walk answers every message with ``None``. A plan that moves relative to
    where a device sits asks for that position first, and what it then does
    with ``None`` is not a fault in its parameters. The text names the last such
    message and its device, then the plan's own error. The plan's cleanup
    (closing the run, unstaging) is walked between the two, so the message is
    the last one answered with nothing, not the last one walked.
    """


def walk_launch(
    messages: Any, *, cap: int = PREVIEW_MOVE_CAP
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Walk a plan's message stream read-only, collecting the moves and writes it would make.

    Pure iteration, and that is the whole safety argument: a bluesky plan is a
    generator of *instructions*, and every instruction that changes machine
    state is carried out by the RunEngine when it consumes one. Walking the
    stream here — no RunEngine, nothing sent back into the generator, no device
    method that does I/O called (``set_writes`` / ``trigger_writes`` are pure) —
    reads what the plan would drive without driving any of it.

    Moves are the ``set`` messages, labelled by device name. Writes are every
    channel write a message makes as its device states it
    (:func:`~osprey.services.bluesky_bridge.plan_writes.message_writes`),
    tallied per channel address; a device's ``set`` may write more than its
    setpoint, and a ``trigger`` may write too. What a stop of a moved device
    may write if the run stops mid-move
    (:func:`~osprey.services.bluesky_bridge.plan_writes.message_may_writes`)
    is listed apart, once per channel, and is never counted as a write.

    Iteration continues past ``cap``: the plan's contract is an exact total, so
    the walk always runs the generator to exhaustion and only stops *collecting*
    moves at the cap. The writes list is not capped: it holds one entry per
    channel, so it is bounded by the declared devices. A plan that never
    terminates would spin here; the walk is CPU-only and touches nothing, and
    the caller runs it as a background task under its own timeout, which is the
    bound that applies.

    Args:
        messages: The plan generator, or any iterable of bluesky ``Msg``\\ s.
        cap: Most moves to collect into the returned list.

    Returns:
        ``(moves, total_moves, writes, total_writes, stop_writes)`` — the
        collected ``{"channel", "target"}`` mappings in the order the plan
        would make them, the exact count of moves the whole stream carried, one
        ``{"channel", "device", "value", "count"}`` entry per channel written
        in first-write order, the exact count of writes, and one
        ``{"channel", "device", "value"}`` entry per channel a stop may write,
        in first-move order.

    Raises:
        UnstatedWriteError: A device that can write does not state its writes.
        _UnansweredWalkError: The plan raised after a ``read`` or ``locate``
            the walk answered with nothing.
    """
    # Absolute and function-local — see the module docstring.
    from osprey.services.bluesky_bridge.plan_writes import (
        UndeclaredWriteError,
        UnstatedWriteError,
        WritesTally,
        _json_safe,
        message_may_writes,
        message_writes,
    )

    moves: list[dict[str, Any]] = []
    total = 0
    tally = WritesTally()
    stops: dict[str, dict[str, Any]] = {}
    stream = iter(messages)
    unanswered: Any = None
    while True:
        try:
            message = next(stream)
        except StopIteration:
            break
        except (UnstatedWriteError, UndeclaredWriteError):
            # A refusal of the launch, whatever the plan was last sent.
            raise
        except Exception as exc:
            if unanswered is None:
                raise
            raise _UnansweredWalkError(
                f"a pre-flight reads no device, so the plan's {unanswered.command!r} of "
                f"{_preview_channel(unanswered.obj)!r} was answered with nothing; the walk "
                f"then ended with {type(exc).__name__}: {exc}"
            ) from exc
        command = getattr(message, "command", None)
        if command in _UNANSWERED_COMMANDS:
            unanswered = message
        obj = getattr(message, "obj", None)
        tally.add(_preview_channel(obj), message_writes(message))
        for write in message_may_writes(message):
            stops.setdefault(
                write.address,
                {
                    "channel": write.address,
                    "device": _preview_channel(obj),
                    "value": _json_safe(write.value),
                },
            )
        if command != "set":
            continue
        total += 1
        if len(moves) >= cap:
            continue
        args = getattr(message, "args", ()) or ()
        moves.append(
            {
                "channel": _preview_channel(obj),
                "target": _json_safe(args[0]) if args else None,
            }
        )
    return moves, total, tally.entries(), tally.total(), list(stops.values())


def preview_plan_in_namespace(
    name: Any,
    kwargs: Any,
    namespace: Mapping[str, Any],
    *,
    cap: int = PREVIEW_MOVE_CAP,
) -> dict[str, Any]:
    """Build ``name`` out of ``namespace`` and summarize the moves it would make.

    The plan is built through the namespace's own installed plan function — the
    same entry point the manager calls to execute it — so the preview validates
    the same kwargs against the same params schema and resolves the same live,
    mock-free devices. A preview that succeeds is evidence the enqueue would
    build; a preview that fails carries the reason the enqueue would fail.

    Only generator functions are previewable. That is what a plan is in this
    namespace, and requiring it means the preview entry point cannot be used to
    call anything else that happens to live in the worker's globals.

    Returns:
        Always a mapping, never an exception — see :func:`preview_plan` for the
        two shapes. On failure ``moves`` is empty and ``total_moves`` is 0:
        moves collected before a mid-stream failure describe a trajectory the
        run would never complete, so ``total_moves`` keeps one meaning (the
        exact total of a complete walk) rather than two. ``writes`` is empty
        and ``total_writes`` is ``None`` on failure, never 0: 0 states that a
        walked launch writes nothing, which a failed walk cannot say.
        ``stop_writes`` is empty on failure.
    """
    result: dict[str, Any] = {
        "ok": True,
        "plan": name if isinstance(name, str) else repr(name),
        "moves": [],
        "total_moves": 0,
        "truncated": False,
        "move_cap": cap,
        "writes": [],
        "total_writes": None,
        "stop_writes": [],
    }

    plan_function = namespace.get(name) if isinstance(name, str) else None
    if plan_function is None or not inspect.isgeneratorfunction(plan_function):
        available = sorted(
            key for key, value in namespace.items() if inspect.isgeneratorfunction(value)
        )
        result["ok"] = False
        result["error"] = (
            f"{result['plan']} is not a plan in this worker's namespace; "
            f"available plans: {available}"
        )
        return result

    plan = None
    try:
        plan = plan_function(**dict(kwargs or {}))
        moves, total, writes, total_writes, stop_writes = walk_launch(plan, cap=cap)
    except Exception as exc:  # every failure is reported, never raised
        result["ok"] = False
        # An unanswered walk is this walk's own limit, said in its own words.
        said = str(exc) if isinstance(exc, _UnansweredWalkError) else f"{type(exc).__name__}: {exc}"
        result["error"] = said[:PREVIEW_ERROR_CHARS]
        logger.info(
            "qserver_startup: preview of plan %r failed: %s", result["plan"], result["error"]
        )
        return result
    finally:
        close = getattr(plan, "close", None)
        if callable(close):
            close()

    result["moves"] = moves
    result["total_moves"] = total
    result["truncated"] = total > len(moves)
    result["writes"] = writes
    result["total_writes"] = total_writes
    result["stop_writes"] = stop_writes
    return result


def preview_plan(name: str, kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only pre-flight: the moves and writes running ``name`` with ``kwargs`` would make.

    Exposed to the manager as a namespace *function* (``function_execute``),
    not a plan: it is a plain function, so upstream's namespace scan classifies
    it as a callable to invoke directly rather than as a plan to hand the
    RunEngine, and it is the single deliberate exception in an otherwise
    deny-all function permission list beside :func:`describe_devices`. It moves nothing — see
    :func:`walk_launch` for why walking a plan's message stream
    cannot.

    Reads the *live* worker namespace (this module's globals, which upstream
    ``exec``s the startup script into and :func:`build_namespace` populates), so
    the devices resolved here are the connected, mock-free devices the run
    itself would use.

    Args:
        name: Plan name, as it appears in the worker namespace.
        kwargs: The queue item's kwargs — the plan's ``PARAMS`` fields.

    Returns:
        A JSON-serializable mapping, always. On success::

            {"ok": True, "plan": "grid_scan", "move_cap": 10000,
             "moves": [{"channel": "corrector_01", "target": 0.5}, ...],
             "total_moves": 42, "truncated": False,
             "writes": [{"channel": "SR:C01:COR:SP", "device": "corrector_01",
                         "value": None, "count": 42}],
             "total_writes": 42,
             "stop_writes": [{"channel": "ES1:STAGE:STOP", "device": "ES1:STAGE:SP",
                              "value": 1}]}

        ``moves`` is in the order the run would make them and holds at most
        ``move_cap`` entries; ``total_moves`` is the exact count regardless, and
        ``truncated`` is True when the list is only its opening slice.
        ``writes`` holds one entry per channel address the launch writes, in
        first-write order, with ``value`` the value every write carried when
        they all carried an equal one (else ``None``); ``total_writes`` is the
        exact number of writes. ``stop_writes`` holds what may be written if
        the run stops a positioner mid-move, one entry per channel with the
        value, apart from ``writes`` and never counted in ``total_writes``. On
        failure — an unknown plan, kwargs the params
        schema rejects, a device this worker never built, a write the plan
        does not declare, or anything the plan raises while building — the
        same shape with ``ok`` False, an ``error`` string naming the failure,
        no moves, a zero move total, no writes and a ``None`` write total.
    """
    return preview_plan_in_namespace(name, kwargs, globals())


def _description(device: Any) -> dict[str, Any] | None:
    """What ``device.describe()`` states, or ``None`` when it would read.

    A plan device's ``describe()`` reads nothing, so its coroutine finishes on
    its first step; one that suspends is waiting on I/O and is closed unrun.
    """
    coroutine = device.describe()
    try:
        coroutine.send(None)
    except StopIteration as finished:
        described = finished.value
        return dict(described) if isinstance(described, Mapping) else None
    coroutine.close()
    return None


def describe_devices_in_namespace(names: Any, namespace: Mapping[str, Any]) -> dict[str, Any]:
    """What each of ``names`` is and records, for the devices ``namespace`` holds.

    Each name the namespace holds as a plan device of a known kind
    (:data:`~osprey.services.bluesky_bridge.plan_fields.DEVICE_KINDS`) is
    ``{"kind", "data_keys"}``: what a plan does to it, and the data keys a run
    records for it as its ``describe()`` states them (value type, words, unit,
    shape), in recorded order. Any other name is left out.

    Returns:
        Always a JSON mapping, never an exception.
    """
    # Absolute and function-local — see the module docstring.
    from osprey.services.bluesky_bridge.plan_fields import DEVICE_KINDS

    described: dict[str, Any] = {}
    for name in names if isinstance(names, list) else ():
        if not isinstance(name, str) or name in described:
            continue
        device = namespace.get(name)
        kind = DEVICE_KINDS.get(type(device).__name__)
        if kind is None or not callable(getattr(device, "data_keys", None)):
            continue
        try:
            data_keys = _description(device)
        except Exception:
            logger.info("qserver_startup: describing device %r failed", name, exc_info=True)
            continue
        if data_keys is not None:
            described[name] = {"kind": kind, "data_keys": data_keys}
    return described


def describe_devices(names: list[str]) -> dict[str, Any]:
    """Read-only: what each named plan device is and what a run records for it.

    Exposed to the manager as a namespace function (``function_execute``), the
    second deliberate exception in the function permission list beside
    :func:`preview_plan`. It reads nothing through the connector: a device's
    kind is its class, and what it records is its ``describe()``, which states
    the facility's description of each channel. See
    :func:`describe_devices_in_namespace` for the answer's shape::

        {"ES1-MCA01": {"kind": "detector",
                       "data_keys": {"ES1:DET:MCA:01:COUNTS:RB": {"dtype": "number", ...}}}}
    """
    return describe_devices_in_namespace(names, globals())


class _FaultIsolatedCallback:
    """Wraps a ``(name, doc)`` RunEngine callback so its failure never aborts a run.

    The RunEngine does not swallow callback exceptions — one escaping
    ``__call__`` aborts the running plan. Both document-plane subscriptions
    (Tiled persistence and the 0MQ publisher) are telemetry: losing them
    degrades what an operator can see afterwards, which must never be worth
    killing a plan that is currently moving magnets. This wrapper catches any
    exception, latches ``degraded``, logs once with a traceback, and
    short-circuits every later document.
    """

    def __init__(self, inner: Callable[[str, dict[str, Any]], Any], label: str) -> None:
        self._inner = inner
        self._label = label
        self.degraded = False

    def __call__(self, name: str, doc: dict[str, Any]) -> None:
        if self.degraded:
            return
        try:
            self._inner(name, doc)
        except Exception:
            self.degraded = True
            logger.error(
                "qserver_startup: %s failed on %r document; that stream is now degraded",
                self._label,
                name,
                exc_info=True,
            )


def build_tiled_writer(env: Mapping[str, str] | None = None) -> Any | None:
    """Build the ``TiledWriter`` document callback, or ``None`` if Tiled is unconfigured.

    ``None`` when ``BLUESKY_TILED_URI`` is unset — identical to a deploy with
    no Tiled server, where run data lives only in the bridge's live-row buffer.
    Imports ``TiledWriter`` from ``bluesky.callbacks.tiled_writer``, not from
    ``tiled``.

    ``max_array_size=-1`` keeps every array reading, at any length, in the run's
    table, the one part of a run the data route reads; the writer would
    otherwise move an array of more than 16 elements into a node of its own.
    """
    env = os.environ if env is None else env
    uri = env.get(TILED_URI_ENV)
    if not uri:
        return None

    from bluesky.callbacks.tiled_writer import TiledWriter

    return TiledWriter.from_uri(uri, api_key=env.get(TILED_API_KEY_ENV), max_array_size=-1)


def build_zmq_publisher(env: Mapping[str, str] | None = None) -> Any | None:
    """Build the 0MQ document ``Publisher``, or ``None`` if no address is configured.

    The publisher connects to the ``zmq.Proxy`` the bridge runs; the bridge's
    ``RemoteDispatcher`` on the other side is what lets it show live rows for a
    run this process is executing.

    CURVE key authentication is applied when *both*
    ``BLUESKY_ZMQ_CURVE_SECRET_KEY`` and
    ``BLUESKY_ZMQ_CURVE_SERVER_PUBLIC_KEY`` are set. Setting exactly one raises
    ``ValueError`` rather than falling back to an unencrypted socket: the
    queueserver container is dual-homed onto the shared network, so silently
    publishing in the clear because one env var was misspelled is precisely the
    failure this key-auth exists to prevent.

    Raises:
        ValueError: Exactly one of the two CURVE key env vars is set.
    """
    env = os.environ if env is None else env
    address = env.get(ZMQ_PUBLISH_ADDR_ENV)
    if not address:
        return None

    secret_key = env.get(ZMQ_CURVE_SECRET_KEY_ENV)
    server_public_key = env.get(ZMQ_CURVE_SERVER_PUBLIC_KEY_ENV)
    if bool(secret_key) != bool(server_public_key):
        raise ValueError(
            f"{ZMQ_CURVE_SECRET_KEY_ENV} and {ZMQ_CURVE_SERVER_PUBLIC_KEY_ENV} must be set "
            "together — refusing to publish run documents on an unauthenticated socket"
        )

    from bluesky.callbacks.zmq import ClientCurve, Publisher

    curve_config = None
    if secret_key and server_public_key:
        curve_config = ClientCurve(
            secret_path=Path(secret_key), server_public_key=Path(server_public_key)
        )
    return Publisher(address, curve_config=curve_config)


def subscribe_document_callbacks(
    run_engine: Any, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Subscribe the env-gated document-plane callbacks to ``run_engine``.

    Each callback is wrapped in :class:`_FaultIsolatedCallback` and subscribed
    inside its own guard, so neither a Tiled server that is down at environment
    open nor a proxy that never came up can fail the environment open — the
    worker starts, and the missing stream is logged and degraded.

    Returns:
        Mapping of stream label (``"tiled"``, ``"zmq"``) to the wrapper that
        was subscribed. A stream the env did not configure is absent from the
        mapping entirely, which is how a caller tells "not configured" from
        "configured but degraded".
    """
    env = os.environ if env is None else env
    subscribed: dict[str, Any] = {}
    for label, builder in (("tiled", build_tiled_writer), ("zmq", build_zmq_publisher)):
        try:
            inner = builder(env)
        except Exception:
            logger.error(
                "qserver_startup: could not build the %s document callback; "
                "runs will execute without it",
                label,
                exc_info=True,
            )
            continue
        if inner is None:
            continue
        wrapper = _FaultIsolatedCallback(inner, label)
        try:
            run_engine.subscribe(wrapper)
        except Exception:
            wrapper.degraded = True
            logger.error(
                "qserver_startup: could not subscribe the %s document callback; "
                "runs will execute without it",
                label,
                exc_info=True,
            )
            continue
        subscribed[label] = wrapper
        logger.info("qserver_startup: subscribed the %s document callback", label)
    return subscribed


def _await_on_loop(coro: Any, loop: Any) -> Any:
    """Run ``coro`` to completion on ``loop`` from this thread.

    Device construction is ``async`` and the devices it builds bind their I/O
    to whichever loop awaits them, so it has to be awaited on the RunEngine's
    own loop — the one the run itself will drive — not a throwaway one.
    """
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


def stage_startup_script() -> Path:
    """Copy this script into a new directory of its own; the copy's path.

    The manager is handed the copy, never this file. Upstream treats the
    directory of a ``--startup-script`` as the root of the script's local
    imports: after the script runs, and after every ``script_upload``, it drops
    from ``sys.modules`` every module loaded meanwhile whose file lies in that
    directory. Run in place, that directory is this package, so the bridge
    modules the devices and plan wrappers were built from would be dropped,
    and the next import in the worker -- the pre-flight walk, a session plan's
    upload -- would load a second copy of each. An object of one copy is no
    instance of the other copy's classes: a device's stated writes would not
    be the ``ChannelWrite`` the second copy checks for, and every launch
    through that copy would be refused as a write its device does not state.
    A directory holding only the copy gives upstream nothing to drop, so the
    worker keeps one copy of every module.
    """
    source = Path(__file__)
    directory = Path(tempfile.mkdtemp(prefix="osprey-qserver-startup-"))
    return Path(shutil.copy2(source, directory / source.name))


def install_run_lock(run_engine: Any) -> str | None:
    """Make every plan ``run_engine`` executes hold this lane's run lock from its first write.

    Attaches :func:`~osprey.services.bluesky_bridge.run_lock.attach` for the
    lane's target (:func:`~osprey.services.bluesky_bridge.queue_backend.require_lane_target`),
    so a plan and a script or pyAML measurement on that target exclude each
    other. A degraded lane gets none: the connector refuses each of its writes.

    Returns:
        The target the plans lock, ``None`` when none is installed.
    """
    from osprey.services.bluesky_bridge import run_lock
    from osprey.services.bluesky_bridge.queue_backend import (
        require_lane_target,
        resolve_lane_connector_type,
    )

    degraded = resolve_lane_connector_type()[1]
    if degraded:
        logger.info("qserver_startup: degraded lane, plans take no run lock: %s", degraded)
        return None
    target = require_lane_target("lock its plans")
    run_lock.attach(run_engine, target)
    logger.info("qserver_startup: plans hold the %s run lock from their first write", target)
    return target


def build_namespace(
    env: Mapping[str, str] | None = None,
    *,
    run_engine: Any = None,
    devices: Mapping[str, Any] | None = None,
    plans: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the worker namespace: ``RE``, the devices, and the plan functions.

    The RunEngine is created here (queueserver takes ``RE`` from the namespace
    the startup script leaves behind) and created *first*, because its event
    loop is what the async device build is awaited on.

    Plan functions are registered only when at least one device was built. A
    device-less worker is the browse-only case, and exposing plans there would
    advertise executable work that could only fail at run time; leaving the
    namespace with just ``RE`` makes the manager report an empty allowed-plan
    list, so the queue is fail-closed by construction. With plans registered,
    the RunEngine gets the run-lock preprocessor (:func:`install_run_lock`).

    Args:
        env: Environment mapping to read; defaults to ``os.environ``.
        run_engine: An existing RunEngine to populate instead of constructing
            one — for tests, and for a deploy that wants its own metadata.
        devices: Pre-built device mapping, skipping the substrate build.
        plans: Catalog override passed through to :func:`build_plan_functions`.

    Returns:
        The namespace mapping, ready to ``globals().update(...)``.
    """
    env = os.environ if env is None else env

    if run_engine is None:
        from bluesky import RunEngine

        run_engine = RunEngine()

    if devices is None:
        devices = _await_on_loop(build_devices(env), run_engine.loop)

    namespace: dict[str, Any] = {"RE": run_engine}
    namespace.update(devices)

    if not devices:
        logger.warning(
            "qserver_startup: no devices were built — registering no plans "
            "(browse-only worker; the queue has nothing to execute)"
        )
    else:
        from osprey.services.bluesky_bridge.write_grant import withdraw_leftover_requests

        # Before any plan runs: a request this holder still has filed was
        # left by a worker that died waiting for its approval.
        withdraw_leftover_requests()
        install_run_lock(run_engine)
        plan_functions = build_plan_functions(devices, plans)
        namespace.update(plan_functions)
        logger.info(
            "qserver_startup: namespace ready with %d device(s) and %d plan(s)",
            len(devices),
            len(plan_functions),
        )

    subscribe_document_callbacks(run_engine, env)
    return namespace


# Queueserver `exec`s a startup script with `__name__` patched to "__main__"
# (see `bluesky_queueserver.manager.profile_ops.load_startup_script`), so this
# guard is exactly "am I being run as the startup script?" — importing this
# module normally, as the unit tests do, leaves the wiring untouched.
if __name__ == "__main__":  # pragma: no cover - exercised only by a real RE worker
    from osprey_connectors.logger import configure_logging

    configure_logging()
    globals().update(build_namespace())
