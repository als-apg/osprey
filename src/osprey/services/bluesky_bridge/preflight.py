"""What both worker plan wrappers settle around a run, in one voice.

Both wrappers in this package — ``qserver_startup._make_plan_function`` for a
catalog plan and ``session_upload.install_session_plan`` for a session one —
build the same connector-mediated devices in the same worker process, and have
the same things to say about a run: whether the channels it declares are alive,
whether a device it triggers is declared as one, whether two declared devices
record one data key, what this worker actually
holds when a declared name does not resolve, whose switch refused a write the
run tried to make, which unfinished triggers an abort cancels, and which
positioner a refused or failed stop left moving. One copy of each lives
here so the two wrappers cannot answer an operator differently.

The reachability half: ask the connector, before anything moves.

An address that no IOC serves is invisible when the worker builds its devices —
``ConnectorSettable``/``ConnectorReadable`` declare no ophyd signals and the
device build does no I/O — so today it first surfaces *mid-run*, as a
``ConnectionError`` from the connector's read, with the RunEngine already part
way through a plan and setpoints already applied. This module is the
before-motion half of that story: given a connector and the addresses a run is
about to touch, it answers which of them do not respond, and the caller turns
that answer into a refusal instead of a partially-executed run.

Two properties are deliberate:

**The bound is the probe's own.** Each ``validate_channel`` call is wrapped in
``asyncio.wait_for(..., timeout_s)`` even though some connectors bound
themselves — the EPICS connector probes with its configured ``timeout_s``, the
DOOCS one is unbounded — because a pre-flight gate that inherits a per-connector
timeout gives a different, and sometimes infinite, worst case per lane. The
constants here bound every lane alike, and the refusal quotes whichever of them
the verdict actually rested on (:attr:`ProbeOutcome.timeout_s` for an address
that failed a probe, :attr:`ProbeOutcome.budget_s` for one the sweep never
reached).

**One retry, and a budget that scales with the sweep.** A gateway under load
can drop a first probe for a channel that is perfectly healthy, and turning
that into a refused run would be worse than the failure mode being fixed, so
everything the first pass failed is asked once more — after that pass finishes,
so the retry never competes with it. The retry is bounded exactly like the
first pass, and the sweep as a whole is bounded in wall-clock time, because
per-probe bounds alone do not bound a sweep: the case this gate exists for is
the one where a gateway or an IOC is down and *every* address fails, and a
per-address timeout paid twice over hundreds of addresses is minutes of a
blocked RunEngine. Nothing outside this module supplies that bound — the
``wait_for`` message carries no timeout and the queue has no per-item execution
limit — so it is supplied here, by :func:`sweep_budget`.

That budget cannot be one number. A fixed one either strangles a large healthy
plan or lets a large dead one hold the RunEngine for minutes, because the two
costs differ by the ratio of a probe timeout to a channel's answer latency. So
it is derived from how many addresses there are and how many of them the
connector can really have in flight, floored at :data:`PROBE_BUDGET_S` and
capped at :data:`PROBE_BUDGET_MAX_S`.

**What a cut-short sweep may claim.** An address is reported unresponsive only
on the evidence of a probe that ran and came back negative. Everything else the
budget left behind — never started, or still in flight when the budget expired
— is reported *unchecked*, separately, because "did not respond within 5 s" is
a statement about a probe that happened. Both refuse the run; they do not
pretend to be the same finding.

Pure ``asyncio`` over the connector abstraction: no Channel Access, no
``bluesky_queueserver``, nothing that only exists inside the worker container.
The coroutine is awaited on the RunEngine's own loop in production and runs
just as well on a bare event loop under pytest.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
from collections.abc import Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from osprey_connectors.errors import ChannelWriteBlockedError

from .plan_fields import MOVABLE_ROLE, READABLE_ROLE, TRIGGERED_ROLE, collect_channels

logger = logging.getLogger("osprey.services.bluesky_bridge.preflight")

PROBE_TIMEOUT_S = 5.0
"""Seconds a single address gets to answer one probe, on every connector.

Comfortably above the EPICS connector's own 2 s channel probe, so a reachable
channel behind a slow gateway is not failed by this bound before its connector
has had a fair attempt; short enough that a plan naming a dead address is
refused in seconds rather than after a per-address stall. Quoted verbatim by
the refusal the caller composes for the addresses that actually failed a
probe, so changing it changes what operators are told.
"""

PROBE_CONCURRENCY = 32
"""How many probes may be in flight at once.

A roster-derived plan can name hundreds of channels, and firing every probe
simultaneously turns a reachability check into a burst the gateway reads as
load — the very condition that produces false negatives. The sweep stays
concurrent, just not unbounded.

This is a ceiling, not a promise: the EPICS connector's own reads dispatch
through ``asyncio.to_thread``, so its real parallelism is whatever the default
``ThreadPoolExecutor`` allows and can sit well below this number on a small
container — six threads on a two-CPU one. :func:`_dispatch_ceiling` models
that, and the sweep's budget is costed against the smaller of the two rather
than against this constant, which would otherwise promise a parallelism the
connector never delivers.
"""

PROBE_BUDGET_S = 20.0
"""Floor on a sweep's wall-clock budget: what a small plan gets.

Four probe timeouts — room for a slow but healthy pass plus its retry over the
handful of channels an ordinary plan declares, and a bound on how long such a
run can sit in this gate when nothing answers. A plan declaring more addresses
than one dispatch batch is given proportionally more (:func:`sweep_budget`).
"""

PROBE_BUDGET_MAX_S = 90.0
"""Ceiling on a sweep's wall-clock budget, however many addresses it names.

Sized from the largest device set this project ships against the slowest
latency a healthy gateway plausibly answers with, through the dispatch
parallelism a small container actually has: the bundled demo tree's 2908
addresses × 0.1 s ÷ 6 threads
≈ 49 s for the first pass, leaving some forty seconds for retries and jitter.
A healthy sweep of any roster OSPREY builds therefore finishes inside this, and
is not refused for being large.

The cost of that headroom is the other half of the trade, and it is real: when
nothing answers, a plan declaring more than a few dozen channels holds the
RunEngine here for up to a minute and a half instead of twenty seconds. That is
accepted deliberately. Refusing a *healthy* large plan because a loaded gateway
answered in 100 ms rather than 20 ms would be a false refusal of real work,
which is worse than a slow true one — and small plans, which is nearly all of
them, are unaffected either way.
"""


def _dispatch_ceiling() -> int:
    """How many probes the connector can really have in flight at once.

    The EPICS connector's reads go through ``asyncio.to_thread``, which lands
    on the interpreter's default ``ThreadPoolExecutor`` — ``min(32, cpu_count +
    4)``, six on a two-CPU container. Spelled the way CPython sizes it, because
    a budget costed against :data:`PROBE_CONCURRENCY` would assume a
    parallelism the connector cannot deliver and would then look generous while
    being five times too small.
    """
    return min(32, (os.cpu_count() or 1) + 4)


def sweep_budget(
    address_count: int,
    *,
    timeout_s: float = PROBE_TIMEOUT_S,
    concurrency: int = PROBE_CONCURRENCY,
) -> float:
    """The wall-clock budget a sweep over ``address_count`` addresses gets.

    Two passes of ``timeout_s`` per batch of addresses the connector can hold
    in flight — the modelled cost of the *worst* case, where nothing answers —
    clamped between :data:`PROBE_BUDGET_S` and :data:`PROBE_BUDGET_MAX_S`.

    Deriving it from the count is what keeps the bound from being a second
    failure mode. A budget fixed at the floor refuses healthy plans purely for
    being large (the bundled demo tree's 2908 addresses answering in 100 ms
    each, six at a time, is 49 seconds of perfectly good pre-flight); one fixed
    at the ceiling makes every
    small plan's dead-gateway case cost a minute and a half. The size of the
    plan is the thing that separates those, so the size of the plan is what
    sets the budget.
    """
    parallel = max(1, min(concurrency, _dispatch_ceiling()))
    modelled = 2 * timeout_s * math.ceil(max(0, address_count) / parallel)
    return min(max(modelled, PROBE_BUDGET_S), PROBE_BUDGET_MAX_S)


@dataclass(frozen=True, slots=True)
class ProbeOutcome:
    """What a pre-flight sweep found.

    The two failure populations are kept apart on purpose. Both refuse the
    run, but only one of them is evidence that a channel is unreachable, and a
    refusal that called them the same thing would tell an operator that
    channels were dead when all that is known is that nobody got to ask.

    Attributes:
        unresponsive: The addresses whose probe ran and came back negative,
            twice, in the order they were first named.
        unchecked: The addresses the sweep never got a complete answer for —
            never started, or still in flight when the budget expired — in the
            order they were first named.
        timeout_s: The bound each individual probe was given.
        budget_s: The bound the sweep as a whole was given.
        budget_exhausted: True when the sweep was cut short by ``budget_s``
            rather than finishing on its own.
    """

    unresponsive: tuple[str, ...]
    timeout_s: float
    budget_s: float
    budget_exhausted: bool = False
    unchecked: tuple[str, ...] = ()

    @property
    def all_responded(self) -> bool:
        """True when every address answered — nothing failed, nothing skipped.

        An unchecked address is not a pass. A sweep the budget cut short before
        it reached half its addresses knows nothing about that half, and
        treating silence as consent is the failure this gate exists to end.
        """
        return not self.unresponsive and not self.unchecked


def _ordered_unique(addresses: Iterable[str]) -> tuple[str, ...]:
    """The addresses to probe: blanks dropped, duplicates collapsed, order kept.

    A settable contributes both its setpoint and its readback, and several plan
    parameters may name the same channel, so the caller's list routinely repeats
    itself; probing an address twice would only double the load. Order is
    first-seen so the refusal reads in the order the plan declared things.
    """
    seen: dict[str, None] = {}
    for address in addresses:
        if isinstance(address, str) and address.strip():
            seen.setdefault(address, None)
    return tuple(seen)


async def _probe_one(connector: Any, address: str, timeout_s: float) -> bool:
    """Probe one address, bounded by ``timeout_s``.

    Any failure mode the connector can produce — a false return, a timeout, a
    raised transport error — is the same answer to this question: the address
    did not respond. Only cancellation of the probe itself propagates.
    """
    try:
        return bool(await asyncio.wait_for(connector.validate_channel(address), timeout_s))
    except TimeoutError:
        logger.debug("preflight: %s did not answer within %.3gs", address, timeout_s)
        return False
    except Exception as exc:
        logger.debug("preflight: %s probe failed: %s", address, exc)
        return False


async def probe_addresses(
    connector: Any,
    addresses: Iterable[str],
    *,
    timeout_s: float = PROBE_TIMEOUT_S,
    concurrency: int = PROBE_CONCURRENCY,
    budget_s: float | None = None,
) -> ProbeOutcome:
    """Probe every address on ``connector`` and report what did not answer.

    Runs a bounded-concurrency sweep of ``connector.validate_channel`` over the
    distinct addresses, then asks the failures once more under the same bound.
    An address is reported *unresponsive* when both attempts ran and both came
    back negative, and *unchecked* when the sweep's budget expired before it
    had a complete answer for it.

    Every address the caller named is accounted for however the sweep ends: the
    result is derived from positive evidence — which addresses answered, and
    which were actually asked — so a pass cut short reports what it never
    reached rather than losing it or asserting something about it.

    Args:
        connector: Any OSPREY control-system connector — the only thing asked
            of it is ``async validate_channel(address) -> bool``.
        addresses: Addresses a run is about to touch. Blank entries and
            duplicates are dropped; first-seen order is preserved.
        timeout_s: Seconds each individual probe is given, on both the first
            pass and the retry.
        concurrency: Maximum probes in flight, on both passes.
        budget_s: Seconds the whole sweep gets before it stops asking.
            Defaults to :func:`sweep_budget` for this address count.

    Returns:
        A :class:`ProbeOutcome`; ``all_responded`` is true when nothing failed
        and nothing was left unchecked.
    """
    targets = _ordered_unique(addresses)
    if budget_s is None:
        budget_s = sweep_budget(len(targets), timeout_s=timeout_s, concurrency=concurrency)
    if not targets:
        return ProbeOutcome(unresponsive=(), timeout_s=timeout_s, budget_s=budget_s)

    limit = asyncio.Semaphore(max(1, concurrency))
    responded: set[str] = set()
    answered: set[str] = set()

    async def bounded(address: str) -> None:
        async with limit:
            # Recorded only once the probe has come back: a probe cancelled
            # in flight by the budget produced no answer, and the refusal is
            # not entitled to say the channel failed one.
            reachable = await _probe_one(connector, address, timeout_s)
            answered.add(address)
            if reachable:
                responded.add(address)

    budget_exhausted = False
    try:
        async with asyncio.timeout(budget_s):
            await asyncio.gather(*(bounded(address) for address in targets))
            failures = [address for address in targets if address not in responded]
            if failures:
                logger.debug("preflight: retrying %d unresponsive address(es)", len(failures))
                await asyncio.gather(*(bounded(address) for address in failures))
    except TimeoutError:
        budget_exhausted = True
        logger.warning(
            "preflight: the %.3gs sweep budget expired with %d of %d address(es) unconfirmed",
            budget_s,
            len(targets) - len(responded),
            len(targets),
        )

    return ProbeOutcome(
        unresponsive=tuple(
            address for address in targets if address in answered and address not in responded
        ),
        timeout_s=timeout_s,
        budget_s=budget_s,
        budget_exhausted=budget_exhausted,
        unchecked=tuple(address for address in targets if address not in answered),
    )


def _declared_addresses(declared: Mapping[str, Any]) -> list[str]:
    """Every control-system address the declared devices would touch.

    Each connector-mediated device states its own through
    ``channel_addresses()``: a settable both halves (a plan that drives a
    setpoint also reads the readback to settle each move, so an unreachable
    readback fails a run exactly as an unreachable setpoint does), a readable
    its one channel, a triggerable its command and its status, a positioner
    its setpoint, its readback, its start command, that command's status and
    its stop command.
    Asked by method
    name rather than by importing the device classes, which would pull
    ophyd-async into the import path of every module that wants a pre-flight.
    Duplicates and blanks are left for the probe to drop.

    A device without the method contributes nothing rather than raising — in
    the worker every device is connector-mediated, so that case is a caller
    holding something else, and there is no address in it to probe.
    """
    addresses: list[str] = []
    for device in declared.values():
        stated = getattr(device, "channel_addresses", None)
        if callable(stated):
            addresses.extend(address for address in stated() if isinstance(address, str))
    return addresses


#: The audit surface every pre-flight verdict is filed on, under the
#: queueserver's own identity.
SURFACE_PREFLIGHT = "preflight"


def _verdict_detail(
    lane: str,
    target: str | None,
    addresses: list[str],
    *,
    owner: object,
    unresponsive: int,
    unchecked: int,
    limit: int,
) -> str:
    """The ``detail`` of one verdict: a fixed prefix, then as many channels as fit.

    The prefix carries the counts, the owner when the run has one, and a digest
    of the channel set, so a record whose tail was cut still says how many
    channels the run declared and which set they were. The digest is the first
    twelve hex digits of the SHA-256 of the sorted, de-duplicated addresses
    joined by newlines; two runs over the same channels carry the same digest
    whatever order or repetition their plans declared them in.

    The tail is ``channels=`` and the sorted, de-duplicated addresses joined by
    commas, filled greedily until the next one would take the detail past
    *limit*. ``truncated=true`` says at least one address was left out. Doing
    the fill here rather than leaving it to the envelope's cap is what keeps
    the count and the digest out of reach of that cap.
    """
    channels = sorted(set(addresses))
    digest = hashlib.sha256("\n".join(channels).encode("utf-8")).hexdigest()[:12]

    def prefix(truncated: bool) -> str:
        tokens = [f"lane={lane}", f"target={target}", f"addresses={len(addresses)}"]
        if isinstance(owner, str):
            tokens.append(f"owner={owner}")
        tokens += [
            f"unresponsive={unresponsive}",
            f"unchecked={unchecked}",
            f"digest={digest}",
            f"truncated={'true' if truncated else 'false'}",
        ]
        return " ".join(tokens)

    # Budget against the longer spelling, so the tail fits either way.
    budget = limit - len(prefix(False)) - len(" channels=")
    taken: list[str] = []
    used = 0
    for channel in channels:
        cost = len(channel) + (1 if taken else 0)
        if used + cost > budget:
            break
        taken.append(channel)
        used += cost

    detail = prefix(len(taken) < len(channels))
    if taken:
        detail += " channels=" + ",".join(taken)
    return detail


def _file_verdict(
    plan_name: str,
    *,
    decision: str,
    reason: str,
    addresses: list[str],
    unresponsive: int = 0,
    unchecked: int = 0,
) -> None:
    """Record one pre-flight verdict. Never raises: the ledger never costs a run.

    ``detail`` names the lane and target the verdict was taken on, the count of
    declared addresses, the person whose queued plan this is when
    :func:`~osprey_connectors.posture_store.bound_owner` names one (the same
    name the record carries as ``on_behalf_of``), a digest of
    the channel set, and then the channels themselves, sorted, for as long as
    they fit :data:`~osprey.audit.envelope.MAX_DETAIL_CHARS` (see
    :func:`_verdict_detail`).
    """
    try:
        from osprey.audit import posture, writer
        from osprey.audit.envelope import MAX_DETAIL_CHARS
        from osprey.services.bluesky_bridge.queue_backend import resolve_lane_identity
        from osprey_connectors.posture_store import bound_owner

        lane, target = resolve_lane_identity()
        owner = bound_owner()
        writer.record(
            surface=SURFACE_PREFLIGHT,
            posture=posture.posture(),
            posture_source=posture.posture_source(),
            session=None,
            on_behalf_of=owner if isinstance(owner, str) else None,
            subject=plan_name or "unknown",
            decision=decision,
            reason=reason,
            detail=_verdict_detail(
                lane,
                target,
                addresses,
                owner=owner,
                unresponsive=unresponsive,
                unchecked=unchecked,
                limit=MAX_DETAIL_CHARS,
            ),
        )
    except Exception:
        logger.debug("preflight: could not record the verdict for %r", plan_name, exc_info=True)


_NOT_TRIGGERED_AS = ((MOVABLE_ROLE, "set"), (READABLE_ROLE, "read"))
"""The roles a device a plan triggers may not be declared under, with the verb
the refusal says the device is not used with."""


def _states_a_trigger_write(device: Any) -> bool:
    """Whether *device* states that its ``trigger()`` writes a channel.

    Only an empty tuple states no write; any other statement counts as one, so
    a malformed statement is held to the triggered marking.
    """
    statement = getattr(device, "trigger_writes", None)
    if not callable(statement):
        return False
    writes: object = statement()
    return writes != ()


def refuse_misdeclared_triggers(
    plan_name: str, schema: Any, params: Any, declared: Mapping[str, Any]
) -> None:
    """Refuse a plan that names a device it triggers under any other marking.

    A device a plan triggers is one whose ``trigger_writes()`` states a write:
    what marks it is its own statement of what its trigger sends, never its
    class. Such a device is declared under a triggered field and under no
    other; a plan that names it as movable or readable has declared a write it
    does not make, or hidden one it does. A triggered field naming a device that
    states no trigger write is allowed: it is triggered and recorded, and
    nothing is written.

    Duck-typed and ophyd-free, so both worker wrappers call it before anything
    is built or sent.

    Raises:
        ValueError: A declared device that states a trigger write is named
            under a movable or a readable field.
    """
    named_as = [
        (role, verb, collect_channels(schema, params, role)) for role, verb in _NOT_TRIGGERED_AS
    ]
    for name, device in declared.items():
        if not _states_a_trigger_write(device):
            continue
        for role, verb, names in named_as:
            if name in names:
                raise ValueError(
                    f"plan {plan_name!r} names {name!r} as a {role} channel; {name!r} is "
                    f"triggered, not {verb} — declare it under a {TRIGGERED_ROLE} field"
                )


def data_key_collisions(declared: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Each data key two declared devices both record, with the two devices.

    A device states its keys through ``data_keys()``, exactly the keys its
    ``describe()`` returns; a device without the method contributes nothing.
    Synchronous, so it runs where a plan wrapper's generator is advanced, the
    preview's walk included.

    Returns:
        ``(key, first device, second device)`` per collision, in declaration
        order.
    """
    recorded_by: dict[str, str] = {}
    collisions: list[tuple[str, str, str]] = []
    for name, device in declared.items():
        stated = getattr(device, "data_keys", None)
        if not callable(stated):
            continue
        for key in stated():
            first = recorded_by.setdefault(key, name)
            if first != name:
                collisions.append((key, first, name))
    return collisions


def refuse_colliding_data_keys(plan_name: str, declared: Mapping[str, Any]) -> None:
    """Refuse a plan whose declared devices record one data key twice.

    A run records each key once per event; two devices that both describe it
    end the run part way, so the plan is refused before anything is written.

    Raises:
        ValueError: Two declared devices record one key; names the key and both.
    """
    collisions = data_key_collisions(declared)
    if collisions:
        key, first, second = collisions[0]
        raise ValueError(
            f"refusing plan {plan_name!r} before it writes anything: devices {first!r} and "
            f"{second!r} both record {key!r}; declare one of them"
        )


def cancel_unfinished_triggers(declared: Mapping[str, Any]) -> None:
    """Cancel the unfinished trigger of every declared device that can cancel one.

    Called by both worker wrappers on every end of a plan other than its own
    return, so no command write leaves a device after a pause or an abort. A
    device without ``cancel_trigger()`` has no trigger to cancel. A cancel that
    raises is logged and the next device is still reached: the caller is
    already on its way out with the error that ended the run.
    """
    for name, device in declared.items():
        cancel = getattr(device, "cancel_trigger", None)
        if not callable(cancel):
            continue
        try:
            cancel()
        except Exception:
            logger.warning("could not cancel the trigger of %r", name, exc_info=True)


class PositionerStopError(RuntimeError):
    """A run stopped a positioner mid-move and its stop was refused or failed.

    The message holds one sentence per such positioner, each naming its
    setpoint and its stop command; the positioner may still be moving.
    """


def _stop_outcomes(declared: Mapping[str, Any]) -> dict[str, Any]:
    return {name: getattr(device, "stop_outcome", None) for name, device in declared.items()}


def stop_unfinished_moves(
    plan_name: str, declared: Mapping[str, Any], *, earlier: Mapping[str, Any] | None = None
) -> Generator[Any, Any, None]:
    """Stop every declared device's unfinished move; raise for each stop not written.

    Yields ``Msg("stop", device)`` for each declared device whose
    ``move_unfinished`` is true, then raises :class:`PositionerStopError` when
    a declared device's ``stop_outcome`` states a sentence, one clause per
    device in declared order. An outcome that is ``earlier``'s for that name
    was kept from before this run and is not reported.

    Raises:
        PositionerStopError: A stop was refused or failed.
    """
    from bluesky.utils import Msg

    stopping: dict[int, Any] = {}
    for device in declared.values():
        if getattr(device, "move_unfinished", False) is True:
            stopping.setdefault(id(device), device)
    for device in stopping.values():
        yield Msg("stop", device)
    before = earlier or {}
    sentences: list[str] = []
    reported: set[int] = set()
    for name, device in declared.items():
        outcome = getattr(device, "stop_outcome", None)
        if outcome is None or outcome is before.get(name) or id(outcome) in reported:
            continue
        reported.add(id(outcome))
        sentence = getattr(outcome, "sentence", None)
        if sentence:
            sentences.append(sentence)
    if sentences:
        logger.warning("plan %r left a positioner moving: %s", plan_name, "; ".join(sentences))
        raise PositionerStopError("; ".join(sentences))


def stopping_unfinished_moves(
    plan_name: str, declared: Mapping[str, Any], plan: Generator[Any, Any, Any]
) -> Generator[Any, Any, Any]:
    """Run ``plan``, then stop every unfinished move of its declared devices.

    Both worker wrappers hand this to ``write_grant.run_under_grant`` as the
    plan the RunEngine runs, so a stop is written while the run's write
    authorization still stands. When ``plan`` returns, its unfinished moves
    are stopped (:func:`stop_unfinished_moves`) and its value is returned.
    When it raises an ``Exception``, the same stops are made first; a
    :class:`PositionerStopError` they raise is raised from the original
    exception, and otherwise the original travels on untouched. A closed
    generator yields nothing more: ``GeneratorExit`` is not caught.

    Only the stops of this run are reported: an outcome a device kept from an
    earlier run is left out.
    """
    earlier = _stop_outcomes(declared)
    try:
        result = yield from plan
    except Exception as failure:
        try:
            yield from stop_unfinished_moves(plan_name, declared, earlier=earlier)
        except PositionerStopError as stop:
            raise stop from failure
        raise
    yield from stop_unfinished_moves(plan_name, declared, earlier=earlier)
    return result


def probe_before_motion(plan_name: str, declared: Mapping[str, Any]) -> Iterator[Any]:
    """Refuse the run, before it moves anything, if a declared address is dead.

    This is the per-*run* seam, and both worker plan wrappers ``yield from``
    it. An address no IOC serves is invisible when the worker builds its
    devices and, without this, first surfaces mid-plan as a ``ConnectionError``
    out of the connector's read — with setpoints already applied. Asking the
    same question here, one message before the plan is even constructed, turns
    that into a refusal: nothing has been sent, so nothing is half-done. It is
    deliberately not asked at enqueue time either; what a queued item needs is
    that its channels are alive *when it runs*, and the gap between the two can
    be an IOC restart.

    The probe is a coroutine and has to run on the RunEngine's own loop — the
    loop the connector was connected on. Inside a plan that is what
    ``Msg('wait_for', None, [factory])`` is for (``bluesky.plan_stubs.wait_for``
    sends the same message): the RunEngine creates the awaitable on its loop
    and hands back the finished tasks. Scheduling onto that loop from here
    directly would deadlock instead — a plan is advanced *by* the loop thread.

    Args:
        plan_name: The plan's name, as the refusal should name it.
        declared: The devices this run may resolve — the channels its params
            declare, and nothing else.

    Raises:
        ConnectionError: One or more declared addresses failed their probe, or
            were left unchecked when the sweep's budget expired. The same class
            the connector raises for an unreachable channel mid-run, so the
            failure keeps its name and only changes its timing.
    """
    addresses = _declared_addresses(declared)
    connector = next(
        (
            osprey_connector
            for osprey_connector in (
                getattr(device, "_osprey_connector", None) for device in declared.values()
            )
            if osprey_connector is not None
        ),
        None,
    )
    skipped = None
    if connector is None:
        skipped = "no declared device names an OSPREY connector"
    elif not callable(getattr(connector, "validate_channel", None)):
        # Unreachable through a real connector — `validate_channel` is abstract
        # on `ControlSystemConnector` — and checked anyway, once, because the
        # alternative is worse than a skipped gate: every probe would raise
        # `AttributeError`, every address would read as dead, and a wiring
        # mistake would come back to the operator as "the machine is down".
        skipped = f"{type(connector).__name__} exposes no validate_channel probe"
    elif not addresses:
        skipped = "no declared device exposes a control-system address"
    if skipped is not None:
        if declared:
            logger.warning(
                "preflight: running plan %r without a reachability pre-flight — %s",
                plan_name,
                skipped,
            )
        _file_verdict(plan_name, decision="allowed", reason="skipped", addresses=addresses)
        return

    from bluesky.utils import Msg

    # `RunEngine._wait_for` creates the awaitable on its own loop and returns
    # the list of finished tasks, which is what makes a non-empty answer here
    # mean "a RunEngine ran this". Contract read from bluesky 1.16.0
    # (`run_engine.py::_wait_for`), the floor this package pins; re-verify it
    # if that floor moves. Anything else driving this generator — the read-only
    # preview walk in `qserver_startup.walk_launch` is the one that
    # does — consumes the message without executing it and sends `None` back.
    finished = yield Msg("wait_for", None, [lambda: probe_addresses(connector, addresses)])
    if not finished:
        logger.info(
            "preflight: no RunEngine answered the pre-flight probe for plan %r — skipping it; "
            "the caller walked this plan rather than running it, so it moves nothing",
            plan_name,
        )
        return

    outcome = finished[0].result()
    if outcome.all_responded:
        _file_verdict(plan_name, decision="allowed", reason="all_responded", addresses=addresses)
        return

    _file_verdict(
        plan_name,
        decision="refused",
        reason="unresponsive",
        addresses=addresses,
        unresponsive=len(outcome.unresponsive),
        unchecked=len(outcome.unchecked),
    )

    from osprey.services.bluesky_bridge.queue_backend import resolve_lane_identity

    lane, target = resolve_lane_identity()
    clauses = []
    if outcome.unresponsive:
        count = len(outcome.unresponsive)
        clauses.append(
            f"{count} declared channel{_plural(count)} did not respond within "
            f"{outcome.timeout_s:g} s: {_capped_addresses(outcome.unresponsive)}"
        )
    if outcome.unchecked:
        count = len(outcome.unchecked)
        clauses.append(
            f"{count} further channel{_plural(count)} {'was' if count == 1 else 'were'} still "
            f"unchecked when the {outcome.budget_s:g} s pre-flight budget expired: "
            f"{_capped_addresses(outcome.unchecked)}"
        )
    raise ConnectionError(
        f"refusing plan {plan_name!r} before it moves anything — "
        f"lane {lane} (target {target or 'not set'}):\n" + "\n".join(clauses)
    )


def warn_if_write_refused(
    log: logging.Logger, plan_name: str, owner: object, error: BaseException
) -> None:
    """Log the one line a refused write earns, wherever the refusal surfaced.

    This is the per-*refusal* seam, and both worker plan wrappers call it from
    the single handler that sees everything a run raises. A refusal mid-plan
    reaches the operator as the run record's error, which says what was refused
    but nothing about *whose* write it refused; this line is where that is
    recorded. It is the whole of a wrapper's response — logging a refusal is
    not handling it, and there is no ledger entry to write, the monitor having
    already recorded its decision.

    A refusal arrives in one of two shapes, and which one depends on where the
    write was made rather than on anything about the refusal. Raised in the
    plan's own frame it arrives as itself. Raised inside a device's ``set()``
    it does not arrive at all: that write runs in the task the device's
    ``AsyncStatus`` wraps it into, and the RunEngine takes the exception off
    the finished status and throws ``bluesky.utils.FailedStatus`` into the plan
    instead, carrying the refusal as the status's reported exception and as its
    own cause. Both shapes are the same event and earn the same single line, so
    neither the wrapper nor the plan author has to know which one a write took.

    Anything else a run raises is not this seam's business and goes unlogged;
    the caller re-raises it untouched and the run's own error reports it.

    Args:
        log: The wrapper's logger, so the line stays on the channel of the
            module that ran the plan. Its name is what distinguishes the two
            wrappers; the text does not, deliberately, since that is the half
            they must not be able to spell differently.
        plan_name: The plan's name, as the line should name it.
        owner: Whose write the refusal was decided for, as the owner ladder
            answers it — not the raw bound value, so an owner-less run says
            what actually governed it.
        error: Whatever the run raised.
    """
    refusal = _refused_write(error)
    if refusal is None:
        return
    # Both spellings of the reason: the machine-readable code in brackets, for
    # a log reader that groups refusals without parsing prose, and last the
    # monitor's own operator-facing message, whose closing clause is the word
    # the verdict decided on.
    # The refused write is the subject and the plan is a parenthetical to it:
    # who a refusal was decided FOR is what this line adds, and a head clause
    # naming the plan as the actor would read as though the plan — or its owner
    # — did the refusing, which is the misattribution the refusal class itself
    # is built to avoid. The refuser is named by the message at the tail, which
    # is the only text that knows whether it was the monitor or the control
    # system.
    log.warning(
        "a write to %s was refused (plan %r, owner %s) [%s] — %s",
        refusal.channel_address,
        plan_name,
        owner,
        refusal.reason,
        refusal,
    )


def _refused_write(error: BaseException) -> ChannelWriteBlockedError | None:
    """The refusal *error* carries, or ``None`` if it carries none.

    The cause is read before the status because it is a plain attribute the
    same ``raise`` statement sets, while asking a status for its exception is a
    call into a foreign object — and a seam that only describes a failure must
    never be able to replace it with one of its own. The status is read anyway,
    because a RunEngine that reported a failed status without chaining the
    exception onto it would still be handing over the refusal.

    Contract read from bluesky 1.16.0
    (``run_engine.py::_status_object_completed`` raises ``FailedStatus(status)
    from status.exception()``), the floor this package pins; re-verify it if
    that floor moves. Duck-typed rather than imported, so this module stays
    free of the worker container's stack.

    The status is asked with the same bound bluesky reads it with, and the
    caller is what makes that mandatory: a wrapper offers this every exception
    its run raises, so ``args[0]`` is whatever a plan put there. Asked
    unbounded, a status-like that never finished — a sync ``ophyd`` status, a
    pending future — waits forever inside the handler that still has to
    re-raise, which turns a failure an operator could read into a lane that
    wedges silently. Nothing this call can do is allowed to escape either, and
    that includes what is not an ``Exception``: a cancellation raised out of
    here would leave the run reporting a cancel instead of what actually
    failed.
    """
    if isinstance(error, ChannelWriteBlockedError):
        return error
    if isinstance(error.__cause__, ChannelWriteBlockedError):
        return error.__cause__
    status = error.args[0] if error.args else None
    reported = getattr(status, "exception", None)
    if not callable(reported):
        return None
    try:
        underlying = reported(timeout=0)
    except TypeError:
        # A status-like whose signature does not take that keyword. Asked once
        # more positionally rather than bare: the bound is the point, and bare
        # is the shape that waits.
        try:
            underlying = reported(0)
        except BaseException:
            return None
    except BaseException:
        return None
    if isinstance(underlying, ChannelWriteBlockedError):
        return underlying
    return None


def _plural(count: int) -> str:
    """``"s"`` unless there is exactly one of them."""
    return "" if count == 1 else "s"


def _capped_addresses(addresses: tuple[str, ...]) -> str:
    """A refusal clause's address list, capped at :data:`DEVICE_NAME_LIMIT`.

    Same reason the device list is capped: this text crosses a 0MQ hop into an
    operator's plan-submission failure, and a plan over a roster-derived device
    set can name thousands of addresses. Order is the plan's own, not sorted —
    the first names an operator reads should be the first ones the plan
    declares.
    """
    if len(addresses) <= DEVICE_NAME_LIMIT:
        return ", ".join(addresses)
    shown = ", ".join(addresses[:DEVICE_NAME_LIMIT])
    return f"{shown} (+{len(addresses) - DEVICE_NAME_LIMIT} more)"


DEVICE_NAME_LIMIT = 20
"""How many device names a wrapper's refusal lists before summarizing the rest.

These messages are interpolated straight into an error the worker ships back
over 0MQ into an operator's plan-submission failure, and a roster-derived
device set runs into the thousands — the message stays legible prose instead of
enumerating the whole namespace.
"""


def available_devices_phrase(available: Mapping[str, Any] | Iterable[str]) -> str:
    """The unresolved-device message's device list, capped for readability.

    Names the first :data:`DEVICE_NAME_LIMIT` devices in sorted order and, once
    the worker has built more than that, summarizes the rest by count and
    points at ``GET /devices`` instead of naming them all.

    ``queue._available_devices_phrase`` is the bridge-side sibling of this and
    deliberately keeps its own body: its cap also honours the caller's page
    size, and it points at the response body's own ``available_devices`` when
    the whole set fits in one page — a pointer that only exists over HTTP.
    """
    names = sorted(available)
    if len(names) <= DEVICE_NAME_LIMIT:
        return f"{names}"
    shown = names[:DEVICE_NAME_LIMIT]
    return f"{shown} (+{len(names) - len(shown)} more; full list via GET /devices)"
