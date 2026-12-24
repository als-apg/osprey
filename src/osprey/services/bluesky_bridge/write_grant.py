"""Under which write authorization a queued plan's writes go out.

A plan the queueserver worker runs writes through the worker's one in-process
connector, and that connector judges a write against a program's bounded write
authorization (:mod:`osprey_connectors.write_authorization`) whenever the
process names one (``OSPREY_WRITE_AUTHORIZATION``, read on every write). This
module gives each plan run its own, the way an optimizer run holds one:

1. **Survey.** The plan is built a second time and stepped beside the real
   one (:func:`survey_writes`): every write its devices state for a message
   (``plan_writes.message_writes``) is one write call, so the survey counts
   the steps and the range of values per channel. What a moved device states
   its stop may write (``plan_writes.message_may_writes``) is a reserve: its
   channels are in the ranges, and its steps are held back from the moves.
   Its ``read`` and ``locate`` messages go to the RunEngine and get the real
   answer, which moves nothing, so a plan that writes relative to where a
   device sits (an ORM sweep about each working point) is surveyed at the
   values it will write. Every other message is answered ``None`` and never
   carried out. A plan that reads may still branch on readings that change
   once it moves, so its survey carries headroom.
2. **Acquire.** At ``allowed`` the worker issues the grant itself
   (``self_issue``). At ``asked`` it files a request — the web terminal's chip
   and ``osprey write-authorization approve`` list it — and waits, yielding
   ``sleep`` messages so the RunEngine still pauses and aborts. At ``off`` it
   asks nobody and the run goes on exactly as before: the connector refuses
   its writes. A plan that writes nothing asks nobody.

   The switch is read again on every poll of the wait and once more when the
   approval arrives. Turned to ``off``, the run ends ``switch_off`` and its
   request is withdrawn, so an approval given after a stop never moves the
   machine (the connector honours a grant at ``off``: it is the stop that
   ends one). Turned to ``allowed``, the worker issues the grant itself and
   stops waiting.
3. **Extend.** Before every write its devices state for a message (a
   setpoint, a start command a ``set`` fires, a command a ``trigger`` fires)
   the worker checks the grant it holds against that write
   (:func:`_shortfall`), the reserve held back, without asking the verdict:
   the connector still judges every write. A ``stop`` message is never
   judged or held for a person: a run that is stopping does not wait, and the
   reserve covers it. When the survey fell short — no step left, a value outside its range, a
   channel it never saw, or the grant expired — the worker files a
   *replacement* request: the steps still unspent, and every range widened
   to the value in hand. Steps are added only when none is left for the
   write in hand. A person approves the whole scope going
   forward, never a bare increment. The new grant is named for the next write;
   the old one is no longer renewed, so its lease lapses. A person is asked
   for at most :data:`MAX_EXTENSIONS` replacements per run; past that a
   replacement is still issued while the switch is at ``allowed``, where it
   asks nobody, and otherwise the write goes to the connector and is refused.

A denial, an expiry of the wait, or a run aborted while it waits ends the
plan with :class:`WriteAuthorizationError` and leaves the machine where it
is: nothing is restored on the run's behalf.

A grant covers finite numbers. A boolean a plan sets (an enum screen moved
with ``True``) is surveyed, judged and written as the ``0``/``1`` it stands
for. A write a device states for a channel of its own is judged as stated: a
boolean there, like any other value that is not a finite number, ends the run
before it asks anybody.

A worker that dies while it waits leaves its request behind. The next worker
of the same holder withdraws every request of that holder when its
environment opens (:func:`withdraw_leftover_requests`), before any plan runs.

The flow is on only where the worker has a ledger directory
(``OSPREY_WRITE_LEDGER_DIR``), which the compose template binds; without one
every plan runs as before.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import threading
import time
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .plan_writes import (
    ChannelWrite,
    UndeclaredWriteError,
    UnstatedWriteError,
    held_to_declaration,
    message_may_writes,
    message_writes,
)

if TYPE_CHECKING:
    from osprey_connectors.write_authorization import Grant

logger = logging.getLogger("osprey.services.bluesky_bridge.write_grant")

#: How long a run waits for a person to answer one request.
WAIT_S_ENV = "BLUESKY_WRITE_AUTHORIZATION_WAIT_S"
DEFAULT_WAIT_S = 900.0
#: How often the wait asks whether the request was approved.
POLL_S = 2.0
#: One renewal of the lease; the heartbeat renews at a third of it.
LEASE_S = 60.0
#: How long a grant stands from its issue. An extension issues a fresh one.
EXPIRES_S = 2 * 3600.0
#: Replacement requests one run may put to a person. Self-issued ones do not count.
MAX_EXTENSIONS = 3
#: The fewest steps an extension for an exhausted budget asks for.
EXTRA_STEPS_FLOOR = 10
#: Messages that can write (:data:`_CAN_WRITE`) the survey steps through before
#: it stops counting. Twice the most steps one authorization allows.
SURVEY_WRITE_CAP = 200_000
#: Messages of any kind the survey steps through before it stops counting, so
#: that a plan that never ends still ends its survey. Reads write nothing and
#: a plan may make hundreds per write (a full-ring ORM makes 288 per point),
#: so this bound sits well above any finite plan's walk.
SURVEY_MESSAGE_CAP = 2_000_000

#: Messages whose answer a plan may compute its next move from. The survey
#: answers them ``None``, so a plan that asks one may go elsewhere for real.
_ANSWERED = frozenset({"read", "locate"})
#: Messages a device can write for: the verbs ``plan_writes`` reads statements of.
_CAN_WRITE = frozenset({"set", "trigger"})

#: The holder a bridge reports requests for: its own lane's queueserver.
WORKER_HOLDER_ENV = "BLUESKY_WORKER_HOLDER"

#: The refusals an extension can answer: the grant is short, not wrong.
EXTENDABLE = frozenset({"auth_exhausted", "auth_range", "auth_channel", "auth_expired"})


class WriteAuthorizationError(RuntimeError):
    """The run has no authorization for its next write, and will not get one."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{detail} [osprey-refusal: {reason}]")


@dataclass
class WriteSurvey:
    """What a plan writes, as far as stepping it without a RunEngine shows.

    Attributes:
        ranges: ``{address: [min, max]}`` of the values each channel is written.
        steps: The writes the plan's devices state, one write call each.
        complete: The plan ran to its end; ``False`` when it stopped early.
        reserve: The writes a stop of the moved devices may make, held back.
        stoppers: The ``id`` of each moved device whose stop is reserved.
    """

    ranges: dict[str, list[float]] = field(default_factory=dict)
    steps: int = 0
    complete: bool = True
    reserve: int = 0
    stoppers: set[int] = field(default_factory=set)

    def add(self, address: str, value: float) -> None:
        bounds = self.ranges.setdefault(address, [value, value])
        bounds[0] = min(bounds[0], value)
        bounds[1] = max(bounds[1], value)


def enabled() -> bool:
    """Whether this worker has a ledger directory to hold write authorizations in."""
    from osprey_connectors.write_authorization import LEDGER_DIR_ENV_VAR

    return bool((os.environ.get(LEDGER_DIR_ENV_VAR) or "").strip())


def _is_boolean(value: Any) -> bool:
    """A Python or NumPy boolean: a value a grant judges as the ``0``/``1`` it stands for."""
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _numeric(msg: Any) -> Any:
    """A ``set`` *msg* with a boolean value replaced by its ``0``/``1``, else *msg* itself.

    A grant's ranges refuse a boolean, so a governed run sends the integer an
    enum channel takes anyway: the same write, in the form the grant judges.
    """
    if getattr(msg, "command", None) != "set" or not msg.args or not _is_boolean(msg.args[0]):
        return msg
    return msg._replace(args=(int(msg.args[0]), *msg.args[1:]))


def _number(address: str, value: Any) -> float:
    """*value* as a finite float, or the error a write authorization would refuse it with.

    A boolean is refused: one a plan sets is swapped for its ``0``/``1`` before
    it is read (:func:`_numeric`), so a boolean here is one a device states for
    a channel of its own, and the device sends it as it is.
    """
    if _is_boolean(value) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise WriteAuthorizationError(
            "auth_range",
            f"The plan sets {address} to {value!r}; a write authorization covers "
            "finite numbers only.",
        )
    return float(value)


def survey_writes(build: Callable[[], Iterable[Any]]) -> Generator[Any, Any, WriteSurvey]:
    """Step a freshly built plan and count what it writes; ``yield from`` it in a plan.

    Only the plan's ``read`` and ``locate`` messages are yielded on, to the
    RunEngine running the caller, and their real answers sent back: neither
    moves anything, and a write computed from where a device sits is then the
    write the run will make. Every other message is answered ``None`` and
    never carried out — no ``set``, ``trigger`` or ``sleep`` of the surveyed
    copy reaches the RunEngine. Every write a device states for a message is
    one step; what a stop of a moved device may write is added to the ranges
    and to :attr:`WriteSurvey.reserve`, once per device. The survey is marked incomplete when the plan
    reads (it may branch on readings that change once it moves), when it
    raises or ends early on a ``None`` it could not use, past
    :data:`SURVEY_WRITE_CAP` messages that can write, and past
    :data:`SURVEY_MESSAGE_CAP` messages of any kind. What it saw up to there
    is kept. A surveyed copy cut short is closed, and whatever its cleanup
    yields or raises on the way out is dropped: none of it is carried out.
    """
    survey = WriteSurvey()
    try:
        plan = iter(build())
    except Exception:  # a plan that cannot be built twice is surveyed as nothing
        logger.debug("write survey: the plan could not be built again", exc_info=True)
        survey.complete = False
        return survey
    reply = None
    writing = 0
    try:
        for _ in range(SURVEY_MESSAGE_CAP):
            try:
                msg = plan.send(reply) if hasattr(plan, "send") else next(plan)
            except StopIteration:
                return survey
            except (WriteAuthorizationError, UnstatedWriteError, UndeclaredWriteError):
                # A refusal of the surveyed copy is the launch's refusal.
                raise
            except Exception:  # the plan needed an answer the survey cannot give
                logger.debug("write survey stopped early", exc_info=True)
                survey.complete = False
                return survey
            reply = None
            command = getattr(msg, "command", None)
            if command in _ANSWERED:
                survey.complete = False
                # The RunEngine's answer. What it throws in here instead (an
                # abort, a read that failed) is the run's, and goes on up.
                reply = yield msg
                continue
            if command in _CAN_WRITE:
                if writing >= SURVEY_WRITE_CAP:
                    break
                writing += 1
            msg = _numeric(msg)
            for write in message_writes(msg):
                survey.add(write.address, _number(write.address, write.value))
                survey.steps += 1
            if msg.command == "set" and id(msg.obj) not in survey.stoppers:
                survey.stoppers.add(id(msg.obj))
                for write in message_may_writes(msg):
                    survey.add(write.address, _number(write.address, write.value))
                    survey.reserve += 1
        survey.complete = False
        return survey
    finally:
        # The surveyed copy is never run, so how it takes being closed is not
        # the launch's business: a plan that yields from a ``finally`` (a
        # restore, an unstage) raises "generator ignored GeneratorExit" here.
        close = getattr(plan, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                logger.debug("write survey: closing the surveyed copy failed", exc_info=True)


def _wait_s() -> float:
    raw = os.environ.get(WAIT_S_ENV)
    try:
        return float(raw) if raw else DEFAULT_WAIT_S
    except ValueError:
        return DEFAULT_WAIT_S


def _section() -> Any:
    from osprey_connectors import config as connectors_config

    try:
        return connectors_config.get_config_value("control_system", {})
    except (FileNotFoundError, KeyError, RuntimeError):
        return {}


def _shortfall(grant: Grant, spent: int, address: str, value: float) -> str | None:
    """Which of the grant's own terms *one more write* of *value* to *address* falls short of.

    The terms a replacement can widen (:data:`EXTENDABLE`), judged from the
    grant the worker holds and the steps it has spent under it. Everything
    else (a stop, the switch moving, a lapsed lease) is the connector's to
    refuse.
    """
    if time.time_ns() >= grant.expires_at_ns:
        return "auth_expired"
    bound = grant.channels.get(address)
    if bound is None:
        return "auth_channel"
    if not bound.holds(value):
        return "auth_range"
    if spent >= grant.steps:
        return "auth_exhausted"
    return None


class PlanAuthorization:
    """One plan run's write authorization: acquired, extended, released."""

    def __init__(self, plan_name: str, owner: str, target: str) -> None:
        self.plan_name = plan_name
        self.owner = owner
        self.target = target
        self.grant: Any = None
        self.spent = 0
        #: Steps held back for what a stop of the moved devices may write.
        self.reserved = 0
        #: The ``id`` of each moved device whose stop is reserved.
        self.stoppers: set[int] = set()
        #: Replacements a person was asked for.
        self.extensions = 0
        #: ``True`` once the run was found to need no authorization (switch off).
        self.ungoverned = False
        self._pending: str | None = None
        self._previous_env: str | None = None
        self._stop = threading.Event()
        self._heartbeat: threading.Thread | None = None

    # -- acquiring ------------------------------------------------------------

    def acquire(
        self, ranges: dict[str, list[float]], steps: int, *, label: str, ask: bool = True
    ) -> Generator[Any, Any, bool]:
        """Hold a grant for *ranges* and *steps*: self-issued at ``allowed``, asked for below.

        At ``off`` nothing is issued or asked and :attr:`ungoverned` is set.
        With *ask* false, at ``asked`` nothing is filed and the grant held
        stays. Returns whether a request was filed for a person.
        """
        from osprey_connectors import write_authorization as wa

        if steps > wa.MAX_STEPS:
            raise WriteAuthorizationError(
                "auth_exhausted",
                f"Plan {self.plan_name!r} needs {steps} writes; one authorization allows at most "
                f"{wa.MAX_STEPS}.",
            )
        channels = {address: (low, high) for address, (low, high) in ranges.items()}
        expires_at_ns = time.time_ns() + int(min(EXPIRES_S, wa.MAX_EXPIRES_S - 60) * 1e9)
        try:
            grant = wa.self_issue(
                _section(),
                self.target,
                channels,
                steps=steps,
                expires_at_ns=expires_at_ns,
                lease_s=LEASE_S,
                label=label,
                owner=self.owner,
            )
        except wa.AuthorizationRefused as refused:
            if refused.reason == "switch_off":
                self.ungoverned = True
                return False
            if refused.reason != "auth_revoked":
                raise WriteAuthorizationError(refused.reason, str(refused)) from refused
            if not ask:
                return False
            grant = yield from self._ask(channels, steps, expires_at_ns, label)
            self._hold(grant)
            return True
        self._hold(grant)
        return False

    def _ask(
        self,
        channels: dict[str, tuple[float, float]],
        steps: int,
        expires_at_ns: int,
        label: str,
    ) -> Generator[Any, Any, Any]:
        """File a request and wait for its grant, sleeping through the RunEngine."""
        from bluesky import plan_stubs as bps

        from osprey_connectors import write_authorization as wa

        try:
            request = wa.write_request(
                self.target,
                channels,
                steps=steps,
                expires_at_ns=expires_at_ns,
                lease_s=LEASE_S,
                label=label,
                owner=self.owner,
            )
        except wa.AuthorizationRefused as refused:
            raise WriteAuthorizationError(refused.reason, str(refused)) from refused
        self._pending = request.id
        logger.warning(
            "Plan %s awaits approval of write request %s for %s: %d write(s) on %d channel(s) (%s)",
            self.plan_name,
            request.id,
            self.owner,
            steps,
            len(channels),
            label,
        )
        wait_s = _wait_s()
        deadline = time.monotonic() + wait_s
        try:
            while True:
                issued = self._switch(request.id, channels, steps, expires_at_ns, label)
                if issued is not None:
                    return issued
                try:
                    grant = wa.approved_grant(request.id, owner=self.owner)
                except wa.AuthorizationRefused as refused:
                    raise WriteAuthorizationError(refused.reason, str(refused)) from refused
                if grant is not None:
                    # Once more: a stop that landed between this poll's read
                    # and the approval leaves the approved grant unused. It
                    # was never leased, so it authorizes nothing.
                    issued = self._switch(request.id, channels, steps, expires_at_ns, label)
                    return grant if issued is None else issued
                if time.monotonic() >= deadline:
                    raise WriteAuthorizationError(
                        "auth_timeout",
                        f"Nobody approved write request {request.id} for plan "
                        f"{self.plan_name!r} within {wait_s:.0f} s.",
                    )
                yield from bps.sleep(POLL_S)
        finally:
            self._withdraw()

    def _switch(
        self,
        request_id: str,
        channels: dict[str, tuple[float, float]],
        steps: int,
        expires_at_ns: int,
        label: str,
    ) -> Any:
        """Read the switch while the run waits: the worker's own grant at ``allowed``, else ``None``.

        Read the way the run's acquire reads it, by asking to self-issue: at
        ``asked`` that is refused ``auth_revoked`` and the wait goes on; at
        ``allowed`` the grant is issued and the run stops waiting. A grant the
        run then leaves unused was never leased, so it authorizes nothing and
        blocks nobody.

        Raises:
            WriteAuthorizationError: ``switch_off`` once writes are off, so the
                request is withdrawn and an approval given after the stop is
                never used; any other refusal as the acquire raises it.
        """
        from osprey_connectors import write_authorization as wa

        try:
            return wa.self_issue(
                _section(),
                self.target,
                channels,
                steps=steps,
                expires_at_ns=expires_at_ns,
                lease_s=LEASE_S,
                label=label,
                owner=self.owner,
            )
        except wa.AuthorizationRefused as refused:
            if refused.reason == "auth_revoked":  # asked: a person still decides
                return None
            if refused.reason == "switch_off":
                raise WriteAuthorizationError(
                    "switch_off",
                    f"Writes to {self.target} were turned off while plan {self.plan_name!r} "
                    f"waited for approval of write request {request_id}; the request is "
                    "withdrawn.",
                ) from refused
            raise WriteAuthorizationError(refused.reason, str(refused)) from refused

    def _withdraw(self) -> None:
        from osprey_connectors import write_authorization as wa

        request, self._pending = self._pending, None
        if request is None:
            return
        try:
            wa.withdraw_request(request)
        except Exception:  # a request left behind expires; it never authorizes anything
            logger.warning("Could not withdraw write request %s", request, exc_info=True)

    def _hold(self, grant: Any) -> None:
        """Open the lease, name the grant to this process's writes, keep the lease renewed."""
        from osprey_connectors import write_authorization as wa

        try:
            wa.start_lease(grant.id, owner=self.owner)
        except wa.AuthorizationRefused as refused:
            raise WriteAuthorizationError(refused.reason, str(refused)) from refused
        if self.grant is None:
            self._previous_env = os.environ.get(wa.AUTHORIZATION_ENV_VAR)
        self.grant = grant
        self.spent = 0
        os.environ[wa.AUTHORIZATION_ENV_VAR] = grant.id
        logger.info(
            "Plan %s holds write authorization %s (approved from %s), %d step(s)",
            self.plan_name,
            grant.id,
            grant.approver.surface,
            grant.steps,
        )
        if self._heartbeat is None:
            self._heartbeat = threading.Thread(
                target=self._renew_loop, name=f"write-grant-{self.plan_name}", daemon=True
            )
            self._heartbeat.start()

    def _renew_loop(self) -> None:
        from osprey_connectors import write_authorization as wa

        while not self._stop.wait(LEASE_S / 3):
            grant = self.grant
            if grant is not None and not wa.renew_lease(grant.id, owner=self.owner):
                logger.warning("The lease of write authorization %s could not be renewed", grant.id)

    # -- each write ---------------------------------------------------------

    def before_write(
        self, address: str, value: Any, *, reserve: bool = False
    ) -> Generator[Any, Any, None]:
        """Make sure the grant covers this write, extending it when it falls short.

        With *reserve*, the write is one a stop may make: it is judged the
        same way and then held back rather than spent.
        """
        if self.ungoverned:
            return
        number = _number(address, value)
        if self.grant is None:
            # The survey saw no write: the first one opens the grant.
            yield from self.acquire(
                {address: [number, number]},
                EXTRA_STEPS_FLOOR,
                label=f"bluesky {self.plan_name}",
            )
            if self.ungoverned:
                return
        reason = _shortfall(self.grant, self.spent + self.reserved, address, number)
        if reason is not None:
            yield from self._extend(address, number, reason)
        if reserve:
            self.reserved += 1
        else:
            self.spent += 1

    def _extend(self, address: str, value: float, reason: str) -> Generator[Any, Any, None]:
        """Ask for a grant replacing the current one, wide enough for this write."""
        old = self.grant
        ranges = {name: [bound.min, bound.max] for name, bound in old.channels.items()}
        low, high = ranges.get(address, [value, value])
        ranges[address] = [min(low, value), max(high, value)]
        # The replacement carries the steps still unspent and the reserve held
        # back for a stop. A value, a channel or an expiry the grant missed
        # widens its scope, not its budget: steps are added only once none is
        # left for this write. Adding them on every miss compounds, so a run
        # whose writes each miss by one value outgrows any authorization.
        unspent = max(old.steps - self.spent - self.reserved, 0)
        steps = unspent + self.reserved
        if unspent == 0:
            steps += max(EXTRA_STEPS_FLOOR, old.steps // 2)
        label = (
            f"bluesky {self.plan_name}: extends {old.id[:8]} ({reason}; {self.spent} of "
            f"{old.steps} spent; {address} = {value:g})"
        )
        may_ask = self.extensions < MAX_EXTENSIONS
        asked = yield from self.acquire(ranges, steps, label=label, ask=may_ask)
        if asked:
            self.extensions += 1
        elif not may_ask and self.grant is old and not self.ungoverned:
            logger.warning(
                "Plan %s: write authorization %s refuses %s (%s) and the run has asked for its "
                "%d replacements",
                self.plan_name,
                old.id,
                address,
                reason,
                MAX_EXTENSIONS,
            )

    # -- the end --------------------------------------------------------------

    def release(self) -> None:
        """Stop renewing, withdraw a pending request, and name no grant any more."""
        from osprey_connectors import write_authorization as wa

        self._stop.set()
        self._withdraw()
        if self.grant is not None:
            if self._previous_env is None:
                os.environ.pop(wa.AUTHORIZATION_ENV_VAR, None)
            else:
                os.environ[wa.AUTHORIZATION_ENV_VAR] = self._previous_env


def awaiting_approval() -> dict[str, Any] | None:
    """The write request this lane's worker is waiting on, for the queue summary.

    Read on the bridge's side: the requests directory the deployment binds
    read-only (``OSPREY_WRITE_REQUESTS_DIR``), narrowed to the requests filed
    by this lane's queueserver (:data:`WORKER_HOLDER_ENV`). A worker runs one
    plan at a time and withdraws its request once it is answered or the run
    ends, and a new worker withdraws what a dead one left
    (:func:`withdraw_leftover_requests`), so a live request is the running
    plan's. Should two be there at once, the newest is the one a run waits
    on. ``None`` when there is none, or when the bridge has no directory to
    read.
    """
    from datetime import UTC, datetime
    from pathlib import Path

    from osprey_connectors import write_authorization as wa

    holder = (os.environ.get(WORKER_HOLDER_ENV) or "").strip()
    directory = (os.environ.get(wa.REQUESTS_DIR_ENV_VAR) or "").strip()
    if not holder or not directory:
        return None
    try:
        requests, _unreadable = wa.list_requests(Path(directory))
    except OSError:
        return None
    now = time.time_ns()
    mine = [r for r in requests if r.holder == holder and r.expires_at_ns > now]
    if not mine:
        return None
    request = max(mine, key=lambda r: r.requested_at_ns)

    def iso(ns: int) -> str:
        return datetime.fromtimestamp(ns / 1e9, tz=UTC).isoformat(timespec="seconds")

    return {
        "id": request.id,
        "owner": request.owner,
        "target": request.target,
        "steps": request.steps,
        "channels": sorted(request.channels),
        "label": request.label,
        "requested_at": iso(request.requested_at_ns),
        "expires_at": iso(request.expires_at_ns),
    }


def withdraw_leftover_requests() -> tuple[str, ...]:
    """Withdraw every request this worker's holder left behind; the ids withdrawn.

    Called when the worker's environment opens, before any plan runs: a
    request still filed under this holder then belongs to a worker that died
    while it waited (a restarted container, a closed environment). Left in
    place it would stay on the chip until it expires, and approving it would
    issue a grant no run holds. Each lane's worker is its own holder, so
    another lane's requests are never touched. Nothing happens without a
    ledger directory.
    """
    if not enabled():
        return ()
    from osprey_connectors import write_authorization as wa
    from osprey_connectors.identity import acting_identity

    directory = wa.requests_dir()
    if directory is None:
        return ()
    try:
        requests, _unreadable = wa.list_requests(directory)
    except OSError:
        logger.warning("Could not list the write requests in %s", directory, exc_info=True)
        return ()
    holder = acting_identity()
    withdrawn = []
    for request in requests:
        if request.holder != holder:
            continue
        try:
            if wa.withdraw_request(request.id):
                withdrawn.append(request.id)
        except Exception:  # a request left behind expires; it never authorizes anything
            logger.warning("Could not withdraw write request %s", request.id, exc_info=True)
    if withdrawn:
        logger.warning(
            "Withdrew %d write request(s) a previous worker of %s left waiting: %s",
            len(withdrawn),
            holder,
            ", ".join(withdrawn),
        )
    return tuple(withdrawn)


def run_under_grant(
    plan_name: str,
    declares_writes: bool,
    build: Callable[[], Iterable[Any]],
    plan: Iterable[Any],
) -> Generator[Any, Any, Any]:
    """Run *plan* held to its declaration, with every write under a write authorization.

    *build* makes a fresh copy of the same plan for the survey; *plan* is the
    one the RunEngine runs. Must be entered inside the wrapper's
    ``bind_owner``, so the owner is the queue item's. The grant names the
    control target this worker's lane declares, the target its connector is
    stamped with.

    Both copies run through ``plan_writes.held_to_declaration`` with
    *declares_writes*, the declaration guard inside the grant: the survey
    steps the held copy, so an undeclared or unstated write it sees refuses
    the launch before anything is asked, and the run's held plan sits between
    the plan and the grant's check, so a write only the run reaches is refused
    before the check can ask anybody. A run with no ledger directory, no owner
    or no write is held to its declaration all the same.
    """
    from bluesky.preprocessors import plan_mutator, single_gen

    from osprey.services.bluesky_bridge.queue_backend import require_lane_target
    from osprey_connectors.posture_store import NO_OWNER, current_owner

    def held(copy: Iterable[Any]) -> Generator[Any, Any, Any]:
        return held_to_declaration(plan_name, declares_writes, copy)

    owner = current_owner()
    if not enabled() or owner is NO_OWNER or not isinstance(owner, str):
        return (yield from held(plan))
    survey = yield from survey_writes(lambda: held(build()))
    if survey.complete and survey.steps == 0 and survey.reserve == 0:
        return (yield from held(plan))
    authorization = PlanAuthorization(plan_name, owner, require_lane_target(f"run {plan_name}"))
    authorization.reserved = survey.reserve
    authorization.stoppers = set(survey.stoppers)
    try:
        if survey.steps or survey.reserve:
            headroom = 0 if survey.complete else EXTRA_STEPS_FLOOR
            yield from authorization.acquire(
                survey.ranges,
                survey.steps + headroom + survey.reserve,
                label=f"bluesky {plan_name}: {survey.steps} write(s) seen"
                + (f" + {headroom} headroom" if headroom else "")
                + (f" + {survey.reserve} if stopped mid-move" if survey.reserve else ""),
            )

        def check(msg: Any) -> tuple[Any, None]:
            if authorization.ungoverned:
                return None, None
            numeric = _numeric(msg)
            if numeric is not msg:
                # Only swapped: the mutator sees the new message as one of
                # its own and brings it back here, where it is judged once.
                return single_gen(numeric), None
            # Read here, in the mutator itself, so a statement's refusal is
            # raised out of the run and never thrown into the plan.
            writes = message_writes(msg)
            moved = id(msg.obj)
            stop: tuple[ChannelWrite, ...] = ()
            if msg.command == "set" and moved not in authorization.stoppers:
                stop = message_may_writes(msg)
            if not writes and not stop:
                return None, None

            def head() -> Generator[Any, Any, Any]:
                if stop:
                    authorization.stoppers.add(moved)
                for write in stop:
                    yield from authorization.before_write(write.address, write.value, reserve=True)
                for write in writes:
                    yield from authorization.before_write(write.address, write.value)
                return (yield from single_gen(msg))

            return head(), None

        return (yield from plan_mutator(held(plan), check))
    finally:
        authorization.release()
