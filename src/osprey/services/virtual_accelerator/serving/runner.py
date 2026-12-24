"""The runner that serves a composite on Channel Access and PVAccess.

:class:`ModelRunner` serves a composite: every channel the composite
declares is one of its variables, so the base class serves them all on both
transports from one configuration, and the model RPC is answered over the
composite's simulator view
(:meth:`~osprey.services.virtual_accelerator.serving.model_surface.ModelSurface.for_view`).

**This module imports the CA server extension**, through the serving
package (``lume_pva_apg``) it builds on. It is reached lazily
(``serving.runner``, never an eager re-export) precisely so that importing
the serving package stays cheap; see the package docstring.

**Limit alarms.** A channel whose behaviour states ``alarm_limits`` is posted in
the alarm its value is in, on both transports, from the composite's one rule
(``Composite.limit_alarm``) applied to the value posted: on PVAccess as each
value is packed, on Channel Access as the driver is given it. An undefined
condition and a refused put's alarm are stated after and stand above it.

**The pass thread.** One thread, :data:`SCHEDULER_THREAD`, queues every
periodic and timed pass, when the
:class:`~osprey_connectors.simulation.passes.PassScheduler` the in-process
simulator drives too says it is due; the base class's ticker is not started.

**Timed passes.** In a view holding a ``fast`` or ``event`` channel, or a
waveform posted at a rate, the pass thread queues a timed pass at
the earlier of the next fast period and the composite's next deadline, never
more than one at a time, as a jobs-only queue item: the run loop runs the job
and no pass of its own. The job advances the composite, reads the names the
composite emitted and, when the fast period fell due, the ``fast`` names, and
posts them with a forced Channel
Access event (:mod:`~osprey_connectors.simulation.passes`).
Every other pass posts the two classes changed-only, except the names it
drained as emitted, so a step is published once, by whichever pass advanced
over it.

**Streams.** A waveform whose behaviour states ``stream`` is posted at its rate
at an unchanged value: the composite emits it when a post is due, the pass
that drains it posts it with a forced Channel Access event, and its next post
is the composite's deadline, so such a view gets timed passes too. The
array PVAccess carries is numbered: its ``uniqueId`` is the stream's posts
since the last reset, the number a channel counting the stream reads, and its
``dataTimeStamp`` the post's time.

**Periodic passes.** The run loop runs one item at a time, and a pass over
a large view takes longer than a client should wait for its put. So a
periodic pass is a chain of slices, each a jobs-only queue item of its own:
a slice reads :data:`POST_SLICE` channels, posts those a client does not hold
yet and queues the next slice behind whatever arrived meanwhile. A write, a
timed pass or a model RPC call queued during a periodic pass therefore waits
for one slice, never for the pass, and a put is completed by its own write
pass. Each channel is read once per pass and posted from that read; a write
served between two slices is seen by the slices after it. The pass is
recorded once, when its last slice has posted, and a slice that fails ends
it as a failed pass. The pass thread starts the next periodic pass one tick
after the last one ended, so however long a pass takes the loop rests a tick
between two.

**Sliced posts.** Any other pass that posts a large view -- start-up, a
reset, a write to a channel whose reach is unknown -- reads it whole and takes
longer to post than the fast period lasts. So in a view with a
timed channel such a pass posts :data:`POST_SLICE` values at a time, the timed and
forced names first, and between slices runs a timed pass if one fell due. The
names one drain of the composite's emission returned are one step, so they all
go in the first slice, however many there are. A
name that timed pass posted is dropped from the slices still to come, whose
value for it is the older one. The read that precedes the post is not sliced:
a timed pass waits for it.

**Queued writes.** The runner opens no batching window, so a write that
arrives alone is served at once. The plain writes already queued behind it
when its cycle starts, each to a channel the pass does not hold yet, are
served by that same pass: one ``model.set``, one readback, one post, and
every put completed by it. Merging stops at the first queued item that is
anything else, which is served next as it was queued, so nothing is served
out of its arrival order. A merged pass that fails is rolled back and its
writes are served one cycle each, so every put gets its own verdict.

**Unreachable channels.** The addresses the composite's active scenarios
make ``unreachable`` (under ``channel_faults``) are withheld on both
transports, as a stopped IOC withholds its channels: on Channel Access the server no longer answers a
search for them and drops every channel already attached, so a held client
sees its channel disconnect and a read of it fails as unreachable; on
PVAccess the shared PV is closed, so a read waits and times out. Nothing is
posted for them meanwhile, and no frozen value stands in. When the scenario
ends they are served again with their current value, posted on both
transports by the pass that notices. The change is noticed by the next
publishing pass, a tick at the latest. Channel Access records are dropped
and rebuilt on the server's own thread, between two of its processing
calls; the pass waits for that swap and takes the new unreachable set only once
it is done, so a swap that fails or does not run in time fails the pass and
the next pass makes the whole change again. A put whose pass completes after
its record was dropped is not completed: the record, and with it the
client's channel, is gone, so the driver skips the post and the completion
of a name it no longer serves.

**The put record.** A runner given a put record
(:mod:`~osprey.services.virtual_accelerator.serving.put_record`) records every
Channel Access put at the entry of its driver's ``write``, before the put is
refused or queued, and closes it with the verdict of its pass.
Without one, the default, the driver's ``write`` is the base class's and
nothing is recorded.

**The step clock.** A runner ticks a
:class:`~osprey.services.virtual_accelerator.serving.step_clock.StepClock`
once per periodic pass, as the pass's first slice starts, never on a timed
pass or a write pass. The clock follows the composite's active scenarios:
before the tick it has the composite take up any change of them, which starts
the count at zero, so the restart always lands before the tick, whichever
pass would have seen the change first. While the active scenarios select the
``passes`` clock, every value a pass posts carries the step clock's instant,
taken once per post as the values are read, so the reads between two ticks
carry one; on the ``wall`` clock a post carries the wall clock's instant, as it
always did. The put record and the scheduling of passes stay on the wall
clock.

While the active scenarios have the clock count writes, the runner counts
every client put that reaches the run loop, as its pass starts and whether
the pass then succeeds or fails; puts taken into one pass are counted
together. When the count moves the step, the runner first reads every served
name at the new step and posts those a client does not hold yet, then runs
the put's pass, so the put completes with every reading of the new step
posted. A put refused before it is queued, a model RPC write and the
runner's own passes count nothing.

Every model access happens on the run loop's thread. The composite is not
thread-safe, so a model RPC call taken on a p4p worker thread is answered by
a job the run loop runs, never on the thread that received it; that rule is
kept by the RPC handler,
:mod:`~osprey.services.virtual_accelerator.serving.model_rpc_handler`.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Collection
from functools import partial
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING, Any, cast

from lume.variables import NDVariable, StrVariable
from lume_pva_apg.runner import Runner
from p4p import Value
from p4p.server.thread import SharedPV

from osprey.services.virtual_accelerator.serving.alarm_codes import ca_alarm, pva_alarm
from osprey.services.virtual_accelerator.serving.array_put import filled, miscount
from osprey.services.virtual_accelerator.serving.health import write_document
from osprey.services.virtual_accelerator.serving.model_rpc import REPLY_TYPE, RPC_PV
from osprey.services.virtual_accelerator.serving.model_rpc_handler import (
    RpcFrontDoor,
    instance_name,
    pva_endpoint,
)
from osprey.services.virtual_accelerator.serving.model_surface import ModelSurface
from osprey.services.virtual_accelerator.serving.put_record import (
    INDEX_OUT_OF_RANGE,
    READ_ONLY,
    REFUSED_BY_DRIVER,
    UNKNOWN_NAME,
    PutRecord,
    PutRecorder,
)
from osprey.services.virtual_accelerator.serving.record_names import (
    VALUE_FIELD,
    serve_value_field_names,
)
from osprey.services.virtual_accelerator.serving.runner_config import (
    HEALTH_KEYS,
    apply_safety,
    server_health_addresses,
)
from osprey.services.virtual_accelerator.serving.step_clock import StepClock
from osprey_connectors.simulation.passes import (
    Due,
    PassRoster,
    PassScheduler,
    changed_outputs,
    forced_names,
    readback,
    timed_pass_names,
    untimed_outputs,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from lume.model import LUMEModel

    from osprey_connectors.simulation.alarms import LimitAlarm
    from osprey_connectors.simulation.composite import Composite
    from osprey_connectors.simulation.view import SimulatorView

LOG = logging.getLogger(__name__)

#: The name of the thread that queues every periodic and timed pass.
SCHEDULER_THREAD = "osprey-va-passes"

#: How many channels one slice of a periodic pass reads and posts, and how
#: many values one slice of any other pass's post carries in a view with a
#: timed channel: few enough that a slice takes well under the default fast
#: period, so that is the longest a queued write or timed pass waits for one.
POST_SLICE = 2000

#: The longest the pass thread sleeps before it looks again, so a stop or a
#: moved deadline that set no wake is seen within it.
_PASS_POLL_S = 1.0

#: How often a pass thread failure that keeps recurring is logged again, with
#: the count of rounds it failed since.
_REPEAT_LOG_S = 60.0

#: How long the CA server's thread processes before it looks again for what the
#: run loop handed it. A put the run loop completed is told to its client by
#: that thread's next processing call, so this is the longest a served put
#: waits to be acknowledged.
_CA_PROCESS_S = 0.01

#: How long a pass waits for the CA server's thread to swap unreachable channels' records.
_CA_JOB_TIMEOUT_S = 5.0


class ModelRunner(Runner):
    """Serves a composite's channels on both transports, and its model RPC on PVA.

    ``pvaccess=False`` serves Channel Access alone: no PVAccess server is
    created and the model RPC is not served.

    The configuration is ``Runner.generate_config`` over the composite with
    the view's write safety applied
    (:func:`~osprey.services.virtual_accelerator.serving.runner_config.apply_safety`).
    A write pass reads back every served channel except those the view says
    refresh ``periodic``, which the next periodic pass publishes. A write
    pass of physics settings alone reads back only the settings, their
    readbacks and what their models compute from their settings, the one
    part of the composite a setting changes
    (:meth:`~osprey_connectors.simulation.passes.PassRoster.readback`).
    Of what it reads, a write pass publishes the written channels and those
    whose value or undefined condition changed since they were last
    published. A periodic pass reads them all, a slice at a time, and
    publishes the same way, together with the channels of a write refused
    since they were last published, so a refused put's alarm lasts until the
    next periodic pass (:meth:`_periodic_slice`). Any other pass with no
    input values -- start-up, a reset -- reads and publishes them all.
    The writes queued when a write's cycle starts share its pass
    (:meth:`_run_cycle`).
    A failed pass rolls the composite back to the state cached before it only
    when ``model.set`` had already succeeded: a refused ``set`` leaves the
    composite as it was, and a model with ``restore`` takes the cached state
    back through it, so no engine sees the rollback as a client write. The
    model RPC's write verbs reply only after a publishing pass has run. Every
    publishing pass's outcome, success or failure, is recorded in the
    surface's health record, which ``status`` reports and which is rewritten
    to the health file after every pass when one is named. A timed pass
    records its outcome only when it differs from the last one recorded.
    An IOC health address whose variable is text is served on Channel Access
    as a string record, the ``stringin`` it stands in for.
    """

    _cycle_requested_names: tuple[str, ...]

    #: When the ``fast`` names were last posted by a timed pass, on the monotonic clock.
    _fast_posted_at: float = 0.0
    #: When a timed pass run between the slices of a post last posted them, likewise.
    _fast_sliced_at: float = 0.0
    #: Whether a sliced post is under way, so a timed pass run between its
    #: slices posts whole.
    _slicing: bool = False
    #: The addresses withheld because an active scenario makes them unreachable.
    _stopped: frozenset[str] = frozenset()
    #: The waveforms the view's seeds post at a rate.
    _streams: frozenset[str] = frozenset()
    #: What ties the put record to the driver's writes; ``None`` records nothing.
    _put_recorder: PutRecorder | None = None
    #: When each pass is due, and the one record of whether a periodic pass is
    #: queued or under way; held under ``_tick_lock``.
    _passes: PassScheduler
    #: The composite's next deadline as it gave it, on the wall clock.
    _deadline_at: float | None = None

    # The stock driver comes with the CA extra; a stand-in runner without it serves no CA.
    if getattr(Runner, "CaDriver", None) is not None:

        class CaDriver(Runner.CaDriver):
            """The stock driver, quiet for a name whose record was dropped as unreachable.

            A put whose pass completes after its record was dropped would post to
            and complete a record that is gone; its client's channel went with
            the record, so there is nothing to tell it.
            """

            def _dropped(self, reason: str) -> bool:
                from pcaspy.driver import manager  # type: ignore[import-not-found]

                return reason not in manager.pvs[self.port]

            def setParam(self, reason: str, value: Any, timestamp: Any = None) -> None:
                """The stock post, then the alarm ``value`` is in under its channel's limits.

                The stock driver recomputes a record's alarm from each value it
                is given and knows no limits; an undefined condition or a
                refused put is stated after this call and stands above it.
                """
                if self._dropped(reason):
                    return
                super().setParam(reason, value, timestamp)
                alarm = self.runner._limit_alarm(self.runner.pv_to_var.get(reason), value)
                if alarm is not None:
                    self.setParamStatus(reason, *ca_alarm(alarm))

            def updatePV(self, reason: str) -> None:
                if not self._dropped(reason):
                    super().updatePV(reason)

            def callbackPV(self, reason: str) -> None:
                if not self._dropped(reason):
                    super().callbackPV(reason)

            def write(self, reason: str, value: Any) -> Any:
                """The stock write, recorded at its entry when the runner keeps a put record."""
                recorder = self.runner._put_recorder
                if recorder is None:
                    return super().write(reason, value)
                return recorder.write(
                    reason,
                    value,
                    write=super().write,
                    native_type=self.runner._ca_native_type(reason),
                    cause=self.runner._ca_refusal_cause,
                )

        ca_driver_cls = CaDriver

    def __init__(
        self,
        composite: LUMEModel,
        view: SimulatorView,
        *,
        model_write_token: str | None,
        tick_interval_s: float | None = None,
        instance: str | None = None,
        health_file: Path | None = None,
        failed_pass_tolerance: int | None = None,
        fast_interval_s: float = 0.1,
        put_record: PutRecord | None = None,
        step_clock: StepClock | None = None,
        pvaccess: bool = True,
    ) -> None:
        """Serve ``composite``, built from the simulator view ``view``.

        Args:
            composite: the composite over the view.
            view: the simulator view.
            model_write_token: the secret a model RPC write must present, or
                ``None`` to refuse every model write. Never logged.
            tick_interval_s: the tick: how long after one periodic pass ends
                the next starts, or ``None`` for no periodic pass.
            instance: the instance name the model RPC's ``status`` reports,
                or ``None`` for the host this server answers as.
            health_file: where the health record is rewritten, atomically,
                after every publishing pass, or ``None`` to keep it in
                process only.
            failed_pass_tolerance: how many consecutive failed publishing
                passes the health record still counts as ``degraded``, or
                ``None`` for the default of
                :data:`~osprey.services.virtual_accelerator.serving.runner_config.HEALTH_KEYS`.
            fast_interval_s: the fast period in seconds, the longest a timed
                pass waits for the next; used only when the view holds a
                ``fast`` or ``event`` channel.
            put_record: the record every Channel Access put is written to at
                the entry of the driver's ``write``, or ``None``, the
                default, to record nothing.
            step_clock: the step clock that follows ``composite``, ticked once
                per periodic pass, or ``None`` for one of the runner's own,
                which posts on the wall clock.
            pvaccess: whether PVAccess is served beside Channel Access.
                ``False`` creates no PVAccess server, so the process opens no
                PVAccess socket and the model RPC, which PVAccess alone
                carries, is not served.

        Raises:
            ValueError: ``fast_interval_s`` is not a number greater than zero.
        """
        if (
            isinstance(fast_interval_s, bool)
            or not isinstance(fast_interval_s, int | float)
            or not fast_interval_s > 0
        ):
            raise ValueError(
                f"the fast period must be a number greater than zero, got {fast_interval_s!r}"
            )
        self._fast_interval_s = float(fast_interval_s)
        self._step_clock = StepClock() if step_clock is None else step_clock
        self._put_recorder = PutRecorder(put_record) if put_record is not None else None
        self._view = view
        self._health_file = health_file
        texture_reach = getattr(composite, "texture_reach", None)
        roster = PassRoster.of(view, texture_reach() if callable(texture_reach) else None)
        self._periodic = roster.periodic
        self._server_health = server_health_addresses(view)
        self._setting_records = roster.writes
        self._written: frozenset[str] = frozenset()
        self._write_pass = False
        self._served: dict[str, Any] = {}
        self._set_landed = False
        self._pass_started = False
        self._passes_run = 0
        self._first_pass_error: str | None = None
        self._fast = roster.fast
        self._streams = roster.streams
        self._timed_names = roster.timed
        self._needs_timed = bool(self._timed_names)
        self._forced: frozenset[str] = frozenset()
        self._last_ok: bool | None = None
        #: The composite's next deadline on the monotonic clock the passes run on.
        self._deadline: float | None = None
        self._deadline_at = None
        self._timed_lock = threading.Lock()
        self._timed_pending = False
        self._scheduler: threading.Thread | None = None
        self._scheduler_stop: threading.Event | None = None
        self._rearm = threading.Event()
        #: Set while no periodic pass is queued or under way.
        self._periodic_idle = threading.Event()
        self._periodic_idle.set()
        self._stopped = frozenset()
        #: Jobs the Channel Access server's thread runs between processing calls.
        self._ca_jobs: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        #: A dropped Channel Access record's database entry, by name, to rebuild it from.
        self._ca_dropped: dict[str, Any] = {}
        config = apply_safety(Runner.generate_config(composite, prefix=""), view)
        if tick_interval_s is not None:
            config["tick_interval_s"] = tick_interval_s
        config["failed_pass_tolerance"] = (
            failed_pass_tolerance
            if failed_pass_tolerance is not None
            else HEALTH_KEYS["failed_pass_tolerance"]
        )
        if not pvaccess:
            config["protocol"] = ["ca"]
        # Built here, not with the model RPC channel: the health record every
        # publishing pass writes is the surface's, on either set of transports.
        # Without PVAccess there is no endpoint, and no ``status`` to report it.
        # The base class types its model as a LUMEModel; the model this runner
        # serves is the composite over the view, which is what the surface reads.
        self._surface = ModelSurface.for_view(
            cast("Composite", composite),
            view,
            instance=instance if instance is not None else instance_name(),
            endpoint=pva_endpoint() if pvaccess else "",
            model_write_token=model_write_token,
            failed_pass_tolerance=config["failed_pass_tolerance"],
        )
        serve_value_field_names()
        super().__init__(model=composite, config=config)
        self._passes = PassScheduler(
            self._tick_interval_s,
            self._fast_interval_s,
            timed=self._needs_timed,
            now=time.monotonic(),
        )

    def first_pass(self) -> str | None:
        """Run the start-up publishing pass; the error it failed on, or ``None``.

        Call it before :meth:`run`, on the thread that will call :meth:`run`,
        so every model access stays on one thread. It runs queued items until
        one has run a publishing pass. The start-up item is always queued, and
        a jobs-only item ahead of it runs no pass, so it returns once that item
        has run.
        """
        while self._passes_run < 1:
            self._run_cycle(self.queue.get())
        return self._first_pass_error

    def _run_cycle(self, item: dict[str, Any]) -> None:
        """Serve ``item``, a write together with the plain writes queued behind it.

        A plain write carries values and nothing else: no reset, no job, no
        tick. When ``item`` is one, the plain writes already in the queue are
        taken into its pass, up to the first item that is not one or that
        writes a channel the pass already holds. That item is served next,
        unchanged, by the same rule, so arrival order holds and a channel
        written twice gets a pass per value. Nothing is waited for: an empty
        queue leaves ``item`` a pass of its own.

        A merged pass that succeeds completes every put it served. One that
        fails is rolled back as any failed pass is, records no outcome, and
        its writes are then served one cycle each in arrival order, so a put
        is refused only when its own write is.
        """
        following: dict[str, Any] | None = item
        while following is not None:
            item = following
            merged, following = self._queued_writes(item)
            self._count_writes(1 + len(merged) if item["values"] else 0)
            if not merged:
                self._serve(item)
                continue
            writes = [item, *merged]
            outcome: list[str | None] = []
            self._serve(
                {
                    "values": {
                        name: value for write in writes for name, value in write["values"].items()
                    },
                    "done": [outcome.append],
                    "reset": False,
                    "jobs": [],
                    "tick": False,
                },
                record=False,
            )
            if outcome != [None]:
                for write in writes:
                    self._serve(write)
                continue
            # The outcome is recorded as a single write's cycle records it:
            # after the puts, and a record that cannot be written is logged.
            for done in (*(done for write in writes for done in write["done"]), self._record_pass):
                try:
                    done(None)
                except Exception as exc:
                    LOG.error("Error signalling put-completion: %s", exc)

    def _queued_writes(
        self, item: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """The queued plain writes ``item``'s pass takes, and the item taken off after them.

        The queue cannot be looked into, so the item that ends the merge is
        taken off it and returned for the caller to serve next; ``None`` when
        the queue ran empty first. An ``item`` that is not a plain write takes
        nothing.
        """
        merged: list[dict[str, Any]] = []
        if not _is_plain_write(item):
            return merged, None
        held = set(item["values"])
        while True:
            try:
                queued = self.queue.get_nowait()
            except Empty:
                return merged, None
            if not _is_plain_write(queued) or not held.isdisjoint(queued["values"]):
                return merged, queued
            held.update(queued["values"])
            merged.append(queued)

    def _serve(self, item: dict[str, Any], *, record: bool = True) -> None:
        """Note the input values this pass writes, then run it and record its outcome.

        ``record`` false leaves the outcome to the caller.
        """
        self._values = item["values"]
        self._set_landed = False
        self._pass_started = False
        item["done"].append(partial(self._forget_refused, tuple(item["values"])))
        if record:
            item["done"].append(self._record_pass)
        super()._run_cycle(item)

    def _set_cached_state(self, state: dict[str, Any]) -> None:
        """Note that this cycle runs a publishing pass, then cache ``state``."""
        self._pass_started = True
        super()._set_cached_state(state)

    def _record_pass(self, error: str | None) -> None:
        """Record a publishing pass's outcome; a cycle that ran no pass records nothing."""
        if not self._pass_started:
            return
        if self._passes_run == 0:
            self._first_pass_error = error
        self._passes_run += 1
        self._write_health(error)

    def _write_health(self, error: str | None) -> None:
        """Record ``error`` as the latest pass outcome and rewrite the health file.

        A health file that cannot be written is logged in one line and the
        pass goes on: the record is still held for ``status``, and the run
        loop, which every pass shares, pays no more for it.
        """
        self._last_ok = error is None
        document = self._surface.record_pass(error)
        if self._health_file is None:
            return
        try:
            write_document(self._health_file, document)
        except OSError as exc:
            LOG.error("Health record not written: %s", exc)

    def _cycle_snapshot_names(self, written: Collection[str], reset: bool) -> list[str]:
        """Snapshot only what a pass writes; the whole settable state for one that resets.

        The composite is put back by restoring the written setpoints, so a
        failed pass needs no more than their previous values, and a pass that
        writes nothing needs none.
        """
        if reset:
            names: list[str] = super()._cycle_snapshot_names(written, reset)
            return names
        variables = self.model.supported_variables
        return [name for name in written if name in variables and not variables[name].read_only]

    def _forget_refused(self, names: Collection[str], error: str | None) -> None:
        """Drop a refused write's channels from the record of what was posted.

        The put's completion alarms a refused channel, and echoes the request
        on it when unconfirmed writes are echoed, without a post; a channel
        with no record is posted by the next tick, which restates it.
        """
        if error is not None:
            for name in names:
                self._served.pop(name, None)

    def _cycle_output_names(self) -> list[str]:
        """The roster read after ``model.set``, narrowed for a write pass.

        A write pass leaves the periodic addresses out, and reads only the
        records its setpoints can change when every one of them is known. The input
        values are read again here, after the base class merged the batch, so
        a write merged behind a jobs-only item still makes a write pass.
        """
        self._set_landed = True
        self._written = frozenset(getattr(self, "_values", ()))
        self._write_pass = bool(self._written)
        roster: list[str] = super()._cycle_output_names()
        if not self._write_pass:
            return roster
        changed = readback(self._setting_records, self._written)
        return [
            name
            for name in roster
            if name not in self._periodic and (changed is None or name in changed)
        ]

    def _post_outputs(self, out_values: dict[str, Any], ts: float) -> None:
        """Post the values of a pass the base class ran: a write pass, start-up or a reset."""
        self._publish(out_values, ts, written=self._written if self._write_pass else None)

    def _publish(
        self,
        out_values: dict[str, Any],
        ts: float,
        *,
        written: frozenset[str] | None,
        periodic: bool = False,
    ) -> None:
        """Post a pass's values; a write pass posts only what a client does not hold yet.

        A write pass, one with ``written``, posts the written channels and
        those whose value or undefined condition changed since they were last
        posted, and a ``periodic`` slice posts the changed ones alone; any
        other pass posts every value but
        the ``fast`` and ``event`` ones, which it posts only when changed.
        Either way the names the composite emitted
        are drained here, read when the pass did not, posted, and forced as a
        Channel Access event, unless a read fault holds them; this pass
        published their step, so no timed pass posts it again. A name is
        recorded as posted only once the base class has published the pass,
        so a pass that fails before it publishes leaves the record as the
        wire is. On the ``passes`` clock the post carries the step clock's
        instant, taken here, once, before anything this pass does further can
        take up a change of the active set.
        """
        ts = self._stamp(ts)
        emitted = self._drain_emitted()
        missing = sorted(name for name in emitted if name not in out_values)
        if missing:
            out_values = {**out_values, **self.model.get(missing)}
            self._cycle_requested_names = (*self._cycle_requested_names, *missing)
        faulted = self._read_faulted()
        posting = out_values
        if periodic or written is not None or self._timed_names or emitted:
            udf_now = self._evaluate_severity(list(out_values))
            posting = untimed_outputs(
                out_values,
                self._served,
                self._timed_names,
                emitted - faulted,
                udf_now,
                self._udf,
                written=written,
                tick=periodic,
            )
        self._post_forced(posting, ts, forced_names((), emitted, faulted), emitted)
        self._note_deadline()

    def _post_forced(
        self,
        values: dict[str, Any],
        ts: float,
        forced: frozenset[str],
        emitted: frozenset[str] = frozenset(),
    ) -> None:
        """Post ``values``, forcing ``forced``; in slices when a timed pass could fall due.

        A view with no timed channel, and a post of one slice or less, posts
        whole. Otherwise the ``emitted`` names, one drain of the composite's
        emission and so one step, go first and all in the first slice however
        many there are, so no timed pass posts a later step between two of
        them; the other timed and forced names follow. Before each later slice
        a due timed pass runs; what it posted is left out of the rest, which
        holds the value read before it.
        """
        if not self._needs_timed or self._slicing or len(values) <= POST_SLICE:
            self._post_slice(values, ts, forced)
            return
        together = [name for name in values if name in emitted]
        first = together + [
            name
            for name in values
            if name not in emitted and (name in self._timed_names or name in forced)
        ]
        ahead = set(first)
        order = first + [name for name in values if name not in ahead]
        head = max(POST_SLICE, len(together))
        requested = self._cycle_requested_names
        superseded: set[str] = set()
        self._slicing = True
        try:
            for start in (0, *range(head, len(order), POST_SLICE)):
                if start:
                    superseded |= self._timed_between_slices()
                end = head if start == 0 else start + POST_SLICE
                part = {name: values[name] for name in order[start:end] if name not in superseded}
                self._cycle_requested_names = tuple(part)
                self._post_slice(part, ts, forced & part.keys())
        finally:
            self._slicing = False
            self._cycle_requested_names = requested

    def _post_slice(self, values: dict[str, Any], ts: float, forced: frozenset[str]) -> None:
        """Post ``values`` through the base class, forcing ``forced``; record them as served.

        Unreachable addresses are left out; those that are reachable again are
        served again first and posted, forced, with their current value.
        """
        restarted = self._follow_stopped()
        if restarted:
            current = self.model.get(sorted(restarted))
            values = {**values, **current}
            forced = forced | restarted
            self._cycle_requested_names = (*self._cycle_requested_names, *restarted)
        if self._stopped:
            values = {name: value for name, value in values.items() if name not in self._stopped}
            forced = forced - self._stopped
        self._forced = forced
        try:
            Runner._post_outputs(self, values, ts)
        finally:
            self._forced = frozenset()
        self._served.update(values)

    def _stamp(self, ts: float) -> float:
        """The time stamp a post read at ``ts`` carries: the step clock's instant on ``passes``."""
        return self._step_clock.stamp(ts)

    def _tick_step_clock(self) -> None:
        """Count one tick of the step, after any change of the active set is taken up.

        A change of the active set starts the count at zero. The model takes it
        up at its next call, which may be this pass's own read, after the tick,
        or an earlier pass's, before it; the clock has its model take it up
        before it counts, which puts the restart before the tick in every
        case, so the first periodic pass after it always reads the count one.
        """
        self._step_clock.tick()

    def _count_writes(self, count: int) -> None:
        """Count ``count`` client puts about to be served; post a new step's readings first.

        Only a step clock that counts writes counts them. When the step
        changes, every served name is read at the new step and those a client
        does not hold yet are posted, before the puts' pass runs and so before
        they complete; the pass itself is run as any write pass is. A read
        that fails is recorded as a failed pass and the puts are served all
        the same.
        """
        if not count or not self._step_clock.wrote(count):
            return
        try:
            roster = Runner._cycle_output_names(self)
            self._cycle_requested_names = tuple(roster)
            values = self.model.get(roster) if roster else {}
            self._publish(values, time.time(), written=None, periodic=True)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            LOG.exception("Pass of a new step failed: (%s)", error)
            self._write_health(error)

    def _timed_between_slices(self) -> frozenset[str]:
        """Run a timed pass if one is due; the names it posted, else none."""
        now = time.monotonic()
        fast_due = now - self._fast_posted_at >= self._fast_interval_s
        if not fast_due and (self._deadline is None or self._deadline > now):
            return frozenset()
        requested = self._cycle_requested_names
        try:
            posted = self._run_timed(fast_due)
        finally:
            self._cycle_requested_names = requested
        if fast_due:
            self._fast_sliced_at = self._fast_posted_at
        return posted

    def _read_stopped(self) -> frozenset[str]:
        """The served addresses an active scenario makes ``unreachable``; none for a model without."""
        stopped = getattr(self.model, "stopped", None)
        if not callable(stopped):
            return frozenset()
        names: frozenset[str] = frozenset(stopped())
        return names.intersection(self.model.supported_variables)

    def _follow_stopped(self) -> frozenset[str]:
        """Withhold the newly unreachable addresses, serve the reachable ones again; the latter.

        The Channel Access swap runs first, and the unreachable set is taken only
        once it has: a swap that raises leaves the runner on the old set, so
        the next pass makes the whole change again.

        Raises:
            RuntimeError: The Channel Access server's thread did not run the
                swap in time; the swap will not run late.
        """
        stopped = self._read_stopped()
        if stopped == self._stopped:
            return frozenset()
        newly, restarted = stopped - self._stopped, self._stopped - stopped
        if self.ca_server is not None:
            prefix = self.config.get("prefix", "")
            self._on_ca_thread(partial(self._swap_ca_records, prefix, newly, restarted))
        self._stopped = stopped
        for name in sorted(newly):
            pv = self.pvs.get(name)
            if pv is not None:
                pv.close()
        for name in sorted(restarted):
            pv = self.pvs.get(name)
            if pv is not None:
                pv.open(self._generate_value(name, self.model.get(name)))
        self._served = {
            name: value for name, value in self._served.items() if name not in restarted
        }
        LOG.info(
            "Unreachable addresses withheld: %d (%d served again)", len(stopped), len(restarted)
        )
        return restarted

    def _swap_ca_records(
        self, prefix: str, dropped: frozenset[str], rebuilt: frozenset[str]
    ) -> None:
        """Drop the ``dropped`` names' CA records, detaching their clients; rebuild ``rebuilt``.

        Runs on the CA server's thread. A dropped record's attached channels
        are disconnected by the server library as the record is destroyed,
        and a search for its name finds nothing: the server answers a search
        from ``manager.pvf``, which no longer holds it. Each step is
        idempotent, so a swap made again after a failed pass ends the same.
        """
        from pcaspy.driver import SimplePV, manager

        for name in sorted(dropped):
            if name not in self.ca_pvs:
                continue
            record = manager.pvf.pop(f"{prefix}{self.ca_pvs[name]}", None)
            if record is None:
                continue
            manager.pvs[record.info.port].pop(record.info.reason, None)
            self._ca_dropped[name] = record.info
            del record
        for name in sorted(rebuilt):
            info = self._ca_dropped.pop(name, None)
            if info is None:
                continue
            record = SimplePV(f"{prefix}{self.ca_pvs[name]}", info)
            manager.pvf[record.name] = record
            manager.pvs[info.port][info.reason] = record

    def _on_ca_thread(self, job: Callable[[], None]) -> None:
        """Run ``job`` on the CA server's thread and wait for it; raise what it raised.

        Raises:
            RuntimeError: The job did not start within ``_CA_JOB_TIMEOUT_S``;
                it is cancelled, so it never runs late.
        """
        done = threading.Event()
        gate = threading.Lock()
        outcome: dict[str, Any] = {"cancelled": False, "error": None}

        def run() -> None:
            with gate:
                if outcome["cancelled"]:
                    return
                try:
                    job()
                except BaseException as exc:
                    outcome["error"] = exc
                finally:
                    done.set()

        self._ca_jobs.put(run)
        if not done.wait(_CA_JOB_TIMEOUT_S):
            # Taken while a started job runs, so after it either the job is
            # done or it has not started and never will.
            with gate:
                if not done.is_set():
                    outcome["cancelled"] = True
                    raise RuntimeError(
                        "The Channel Access server did not run a record swap in time"
                    )
        if outcome["error"] is not None:
            raise outcome["error"]

    def _run_pcaspy(self) -> None:
        """Run the CA server, and between its processing calls the jobs queued for its thread.

        Each call processes for :data:`_CA_PROCESS_S`, which bounds how long a
        completed put waits for its acknowledgement.
        """
        while True:
            self.ca_server.process(_CA_PROCESS_S)
            while True:
                try:
                    job = self._ca_jobs.get_nowait()
                except queue.Empty:
                    break
                try:
                    job()
                except Exception:  # a job reports its own failure to its waiter
                    LOG.exception("A Channel Access record swap failed")

    def _ca_forced_names(self) -> Collection[str]:
        """The names this post forces a Channel Access event for: set per post, else none."""
        return self._forced

    def _drain_emitted(self) -> frozenset[str]:
        """The names the composite emitted since it was last asked; none for a model without."""
        emitted = getattr(self.model, "emitted", None)
        return frozenset(emitted()) if callable(emitted) else frozenset()

    def _read_faulted(self) -> frozenset[str]:
        """The served names a ``frozen`` or ``disconnected`` read fault holds now.

        The composite keeps its active channel faults by address; a fault
        with a ``read`` changes the reading. A model without them has none.
        """
        faulted = getattr(self.model, "faulted", None) or {}
        return frozenset(
            address for address, fault in faulted.items() if getattr(fault, "read", None)
        )

    def _note_deadline(self) -> None:
        """Take the composite's next deadline on the run loop; wake the scheduler if it moved.

        The composite gives it on its own clock, the wall clock; it is kept on
        the monotonic clock the passes are scheduled on, as far ahead of now
        as the composite has it.
        """
        if not self._needs_timed:
            return
        next_deadline = getattr(self.model, "next_deadline", None)
        deadline = next_deadline() if callable(next_deadline) else None
        if deadline == self._deadline_at:
            return
        self._deadline_at = deadline
        if deadline is None:
            self._deadline = None
        else:
            model_now = getattr(self.model, "now", None)
            wall = model_now() if callable(model_now) else time.time()
            self._deadline = time.monotonic() + (deadline - wall)
        self._rearm.set()

    def _start_periodic(self) -> bool:
        """Queue the first slice of a periodic pass; false while one is queued or under way.

        The scheduler is told the pass started before the slice is queued, so
        the pass's end, which the run loop may reach before this returns,
        always comes after its start.
        """
        with self._tick_lock:
            passes = self._passes
            if passes.periodic_running:
                return False
            passes.periodic_started()
            self._periodic_idle.clear()
        try:
            self._enqueue({}, jobs=[self._periodic_slice])
        except BaseException:
            # The slice never reached the queue, so no slice will end the pass.
            with self._tick_lock:
                passes.periodic_ended(time.monotonic())
                self._periodic_idle.set()
            raise
        return True

    def _periodic_slice(self, roster: list[str] | None = None, start: int = 0) -> None:
        """One slice of a periodic pass, run on the run loop as a job.

        Reads :data:`POST_SLICE` names of ``roster`` from ``start`` and posts
        those a client does not hold yet; the first slice takes the roster,
        every served name. While names remain it queues the next slice, which
        runs after whatever was queued meanwhile; the last slice records the
        pass. Nothing is written, so nothing is cached or rolled back. Its own
        errors are caught here, since the run loop only logs a job's: a slice
        that fails ends the pass and records it as failed.
        """
        error: str | None = None
        try:
            if roster is None:
                self._tick_step_clock()
                roster = Runner._cycle_output_names(self)
            names = roster[start : start + POST_SLICE]
            self._cycle_requested_names = tuple(names)
            ts = time.time()
            self._publish(self.model.get(names) if names else {}, ts, written=None, periodic=True)
            if start + POST_SLICE < len(roster):
                self._enqueue({}, jobs=[partial(self._periodic_slice, roster, start + POST_SLICE)])
                return
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            LOG.exception("Periodic pass failed: (%s)", error)
        try:
            self._passes_run += 1
            self._write_health(error)
        finally:
            with self._tick_lock:
                self._passes.periodic_ended(time.monotonic())
                self._periodic_idle.set()
            # The pass thread counts the next tick from now.
            self._rearm.set()

    def _timed_pass(self, fast_due: bool = True) -> None:
        """One timed pass, run on the run loop as a job; frees the scheduler to queue the next.

        A pass queued for the fast period while a sliced post was serving it
        finds the ``fast`` names posted between slices less than half a period
        ago, and leaves them to the next period.
        """
        if fast_due and time.monotonic() - self._fast_sliced_at < self._fast_interval_s / 2:
            fast_due = False
        try:
            self._run_timed(fast_due)
        finally:
            with self._timed_lock:
                self._timed_pending = False
            self._rearm.set()

    def _run_timed(self, fast_due: bool) -> frozenset[str]:
        """Advance, read, post, record; the names posted.

        Reads the names the composite emitted and, when ``fast_due``, the
        ``fast`` names; a pass run for a deadline alone leaves the ``fast``
        names to the fast period, so their rate is the fast period's. It posts
        them
        through the base class, and forces a Channel Access event for each
        but those a read fault holds, which are posted only when changed. It
        caches no settable state, since it writes nothing. Its own errors are
        caught here, since the run loop only logs a job's; the outcome is
        recorded only when it differs from the last one recorded.
        """
        error: str | None = None
        posted: frozenset[str] = frozenset()
        try:
            self.model.advance()
            emitted = self._drain_emitted()
            fast = self._fast if fast_due else frozenset()
            names = sorted(timed_pass_names(fast, emitted))
            values = self.model.get(names) if names else {}
            faulted = self._read_faulted() & values.keys()
            if faulted:
                held = {name: values[name] for name in sorted(faulted)}
                udf_now = self._evaluate_severity(list(held))
                changed = changed_outputs(held, self._served, (), udf_now, self._udf)
                values = {
                    name: value
                    for name, value in values.items()
                    if name not in faulted or name in changed
                }
            self._cycle_requested_names = tuple(values)
            ts = self._stamp(time.time())
            self._post_forced(values, ts, forced_names(fast, emitted, faulted), emitted)
            posted = frozenset(values)
            if fast_due:
                self._fast_posted_at = time.monotonic()
            self._note_deadline()
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            LOG.exception("Timed pass failed: (%s)", error)
        if (error is None) != self._last_ok:
            self._write_health(error)
        return posted

    def _queue_timed_pass(self, fast_due: bool) -> bool:
        """Queue one timed pass, unless one is already waiting; whether it queued one."""
        with self._timed_lock:
            if self._timed_pending:
                return False
            self._timed_pending = True
        try:
            self._enqueue({}, jobs=[partial(self._timed_pass, fast_due)])
        except BaseException:
            with self._timed_lock:
                self._timed_pending = False
            raise
        return True

    def _queue_due_passes(self, now: float, passes: PassScheduler | None = None) -> float | None:
        """Queue the passes due at ``now``, a monotonic instant; the instant the next falls due.

        One round of the pass thread: a periodic pass unless one is queued or
        under way, and a timed pass unless one is waiting. The passes run on
        the run loop, in the order they were queued.

        Args:
            now: The instant, on the monotonic clock.
            passes: The scheduler the calling pass thread was started with, or
                ``None`` for the runner's own.

        Returns:
            The instant the next pass falls due, or ``None`` when ``passes`` is
            no longer the runner's scheduler: a restart replaced it, and the
            thread that holds it ends.
        """
        deadline = self._deadline
        with self._tick_lock:
            current = self._passes
            if passes is not None and passes is not current:
                return None
            due: Due = current.due(now, deadline)
        if due.periodic:
            self._start_periodic()
        if due.timed and self._queue_timed_pass(due.fast):
            with self._tick_lock:
                if self._passes is current:
                    current.timed_ran(now, fast=due.fast)
        with self._timed_lock:
            pending = self._timed_pending
        with self._tick_lock:
            return self._passes.wake(now, deadline, timed=not pending)

    def _queued_jobs(self, job: Callable[..., None]) -> bool:
        """Whether an item in the queue holds ``job``, bare or partly applied."""
        with self.queue.mutex:
            items = list(self.queue.queue)
        return any(
            getattr(queued, "func", queued) == job
            for item in items
            for queued in item.get("jobs", ())
        )

    def _start_ticker(self) -> None:
        """Start the pass thread, the one thread that queues every periodic and timed pass.

        The base class's ticker is not started: the
        :class:`~osprey_connectors.simulation.passes.PassScheduler` the
        in-process simulator drives says when each pass is due here too. A
        periodic pass is queued a tick after the last one ended, as a chain of
        slices; a timed pass, never more than one at a time, at the fast
        period and at the composite's deadline. A runner with no tick and no
        timed channel starts no thread. The stop event is held in the
        thread's closure, so a restart cannot leave an old thread waiting on
        an event nobody will set.
        """
        if self._tick_interval_s is None and not self._needs_timed:
            return
        scheduler, stop = self._scheduler, self._scheduler_stop
        if scheduler is not None and scheduler.is_alive():
            if stop is not None and not stop.is_set():
                return
            scheduler.join(timeout=self._ticker_join_timeout())
        # Started on the run loop's thread before it serves, so no job runs
        # now: a pass is pending only while its job is still queued. A run loop
        # left by an interrupt may have lost the item it had taken off.
        with self._timed_lock:
            self._timed_pending = self._queued_jobs(self._timed_pass)
        passes = PassScheduler(
            self._tick_interval_s,
            self._fast_interval_s,
            timed=self._needs_timed,
            now=time.monotonic(),
        )
        with self._tick_lock:
            if self._queued_jobs(self._periodic_slice):
                passes.periodic_started()
            else:
                self._periodic_idle.set()
            self._passes = passes
        stop = threading.Event()
        rearm = self._rearm

        def schedule() -> None:
            failing: str | None = None
            failed = repeats = 0
            logged_at = 0.0
            while True:
                rearm.clear()
                if stop.is_set():
                    return
                now = time.monotonic()
                try:
                    wake = self._queue_due_passes(now, passes)
                except Exception as exc:
                    # The one thread that queues every periodic and timed pass:
                    # a failed round is logged and the next one tried after the
                    # usual wait. A failure that recurs is logged once with its
                    # traceback, then counted.
                    error = f"{type(exc).__name__}: {exc}"
                    failed += 1
                    if error != failing:
                        failing, repeats, logged_at = error, 0, now
                        LOG.exception("Pass thread round failed: (%s); trying again", error)
                    else:
                        repeats += 1
                        if now - logged_at >= _REPEAT_LOG_S:
                            LOG.error(
                                "Pass thread round failed: (%s); %d more since last logged",
                                error,
                                repeats,
                            )
                            repeats, logged_at = 0, now
                    wake = now + _PASS_POLL_S
                else:
                    if wake is None:
                        return
                    if failed:
                        LOG.info("Pass thread rounds succeed again after %d failed", failed)
                        failing, failed, repeats = None, 0, 0
                rearm.wait(min(wake - now, _PASS_POLL_S))

        scheduler = threading.Thread(target=schedule, name=SCHEDULER_THREAD, daemon=True)
        self._scheduler_stop = stop
        self._scheduler = scheduler
        scheduler.start()

    def _stop_ticker(self) -> None:
        """Stop the pass thread, if there is one, and wait for it to end.

        The references are dropped only once the thread is dead; a thread
        still alive after the bounded join is logged and kept, so the next
        :meth:`_start_ticker` sees it stopping and joins it again.
        """
        scheduler, stop = self._scheduler, self._scheduler_stop
        if scheduler is None:
            return
        if stop is not None:
            stop.set()
        self._rearm.set()
        scheduler.join(timeout=self._ticker_join_timeout())
        if scheduler.is_alive():
            LOG.warning("pass thread did not stop within its join timeout")
            return
        self._scheduler = None
        self._scheduler_stop = None

    def _reset_to_cached_state(self) -> None:
        """Restore the cached state only when the pass failed after ``model.set`` succeeded.

        A model with ``restore`` takes it back without a client write.
        """
        if not self._set_landed:
            return
        restore = getattr(self.model, "restore", None)
        if callable(restore):
            restore(self._cached_state)
        else:
            super()._reset_to_cached_state()

    def _enqueue(
        self,
        values: dict[str, Any],
        done: Callable[[str | None], None] | None = None,
        reset: bool = False,
        **kwargs: Any,
    ) -> None:
        """Queue an item; a put the driver is handing on is closed in the record by its pass."""
        if self._put_recorder is not None:
            done = self._put_recorder.enqueue(values, done)
        cause = self._array_miscount(values)
        if cause is not None:
            # Refused here: the pass gives a PVAccess array its channel's shape
            # before the model sees it, and one that cannot take it ends the pass.
            LOG.warning("Put refused: %s", cause)
            if done is not None:
                done(cause)
            return
        super()._enqueue(values, done, reset, **kwargs)

    def _array_miscount(self, values: dict[str, Any]) -> str | None:
        """Why a PVAccess array among ``values`` cannot be held by its channel, if one cannot."""
        for name, item in values.items():
            value = item.get("value") if isinstance(item, dict) else item
            if not isinstance(value, Value):
                continue
            variable = self.model.supported_variables.get(name)
            shape = getattr(variable, "shape", None)
            if not isinstance(variable, NDVariable) or shape is None or len(shape) != 1:
                continue
            try:
                raw = value["value"]
            except (KeyError, TypeError):
                continue
            cause = miscount(raw, shape[0])
            if cause is not None:
                return f"{name}: {cause}"
        return None

    def _clamp_write(self, variable: Any, value: Any) -> Any:
        """A short put to a numeric array filled to its length, then the stock hook.

        Both wires call this where a put enters the server, before it is
        queued and before it is echoed, so the model and the client are given
        the one value. A PVAccess put is filled through its ``value`` field,
        in place. The stock hook clamps nothing here: ``clamp_writes`` is off,
        so an out-of-band value reaches the composite, which refuses it.
        """
        shape = getattr(variable, "shape", None)
        if isinstance(variable, NDVariable) and shape is not None and len(shape) == 1:
            if isinstance(value, Value):
                try:
                    raw = value["value"]
                except (KeyError, TypeError):
                    raw = None
                else:
                    whole = filled(raw, shape[0], variable.dtype)
                    if whole is not raw:
                        value["value"] = whole
            else:
                value = filled(value, shape[0], variable.dtype)
        return super()._clamp_write(variable, value)

    def _limit_alarm(self, name: str | None, value: Any) -> LimitAlarm | None:
        """The alarm ``value`` is in under ``name``'s alarm limits; ``None`` without limits."""
        if name is None:
            return None
        return cast("LimitAlarm | None", self.model.limit_alarm(name, value))

    def _pack_value(self, pv: str, value: Any | None, ts: float | None = None) -> Value:
        """The base class's value, in the alarm ``value`` is in under its channel's limits.

        A value in no limit alarm keeps the alarm its handler packed, and an
        undefined condition is stated over either by the base class. The
        message is written on every post of a channel with limits, so a value
        back inside them no longer names the limit it left.
        """
        packed = super()._pack_value(pv, value, ts)
        if pv in self._streams:
            self._number_post(pv, packed)
        alarm = self._limit_alarm(pv, value)
        if alarm is None:
            return packed
        severity, status, message = pva_alarm(alarm)
        packed["alarm"]["message"] = message
        if severity:
            packed["alarm"]["severity"] = severity
            packed["alarm"]["status"] = status
        return packed

    def _number_post(self, name: str, packed: Value) -> None:
        """Write the number of the post into the packed array of the stream ``name``.

        ``uniqueId`` is the stream's posts since the last reset, the number a
        channel that counts it reads, and ``dataTimeStamp`` the post's time.
        A model that counts no posts leaves both as the handler packed them.
        """
        stream_posts = getattr(self.model, "stream_posts", None)
        posts = stream_posts([name]).get(name) if callable(stream_posts) else None
        if posts is None:
            return
        stamp = packed["timeStamp"]
        try:
            packed["uniqueId"] = int(posts)
            packed["dataTimeStamp"]["secondsPastEpoch"] = stamp["secondsPastEpoch"]
            packed["dataTimeStamp"]["nanoseconds"] = stamp["nanoseconds"]
        except KeyError:
            # Not the array type: the handler packed a type without the fields.
            return

    def _ca_native_type(self, reason: str) -> dict[str, Any] | None:
        """The type and element count the Channel Access record ``reason`` is served with."""
        spec = self.pvdb.get(reason)
        if spec is None:
            return None
        return {"type": spec.get("type", "float"), "count": spec.get("count", 1)}

    def _ca_refusal_cause(self, reason: str, value: Any) -> str:
        """Why the driver's ``write`` refused ``(reason, value)``, for the put record.

        The driver returns ``False`` for three refusals and names none of
        them, so the cause is read here from what it tests, in its order.
        """
        name = self.pv_to_var.get(reason)
        if name is None:
            return UNKNOWN_NAME
        variable = self.model.supported_variables.get(name)
        if variable is not None and variable.read_only:
            return READ_ONLY
        spec = self.pvdb.get(reason, {})
        if spec.get("type") == "enum":
            try:
                inside = 0 <= value < len(spec.get("enums", ()))
            except TypeError:
                inside = False
            if not inside:
                return INDEX_OUT_OF_RANGE
        return REFUSED_BY_DRIVER

    def _add_pv(self, pv: str, var: Any, ro: bool, prefix: str, handler: Any) -> None:
        """Add ``var``'s PVs; a text channel is served in the form the view states.

        The base class serves every text variable on Channel Access as a char
        array of one fixed length. A string record or field is a CA
        ``DBF_STRING``, and a client that puts a string to a char array has
        its text read as a number. So a text channel the view states without
        ``shape`` is served as a ``DBF_STRING``, as is an IOC health text
        address, which stands in for a ``stringin`` record; one that states
        ``shape`` is long text, a char array of that length. A text variable
        the view has no channel for keeps the base class's form.

        On PVAccess the variable's channel is also provided under its value
        field name, as the same object, so both names are one channel there
        too; on Channel Access the name table answers it.
        """
        super()._add_pv(pv, var, ro, prefix, handler)
        provided = self.providers.get(f"{prefix}{pv}")
        if provided is not None and not pv.endswith(VALUE_FIELD):
            self.providers[f"{prefix}{pv}{VALUE_FIELD}"] = provided
        if not isinstance(var, StrVariable) or pv not in self.pvdb:
            return
        if var.name in self._server_health:
            self.pvdb[pv] = {"type": "string", "asyn": True}
            return
        try:
            shape = self._view.channel(var.name).shape
        except KeyError:
            return
        if shape is None:
            self.pvdb[pv] = {"type": "string", "asyn": True}
        else:
            self.pvdb[pv] = {**self.pvdb[pv], "count": shape[0]}

    def _create_model_info(self) -> None:
        """Serve the model RPC channel beside the base class's model info.

        The base class calls this only when PVAccess is served.
        """
        super()._create_model_info()
        channel = SharedPV(initial=REPLY_TYPE.wrap(""))
        channel.rpc(
            RpcFrontDoor(
                self._surface,
                enqueue=self._enqueue,
                driver=lambda: self.ca_driver,
                queue_depth=self.queue.qsize,
            )
        )
        self.providers[f"{self.config['prefix']}{RPC_PV}"] = channel


def _is_plain_write(item: dict[str, Any]) -> bool:
    """Whether a queue item carries values and nothing else: no reset, no job, no tick."""
    return bool(item["values"]) and not (item.get("reset") or item.get("jobs") or item.get("tick"))


__all__ = ["ModelRunner"]
