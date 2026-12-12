"""The bridge's half of the document plane: a 0MQ proxy feeding the live-row buffer.

No plan runs inside this process. The RunEngine lives in the
``queueserver`` container (``qserver_startup.py``), which subscribes a
``bluesky.callbacks.zmq`` ``Publisher`` to it; this module runs the other end —
it binds the socket that Publisher connects to and forwards every document
arriving there to a ``RemoteDispatcher``, which turns the republished stream
back into rows in the existing ``live_rows`` buffer. That is how
``GET /runs/{id}/data`` keeps serving live data for a plan the bridge is not
executing.

**The forwarder is the binding element.** The bridge binds both sockets and the
worker connects to the in-side, which is what makes key authentication
possible in the first place: the queueserver container is necessarily
dual-homed (it needs the accelerator network for Channel Access and Tiled), so
network placement alone protects nothing. A CurveZMQ *server* socket on the
in-side, authenticating against a pinned directory of accepted client public
keys, is the only thing standing between this socket and a rogue container
injecting forged run documents. Consequently, a configured-but-unauthenticatable document plane
does NOT fall back to an unencrypted socket — it does not come up at all, and
the bridge degrades to "no live rows" (Tiled still serves completed runs).

**Buffers are keyed by OSPREY's run id, not the RunEngine's uid.** The run uid
is chosen inside the worker; the bridge never sees it before the fact and
cannot map it back to the queue item an operator enqueued. The enqueue path
threads OSPREY's own run id through queueserver item metadata
(``queue_backend.RUN_ID_META_KEY``), queueserver merges that metadata into the
run's start document, and :class:`RunDocumentRouter` reads it back out there.
A start document without it (someone drove the worker directly) falls back to
the run uid, so such a run is still recorded — just under the only identity it
has. The same metadata path carries the plan stamp
(``queue_backend.PLAN_META_KEY``), read out here and handed to the recorder so
a run's rows stay self-describing for a reader holding only its id. Because a
run id can be reused — re-running an interrupted item keeps it — a start
document also invalidates any settled figure cached under that id
(``figure_cache.evict``), which is what lets the figure route trust its cache
without re-reading the source to check.

**Progress is computed here, not in the worker.** ``rows_seen`` comes from the
live buffer's true event count; the denominator is the point count the run
declares in its own metadata, read off its start document as that document
lands. A run that declares nothing has no denominator: the progress record
reports ``rows_seen`` with a ``None`` fraction — an honest "still going, total
unknown" rather than a fabricated one.

Nothing is inferred from the parameters an item was enqueued with, so an item
that is queued but has not started yet has no denominator at all. That gap is
the deliberate price of the contract: inferring a count from parameter shapes
meant deciding what a plan *does* from what its fields are *called*, which is
right until a plan names a field the way the rules did not expect and the
operator watches a confidently wrong progress bar. The run is the only party
that knows its own extent, so the run declares it and this plane reports what
was declared.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from . import figure_cache, live_rows
from .live_rows import LiveRowRecorder
from .queue_backend import PLAN_META_KEY, RUN_ID_META_KEY

logger = logging.getLogger("osprey.services.bluesky_bridge.document_plane")

ZMQ_PUBLISH_ADDR_ENV = "BLUESKY_ZMQ_PUBLISH_ADDR"
"""Bind spec for the proxy's in-side — the socket the queueserver's
``Publisher`` connects to. The worker reads a variable of the same name holding
the *connect* form of the same socket (``tcp://bluesky-bridge:5567`` there,
``tcp://*:5567`` here). Absent means no document plane at all: the bridge
serves completed runs from Tiled and has no live rows."""

ZMQ_SUBSCRIBE_ADDR_ENV = "BLUESKY_ZMQ_SUBSCRIBE_ADDR"
"""Bind spec for the proxy's out-side, which this process's own
``RemoteDispatcher`` connects to. Defaults to a loopback address with a
kernel-assigned port — nothing outside this container subscribes."""

ZMQ_CURVE_SECRET_KEY_ENV = "BLUESKY_ZMQ_CURVE_SECRET_KEY"  # noqa: S105 -- names an environment variable, holds no secret
"""Path to the proxy's own CURVE secret certificate — the server half of the
worker's ``BLUESKY_ZMQ_CURVE_SERVER_PUBLIC_KEY``. Required whenever the
document plane is configured at all."""

ZMQ_CURVE_CLIENT_PUBLIC_KEYS_ENV = "BLUESKY_ZMQ_CURVE_CLIENT_PUBLIC_KEYS"
"""Path to a directory of accepted client public certificates. Required
whenever the document plane is configured: pinning this folder is what
distinguishes "the worker may publish" from ``CURVE_ALLOW_ANY``, which
authenticates the transport but pins no identity."""

DEFAULT_SUBSCRIBE_ADDRESS = "tcp://127.0.0.1"
"""Loopback with a kernel-assigned port — the out-side default when
``BLUESKY_ZMQ_SUBSCRIBE_ADDR`` is unset."""

# How long `start()` waits for the dispatcher's polling task to exist before
# giving up on a clean handle to it. The task is created on the dispatcher's
# own loop in its own thread; without it there is nothing to cancel at stop.
_DISPATCHER_START_TIMEOUT = 10.0
_DISPATCHER_POLL_INTERVAL = 0.02

# Thread-join budget at shutdown. Both threads exit as soon as their socket is
# closed or their task cancelled; the bound only matters if 0MQ wedges, where
# leaking a daemon thread beats hanging the bridge's shutdown.
_STOP_JOIN_TIMEOUT = 5.0

# Runs tracked for document routing at once (descriptor->run maps and their
# recorders). A run is dropped as soon as its stop document lands, so this cap
# only bites on runs that never stop — a crashed worker, say — where the
# oldest is evicted rather than growing the map without limit.
_MAX_TRACKED_RUNS = 50

# Declared point counts retained at once. Higher than the tracked-run cap
# because a run is dropped from routing the moment it stops, while its progress
# stays readable for as long as it is visible in queue history.
_MAX_EXPECTED_POINTS = 200

_expected_lock = Lock()
_expected_points: OrderedDict[str, int] = OrderedDict()
# When each run's first row arrived, in the worker's own clock (the event
# document's ``time``). Retained on the same terms as the point counts.
_first_rows: OrderedDict[str, float] = OrderedDict()


# --------------------------------------------------------------------- progress


def record_expected_points(run_id: str, expected: int | None) -> None:
    """Remember how many events *run_id* declared it will produce.

    ``None`` clears any previous entry rather than storing a placeholder, so
    "unknown" and "known to be N" stay distinguishable — and so a run starting
    under a reused run id never inherits its predecessor's total.
    """
    with _expected_lock:
        if expected is None:
            _expected_points.pop(run_id, None)
            return
        _expected_points[run_id] = expected
        _expected_points.move_to_end(run_id)
        while len(_expected_points) > _MAX_EXPECTED_POINTS:
            _expected_points.popitem(last=False)


def get_expected_points(run_id: str) -> int | None:
    """The point count *run_id* declared, if it declared one."""
    with _expected_lock:
        return _expected_points.get(run_id)


def record_first_row(run_id: str, moment: float | None) -> None:
    """Remember when *run_id*'s first row arrived; ``None`` forgets it.

    Only the first call with a time counts, so later rows never move it.
    """
    with _expected_lock:
        if moment is None:
            _first_rows.pop(run_id, None)
            return
        if run_id in _first_rows:
            return
        _first_rows[run_id] = moment
        while len(_first_rows) > _MAX_EXPECTED_POINTS:
            _first_rows.popitem(last=False)


def first_row_at(run_id: str) -> float | None:
    """When *run_id*'s first row arrived, in epoch seconds of the worker's clock.

    ``None`` until the run has produced a row, and for a run this bridge did not
    see start. Set-up a plan does before its first point (a write grant, a
    survey of its channels) happens before this moment, so a rate measured
    from it counts only the time the points themselves take.
    """
    with _expected_lock:
        return _first_rows.get(run_id)


def progress(run_id: str) -> dict[str, Any] | None:
    """Progress for *run_id*, or ``None`` if nothing is known about it.

    Returns:
        ``{"rows_seen": int, "expected_points": int | None, "fraction": float |
        None, "complete": bool}``. ``fraction`` is clamped to 1.0 — a run that
        emits more events than it declared reads as finished, never as 140%
        done — and is ``None`` whenever no count was declared, which includes
        every item that has not started yet. ``complete`` is driven solely by
        the run's stop document, so a run that reached its declared count but
        never stopped is honestly still incomplete.
    """
    buffer = live_rows.get(run_id)
    expected = get_expected_points(run_id)
    if buffer is None and expected is None:
        return None

    rows_seen = int(buffer.total_seen) if buffer is not None else 0
    complete = bool(buffer is not None and not buffer.partial)
    fraction: float | None = None
    if expected:
        fraction = min(1.0, rows_seen / expected)
    return {
        "rows_seen": rows_seen,
        "expected_points": expected,
        "fraction": fraction,
        "complete": complete,
    }


def _clear() -> None:
    """Drop every recorded point count (test isolation only)."""
    with _expected_lock:
        _expected_points.clear()
        _first_rows.clear()


# ----------------------------------------------------------------- doc routing


class RunDocumentRouter:
    """Fan one interleaved document stream out to per-run live-row recorders.

    ``LiveRowRecorder`` is single-run by construction (it latches one buffer
    key from the start document it sees). A remote stream carries every run the
    worker executes, so this router owns the multiplexing: it opens a recorder
    per start document, keyed by the OSPREY run id in that document's metadata,
    and routes later documents to it by following the document graph
    (``event.descriptor`` -> descriptor, ``descriptor.run_start`` -> start) —
    not by assuming documents arrive one run at a time.

    Never raises: this runs on the dispatcher's event loop, where an escaping
    exception would kill the polling task and silently end live rows for every
    subsequent run.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        # run uid -> recorder for that run
        self._recorders: OrderedDict[str, LiveRowRecorder] = OrderedDict()
        # run uid -> the key its rows are recorded under (the OSPREY run id)
        self._keys: dict[str, str] = {}
        # descriptor uid -> owning run uid
        self._descriptors: dict[str, str] = {}

    def __call__(self, name: str, doc: dict[str, Any]) -> None:
        try:
            if name == "start":
                self._on_start(doc)
            elif name == "descriptor":
                self._on_descriptor(doc)
            elif name == "event":
                run_uid = self._run_of_event(doc)
                self._forward(run_uid, name, doc)
                self._note_first_row(run_uid, doc)
            elif name == "stop":
                self._on_stop(doc)
        except Exception:
            logger.warning("document router failed on %r document", name, exc_info=True)

    def _on_start(self, doc: dict[str, Any]) -> None:
        run_uid = doc.get("uid")
        if not run_uid:
            return
        run_id = doc.get(RUN_ID_META_KEY)
        key = run_id if isinstance(run_id, str) and run_id else run_uid
        if key == run_uid:
            logger.info(
                "run %s carries no %s — recording live rows under its run uid",
                run_uid,
                RUN_ID_META_KEY,
            )

        # The run's own declaration is the only progress denominator there is.
        # Recorded unconditionally — including as "none declared", which clears
        # any earlier total — because a run id can be reused, and the previous
        # occupant's extent says nothing about this one's.
        declared = doc.get("num_points")
        if not (isinstance(declared, int) and not isinstance(declared, bool) and declared > 0):
            # A flag is not a count (`bool` is an `int` subclass), and neither
            # is a non-positive one.
            declared = None
        record_expected_points(key, declared)
        # Likewise the first-row time: a reused id starts its rate clock afresh.
        record_first_row(key, None)

        # Which plan produced the run travels with its rows: a reader holding
        # only a run id cannot otherwise tell what the columns mean. Read here,
        # beside the run id and for the same reason — the stamp is a document
        # detail, and keeping the extraction in this plane leaves `live_rows`
        # testable with synthetic documents.
        recorder = LiveRowRecorder(key=key, plan=doc.get(PLAN_META_KEY))
        with self._lock:
            self._recorders[run_uid] = recorder
            self._recorders.move_to_end(run_uid)
            self._keys[run_uid] = key
            while len(self._recorders) > _MAX_TRACKED_RUNS:
                evicted, _ = self._recorders.popitem(last=False)
                self._keys.pop(evicted, None)
                self._forget_descriptors(evicted)
        recorder("start", doc)
        # The rows under `key` are now this run's, so any settled figure cached
        # for that id was built from the previous occupant's rows — an operator
        # re-running an interrupted item reuses the OSPREY run id. Evicting here
        # is what keeps the figure route from validating its cache at read time,
        # which would cost the very Tiled search the cache exists to avoid. It
        # runs AFTER `recorder("start", ...)` returns, so `live_rows`' lock is
        # released before the cache's is taken (the two are never nested, in
        # either order) and so the buffer is already the new run's by the time
        # the generation bump admits figures computed from it.
        figure_cache.evict(key)

    def _on_descriptor(self, doc: dict[str, Any]) -> None:
        descriptor_uid = doc.get("uid")
        run_uid = doc.get("run_start")
        if not descriptor_uid or not run_uid:
            return
        with self._lock:
            if run_uid in self._recorders:
                self._descriptors[descriptor_uid] = run_uid
        # The descriptor is where a run declares its columns' units; the
        # recorder keeps them beside the rows.
        self._forward(run_uid, "descriptor", doc)

    def _on_stop(self, doc: dict[str, Any]) -> None:
        run_uid = doc.get("run_start")
        if not run_uid:
            return
        self._forward(run_uid, "stop", doc)
        # The run is over: its recorder and descriptor map have no further use.
        # The rows themselves stay in `live_rows`, which owns their retention.
        with self._lock:
            self._recorders.pop(run_uid, None)
            self._keys.pop(run_uid, None)
            self._forget_descriptors(run_uid)

    def _run_of_event(self, doc: dict[str, Any]) -> str | None:
        descriptor_uid = doc.get("descriptor")
        if not descriptor_uid:
            return None
        with self._lock:
            return self._descriptors.get(descriptor_uid)

    def _note_first_row(self, run_uid: str | None, doc: dict[str, Any]) -> None:
        """Record the event's time as its run's first row, if it is the first."""
        moment = doc.get("time")
        if not run_uid or isinstance(moment, bool) or not isinstance(moment, int | float):
            return
        with self._lock:
            key = self._keys.get(run_uid)
        if key is not None:
            record_first_row(key, float(moment))

    def _forward(self, run_uid: str | None, name: str, doc: dict[str, Any]) -> None:
        if not run_uid:
            return
        with self._lock:
            recorder = self._recorders.get(run_uid)
        if recorder is not None:
            recorder(name, doc)

    def _forget_descriptors(self, run_uid: str) -> None:
        """Drop every descriptor mapping owned by *run_uid* (caller holds the lock)."""
        for descriptor_uid in [uid for uid, owner in self._descriptors.items() if owner == run_uid]:
            del self._descriptors[descriptor_uid]


# ------------------------------------------------------------------ the plane


class DocumentPlaneError(RuntimeError):
    """The document plane is configured but cannot be brought up safely."""


def _bind(socket: Any, address: str) -> str:
    """Bind *socket* to *address*; return the address it actually got.

    An address naming no port asks the kernel for one, and the number has to
    come back out: it is what the dispatcher connects to and what an operator
    reads in the log line.
    """
    normalized = address if "://" in address else f"tcp://{address}"
    if normalized.startswith("tcp://") and ":" not in normalized[len("tcp://") :]:
        return f"{normalized}:{socket.bind_to_random_port(normalized)}"
    return str(socket.bind(normalized).addr)


@dataclass(frozen=True)
class DocumentPlaneConfig:
    """Where the proxy binds and which keys authenticate its in-side.

    Attributes:
        publish_address: Bind spec for the in-side (documents arrive here).
        subscribe_address: Bind spec for the out-side (this process subscribes).
        server_secret_key: The proxy's own CURVE secret certificate.
        client_public_keys: Directory of accepted client public certificates.
            Required, not optional: pyzmq's alternative is ``CURVE_ALLOW_ANY``,
            which accepts any well-formed keypair and would let a rogue
            container on the shared network publish forged run documents. The
            pinned directory IS the authentication.
    """

    publish_address: str
    subscribe_address: str
    server_secret_key: Path
    client_public_keys: Path

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DocumentPlaneConfig | None:
        """Read the document-plane configuration, or ``None`` if unconfigured.

        Args:
            env: Environment mapping to read; defaults to ``os.environ``.

        Returns:
            The configuration, or ``None`` when
            :data:`ZMQ_PUBLISH_ADDR_ENV` is unset (no document plane deployed).

        Raises:
            DocumentPlaneError: The plane is configured but either CURVE
                path — the proxy's secret certificate or the accepted-client
                directory — is unset or unreadable. Binding anyway would put a
                document socket a dual-homed container can reach behind either
                no authentication at all or ``CURVE_ALLOW_ANY``, so this is
                refused rather than degraded.
        """
        env = os.environ if env is None else env
        publish_address = (env.get(ZMQ_PUBLISH_ADDR_ENV) or "").strip()
        if not publish_address:
            return None

        secret_key = (env.get(ZMQ_CURVE_SECRET_KEY_ENV) or "").strip()
        if not secret_key:
            raise DocumentPlaneError(
                f"{ZMQ_PUBLISH_ADDR_ENV} is set but {ZMQ_CURVE_SECRET_KEY_ENV} is not — "
                "refusing to bind an unauthenticated document socket"
            )
        secret_path = Path(secret_key)
        if not secret_path.is_file():
            raise DocumentPlaneError(
                f"{ZMQ_CURVE_SECRET_KEY_ENV} points at {secret_key!r}, which is not a "
                "readable file — refusing to bind an unauthenticated document socket"
            )

        client_keys = (env.get(ZMQ_CURVE_CLIENT_PUBLIC_KEYS_ENV) or "").strip()
        if not client_keys:
            raise DocumentPlaneError(
                f"{ZMQ_PUBLISH_ADDR_ENV} is set but {ZMQ_CURVE_CLIENT_PUBLIC_KEYS_ENV} is "
                "not — refusing to accept any client key that happens to be well-formed"
            )
        client_path = Path(client_keys)
        if not client_path.is_dir():
            raise DocumentPlaneError(
                f"{ZMQ_CURVE_CLIENT_PUBLIC_KEYS_ENV} points at {client_keys!r}, which is "
                "not a directory — refusing to fall back to accepting any client key"
            )

        return cls(
            publish_address=publish_address,
            subscribe_address=(env.get(ZMQ_SUBSCRIBE_ADDR_ENV) or "").strip()
            or DEFAULT_SUBSCRIBE_ADDRESS,
            server_secret_key=secret_path,
            client_public_keys=client_path,
        )


class DocumentPlane:
    """A running 0MQ forwarder plus the dispatcher that drains it into ``live_rows``.

    Both halves block (the forwarder pumps documents from the in-side socket to
    the out-side one, ``RemoteDispatcher.start`` runs its own event loop), so
    each gets a daemon thread and the bridge's async lifespan only ever calls
    :meth:`start` and :meth:`stop`.

    The forwarder thread owns everything it opens: the 0MQ context, both
    sockets, the CURVE authenticator and a control socket are created there,
    and closed there when the forwarder returns. libzmq sockets belong to the
    thread that made them, so this is the only arrangement in which shutdown is
    defined — :meth:`stop` sends a command and waits rather than reaching in.

    Args:
        config: Where to bind and which keys to accept.
        sink: Document callback fed by the dispatcher. Defaults to a fresh
            :class:`RunDocumentRouter`; tests pass their own to observe the
            raw stream.
    """

    def __init__(
        self,
        config: DocumentPlaneConfig,
        *,
        sink: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self._config = config
        self._sink = sink if sink is not None else RunDocumentRouter()
        self._context: Any = None
        self._dispatcher: Any = None
        self._proxy_thread: threading.Thread | None = None
        self._dispatcher_thread: threading.Thread | None = None
        self._bound = threading.Event()
        self._forwarder_stopped = threading.Event()
        self._publish_address: str | None = None
        self._subscribe_address: str | None = None
        self._startup_error: BaseException | None = None
        # One control endpoint per plane: a process can hold several, and an
        # ``inproc`` name is unique only within its own context.
        self._control_address = f"inproc://osprey-doc-plane-control-{uuid4().hex}"

    @property
    def config(self) -> DocumentPlaneConfig:
        """The configuration this plane was built from."""
        return self._config

    @property
    def publish_address(self) -> str | None:
        """The in-side address actually bound, once started."""
        return self._publish_address

    @property
    def subscribe_address(self) -> str | None:
        """The out-side address actually bound, once started."""
        return self._subscribe_address

    def start(self) -> DocumentPlane:
        """Bind the forwarder and start draining it. Returns ``self``.

        Raises:
            DocumentPlaneError: Already started, or the sockets could not be
                bound — a taken port arrives here rather than on the forwarder
                thread, where nobody could see it.
        """
        if self._proxy_thread is not None:
            raise DocumentPlaneError("this document plane has already been started")

        from bluesky.callbacks.zmq import RemoteDispatcher

        self._bound.clear()
        self._forwarder_stopped.clear()
        self._startup_error = None
        self._publish_address = None
        self._subscribe_address = None

        self._proxy_thread = threading.Thread(
            target=self._run_proxy, name="osprey-doc-plane-proxy", daemon=True
        )
        self._proxy_thread.start()

        if not self._bound.wait(timeout=_DISPATCHER_START_TIMEOUT):
            raise DocumentPlaneError(
                f"the document plane's sockets were not bound within "
                f"{_DISPATCHER_START_TIMEOUT:.0f}s"
            )
        subscribe_address = self._subscribe_address
        if self._startup_error is not None or subscribe_address is None:
            raise DocumentPlaneError(
                f"could not bind the document plane on {self._config.publish_address}"
            ) from self._startup_error

        self._dispatcher = RemoteDispatcher(subscribe_address)
        self._dispatcher.subscribe(self._sink)
        self._dispatcher_thread = threading.Thread(
            target=self._run_dispatcher, name="osprey-doc-plane-dispatcher", daemon=True
        )
        self._dispatcher_thread.start()
        self._await_dispatcher_task()

        logger.info(
            "document plane up: forwarder in=%s out=%s, accepting client keys pinned in %s",
            self.publish_address,
            self.subscribe_address,
            self._config.client_public_keys,
        )
        return self

    def stop(self) -> None:
        """Tear both halves down. Safe to call on a plane that never started.

        The forwarder is *told* to stop: one word on its control socket makes
        it return, and the thread that opened its sockets and started its
        authenticator is the thread that closes and stops them. The only socket
        this method touches is the one it opens itself to carry that word.

        ``RemoteDispatcher`` has no stop hook that works from another thread
        either — its ``stop`` must run on its own loop — so its polling task is
        cancelled on that loop, which makes ``start()`` return and run the
        dispatcher's own ``stop()``.
        """
        dispatcher, self._dispatcher = self._dispatcher, None
        context, self._context = self._context, None
        dispatcher_thread, self._dispatcher_thread = self._dispatcher_thread, None
        proxy_thread, self._proxy_thread = self._proxy_thread, None

        if dispatcher is not None:
            task = dispatcher._task
            if task is not None:
                try:
                    dispatcher.loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    # Loop already closed — the dispatcher is on its way out.
                    logger.debug("document-plane dispatcher loop was already closed")
        if dispatcher_thread is not None:
            dispatcher_thread.join(timeout=_STOP_JOIN_TIMEOUT)

        if context is not None:
            self._signal_forwarder(context)
        if proxy_thread is not None:
            proxy_thread.join(timeout=_STOP_JOIN_TIMEOUT)
            if proxy_thread.is_alive():
                logger.warning(
                    "document-plane forwarder did not stop within %.0fs",
                    _STOP_JOIN_TIMEOUT,
                )

        logger.info("document plane stopped")

    def _signal_forwarder(self, context: Any) -> None:
        """Ask the forwarder to return, over a socket owned by this thread.

        The socket stays open until the forwarder reports itself back: an
        ``inproc`` message whose sender closes before the peer has read it is
        dropped, so closing straight after the send would leave the forwarder
        blocked and the command spent.
        """
        import zmq

        try:
            control = context.socket(zmq.PAIR)
        except Exception:
            # The context is already gone: the forwarder has stopped on its own.
            logger.debug("document-plane forwarder was already gone", exc_info=True)
            return
        try:
            control.setsockopt(zmq.LINGER, 0)
            control.connect(self._control_address)
            control.send(b"TERMINATE")
            self._forwarder_stopped.wait(timeout=_STOP_JOIN_TIMEOUT)
        except Exception:
            logger.debug("document-plane forwarder could not be signalled", exc_info=True)
        finally:
            control.close()

    def _run_proxy(self) -> None:
        """Own the forwarder end to end: bind, forward, and close it all down.

        Everything opened here is closed here. A libzmq socket may only be used
        by the thread that created it, and a context may not be terminated
        while the CURVE authenticator sharing it still runs — so the sockets,
        the authenticator and the context all live and die on this thread, and
        :meth:`stop` only sends it a message.
        """
        import zmq
        import zmq.auth
        from zmq.auth.thread import ThreadAuthenticator

        context = zmq.Context()
        auth: Any = None
        sockets: list[Any] = []
        try:
            try:
                auth = ThreadAuthenticator(context)
                auth.start()
                # The pinned directory IS the authentication: the plane admits
                # a key, never an address, so no address allowlist is set.
                auth.configure_curve(domain="*", location=self._config.client_public_keys)

                server_public, server_secret = zmq.auth.load_certificate(
                    self._config.server_secret_key
                )
                if server_secret is None:
                    raise DocumentPlaneError(
                        f"{self._config.server_secret_key} holds no secret key — "
                        "refusing to bind an unauthenticated document socket"
                    )

                frontend = context.socket(zmq.SUB)
                sockets.append(frontend)
                frontend.setsockopt(zmq.CURVE_PUBLICKEY, server_public)
                frontend.setsockopt(zmq.CURVE_SECRETKEY, server_secret)
                frontend.setsockopt(zmq.CURVE_SERVER, True)
                frontend.setsockopt_string(zmq.SUBSCRIBE, "")
                self._publish_address = _bind(frontend, self._config.publish_address)

                backend = context.socket(zmq.PUB)
                sockets.append(backend)
                self._subscribe_address = _bind(backend, self._config.subscribe_address)

                control = context.socket(zmq.PAIR)
                sockets.append(control)
                control.bind(self._control_address)

                self._context = context
            except BaseException as exc:
                # `start()` is waiting on the event and reports this; raising
                # it on this thread would only reach the thread excepthook.
                self._startup_error = exc
                raise
            finally:
                self._bound.set()

            zmq.proxy_steerable(frontend, backend, None, control)
        except Exception:
            # Both a bind that failed (reported through `start()`) and a
            # forwarder that ended some other way land here, and both leave a
            # dead document plane — which degrades telemetry and nothing else.
            logger.debug("document-plane forwarder exited", exc_info=True)
        finally:
            # Reported before anything is closed: a stopping thread holds
            # its control socket open until it hears this, and the context
            # cannot be terminated while that socket lives.
            self._forwarder_stopped.set()
            for socket in reversed(sockets):
                try:
                    socket.close(linger=0)
                except Exception:
                    logger.debug("document-plane socket close failed", exc_info=True)
            if auth is not None:
                try:
                    auth.stop()
                except Exception:
                    logger.debug("document-plane authenticator stop failed", exc_info=True)
            context.term()

    def _run_dispatcher(self) -> None:
        """Drain the proxy's out-side until :meth:`stop` cancels the poll task."""
        try:
            self._dispatcher.start()
        except (Exception, asyncio.CancelledError):
            # `CancelledError` is a BaseException, and cancelling the poll task
            # is exactly how `stop()` ends this thread — letting it escape
            # would print a traceback on every clean shutdown.
            logger.debug("document-plane dispatcher exited", exc_info=True)

    def _await_dispatcher_task(self) -> None:
        """Block until the dispatcher's poll task exists, so :meth:`stop` can cancel it."""
        dispatcher = self._dispatcher
        deadline = time.monotonic() + _DISPATCHER_START_TIMEOUT
        while time.monotonic() < deadline:
            if dispatcher is not None and dispatcher._task is not None:
                return
            time.sleep(_DISPATCHER_POLL_INTERVAL)
        logger.warning(
            "document-plane dispatcher did not start polling within %.0fs; "
            "live rows may be unavailable",
            _DISPATCHER_START_TIMEOUT,
        )


# ------------------------------------------------------- process-wide singleton

_plane: DocumentPlane | None = None


def start_from_env(env: Mapping[str, str] | None = None) -> DocumentPlane | None:
    """Start the process's document plane from the environment, if one is configured.

    The bridge lifespan's whole interaction with this module. Configuration
    errors propagate (see :meth:`DocumentPlaneConfig.from_env` — an
    unauthenticated socket is never an acceptable fallback), but a failure to
    actually bind or start is logged and swallowed: live rows are telemetry,
    and a taken port must not take the operator's whole bridge down with it.

    Returns:
        The running plane, or ``None`` when unconfigured or when startup failed.
    """
    global _plane

    if _plane is not None:
        return _plane

    config = DocumentPlaneConfig.from_env(env)
    if config is None:
        logger.info(
            "%s is unset — no document plane; live rows are unavailable and run data "
            "comes from Tiled",
            ZMQ_PUBLISH_ADDR_ENV,
        )
        return None

    plane = DocumentPlane(config)
    try:
        plane.start()
    except Exception:
        logger.error(
            "could not start the document plane on %s; the bridge will serve run data "
            "without live rows",
            config.publish_address,
            exc_info=True,
        )
        plane.stop()
        return None

    _plane = plane
    return _plane


def shutdown() -> None:
    """Stop the process's document plane, if one is running. Idempotent."""
    global _plane

    plane, _plane = _plane, None
    if plane is not None:
        plane.stop()
