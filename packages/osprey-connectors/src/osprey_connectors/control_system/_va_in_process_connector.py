"""The simulator, served in this process: the built facility's simulator, with no network.

The connector serves exactly the channel and status addresses of the simulator view
``osprey build`` writes at ``data/simulator/`` beside the rendered config,
through the composite (:class:`~osprey_connectors.simulation.composite.Composite`):
the texture and one physics child per served model whose engine is not
``texture``. An address outside the view is refused with
``<address> is not a channel of this facility``.

* A read carries the composite's value, motion included; a ``bool`` or
  ``enum`` channel reads as its option index, a waveform as an array of its
  shape. A channel of a failed model reads with alarm severity 3 (``UDF``).
* A confirming read carries the held value, without motion.
* Metadata comes from the channel's record in ``variables.json``: its
  description, and the unit of its variable.
* A write to a channel that is not a writable setpoint is refused before
  anything is put; a write the composite refuses is refused with the
  composite's text.
* One tick task runs at ``simulation.tick_s``; after every tick and every
  write a subscription fires for its channel when the held value changed or
  the channel moves under the active scenarios.

**Evolution.** The composite is built without evolution: a time-driven model
serves its start values and a write starts nothing. The ``evolve`` setting,
``true``, builds it to evolve instead (see
:class:`~osprey_connectors.simulation.composite.Composite`): a write is a
client write, every read and write advances the models to the clock, and the
tick also wakes at the composite's next deadline, advances it and fires the
subscriptions of the channels a model emitted, a repeated value included. What
the models reached this way lives in this connector's composite alone. No
other connector sees it, and the journal does not carry it: a connector that
replays the journal starts its models again from their start state and puts
the journalled values back without a client write, so a replayed request
starts no model again; a command's responses alone run on, from the instant
its entry was journalled at.

**Session writes.** Only a write journals, single or in a batch: after
the limits validator and a successful put it appends ``[seq, address, value,
t_s]``, ``t_s`` the instant the composite wrote it at
(:meth:`~osprey_connectors.simulation.composite.Composite.write`), to
``<simulation state dir>/in_process/writes.json``, a document
``{active_set_sha256, state_stamp, seq, writes}`` updated under ``flock`` on
``writes.json.lock`` and replaced atomically; an entry ``[seq, address,
value]`` reads as a write with no time. Every operation reads the active
scenario set first, then the journal: when ``seq`` moved, the composite is
reset and the journal replayed in ``seq`` order
(:meth:`~osprey_connectors.simulation.composite.Composite.replay`), each
command's responses timed from its entry's ``t_s``, provided every entry is a setpoint
of the view, writable, inside its band, and was written under the current
active set and since its last apply or reset (``state_stamp``, the
``active_scenarios`` file's inode, modification time and size the composite
took the write under); otherwise nothing from it is applied, one line
``writes journal rejected: <address>: <reason>`` is logged, a
``journal-rejected`` record is appended to every physics model's log, and the
journal is emptied, so the writes that follow are journalled afresh. A reset, an
apply (of the same set too) and ``osprey sim reset`` empty the journal: each
puts the simulator into its start state, without any client write. The journal is this connector's alone:
no hardware path reads it.

``lume`` and the simulation package are imported when used, never at module import.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import inspect
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypeAlias, TypedDict, TypeGuard

from typing_extensions import override

from osprey_connectors._contract_types import ContractAny
from osprey_connectors.config import get_facility_timezone
from osprey_connectors.control_system._base import (
    ChannelMetadata,
    ChannelValue,
    ChannelWriteResult,
    ControlSystemConnector,
    WriteOutcome,
    _verdict_refusal,
    values_match,
)
from osprey_connectors.errors import (
    NOT_A_CHANNEL,
    ChannelNotFoundError,
    ChannelUnreachableError,
    ConnectorUnavailableError,
    RefusalReason,
)
from osprey_connectors.logger import get_logger
from osprey_connectors.safety_file import atomic_replace
from osprey_connectors.simulation import LABELLED_TYPES
from osprey_connectors.simulation.view import (
    SETPOINT,
    VARIABLES_FILE,
    VIEW_RELPATH,
    NoSimulatorView,
    SimulatorView,
    ViewSchemaError,
)

if TYPE_CHECKING:
    from osprey_connectors.control_system._limits_validator import CurrentValueReader
    from osprey_connectors.simulation.composite import Composite
    from osprey_connectors.simulation.records import AlarmLimitsRecord, ChannelRecord

logger = get_logger("va_in_process_connector")

__all__ = [
    "EVOLVE_SETTING",
    "JOURNAL_DIR",
    "JOURNAL_FILE",
    "JOURNAL_NOT_UPDATED",
    "JOURNAL_REJECTED",
    "JOURNAL_REJECTED_EVENT",
    "NO_VIEW_MESSAGE",
    "SIMULATOR_VIEW_SETTING",
    "VAInProcessConnector",
    "active_set_sha256",
    "simulation_state_dir",
    "simulator_view_dir",
]

#: The ``connect()`` setting naming the simulator view directory to serve.
SIMULATOR_VIEW_SETTING = "simulator_view"

#: The ``connect()`` setting that builds the composite to evolve; absent is ``False``.
EVOLVE_SETTING = "evolve"

#: The shortest wait between two looks at an evolving composite, in seconds: a
#: deadline already past is met on the next look, never in a busy loop.
_MIN_TICK_S = 0.01

#: Why the in-process simulator refuses to connect without a built simulator view.
NO_VIEW_MESSAGE = "the in-process simulator needs a built simulator view: run osprey build"

#: Why a write to a channel that is not a writable setpoint is refused.
NOT_WRITABLE = "not a writable setpoint"

#: The alarm a read of a failed model's channel carries.
UDF_SEVERITY = 3
UDF_STATUS = "UDF"

_RENDERED_CONFIG = "config.yml"

#: The session-writes journal, under the simulation state directory.
JOURNAL_DIR = "in_process"
JOURNAL_FILE = "writes.json"
_JOURNAL_LOCK = f"{JOURNAL_FILE}.lock"

#: The folder the journal lived in before the venue was spelled ``in_process``.
#: It is never read; a connector that finds it says so once per process. The
#: state directory is outside the deployment repository, so `osprey upgrade`
#: does not reach it.
_RETIRED_JOURNAL_DIR = "inprocess"
_retired_journals_named: set[Path] = set()


def _band(
    limits: AlarmLimitsRecord | None, band: Literal["warning", "alarm"]
) -> tuple[float | None, float | None]:
    """One band of a seed's ``alarm_limits`` as ``(low, high)``; a side not stated is ``None``."""
    sides = None if limits is None else limits.get(band)
    return (None, None) if sides is None else (sides[0], sides[1])


def _name_a_retired_journal(state_dir: Path) -> None:
    """Log once that a journal under the retired folder is not read."""
    folder = state_dir / _RETIRED_JOURNAL_DIR
    if folder in _retired_journals_named or not folder.is_dir():
        return
    _retired_journals_named.add(folder)
    logger.warning(
        f"{folder} is not read: session writes journalled there before the upgrade "
        f"are not carried over; the journal is now {state_dir / JOURNAL_DIR}"
    )


#: The line a journal that is not replayed logs, before ``<address>: <reason>``.
JOURNAL_REJECTED = "writes journal rejected"

#: The event a journal that is not replayed appends to every physics model's log.
JOURNAL_REJECTED_EVENT = "journal-rejected"

#: The line a write the journal could not record logs, before the error.
JOURNAL_NOT_UPDATED = "writes journal not updated"

#: Why an operation on a connector that is not connected is refused: the one
#: case where the in-process simulator's connector itself is gone.
NOT_CONNECTED = "the in-process simulator is not connected"


def _loaded_config_path() -> str | None:
    """The config this process's unqualified lookups read, loading it when none is."""
    from osprey_connectors.config import default_config_path, get_config_builder

    path = default_config_path()
    if path is not None:
        return path
    try:
        get_config_builder()
    except (FileNotFoundError, IsADirectoryError, KeyError, RuntimeError, ValueError):
        return None
    return default_config_path()


def simulator_view_dir(setting: str | Path | None = None) -> SimulatorView:
    """The simulator view the in-process simulator serves, opened.

    Args:
        setting: The view directory a ``connect()`` call names; ``None`` reads
            ``data/simulator/`` beside the config this process loaded.

    Returns:
        The view.

    Raises:
        RuntimeError: There is no view there, the message being
            :data:`NO_VIEW_MESSAGE`; or the view is from an older build, the
            message saying to rebuild.
    """
    if setting:
        path = Path(setting).expanduser()
    else:
        config_path = _loaded_config_path()
        if config_path is None:
            raise RuntimeError(NO_VIEW_MESSAGE)
        path = Path(config_path).parent / VIEW_RELPATH
    try:
        return SimulatorView.open(path)
    except NoSimulatorView:
        raise RuntimeError(NO_VIEW_MESSAGE) from None
    except ViewSchemaError as error:
        raise RuntimeError(str(error)) from None


def _rendered_config(view: Path) -> tuple[Path, Mapping[str, object]]:
    """The rendered config beside a view, and its contents; empty when there is none."""
    from osprey_connectors.config import load_project_config

    path = view.parent.parent / _RENDERED_CONFIG
    if not path.is_file():
        return path, {}
    try:
        return path, load_project_config(path)
    except Exception as exc:
        logger.warning(f"cannot read {path} beside the simulator view: {exc}")
        return path, {}


def simulation_state_dir(view: Path) -> Path:
    """The simulation state directory of the render a view belongs to.

    The directory holding the ``active_scenarios`` file, resolved from the
    rendered config beside the view as every simulation reader resolves it.
    """
    from osprey_connectors.workspace import repo_root_for_config, resolve_simulation_state_dir

    config_path, config = _rendered_config(view)
    root = Path(str(config.get("project_root") or repo_root_for_config(config_path)))
    return resolve_simulation_state_dir(config, root)


def active_set_sha256(active: Sequence[str]) -> str:
    """The digest a journal records for the active scenario set it was written under."""
    return hashlib.sha256("\n".join(active).encode("utf-8")).hexdigest()


#: Read back only by the in-process connector that wrote it, in the same process.
_JOURNAL_FILE_MODE = 0o600


class _JournalDocument(TypedDict):
    """A session-writes journal: what :func:`_is_journal` admits."""

    active_set_sha256: NotRequired[object]
    state_stamp: NotRequired[object]
    seq: int
    writes: list[object]


#: One journalled write, ``[seq, address, value, t_s]``; ``t_s`` is ``None``
#: for an entry written without its time.
_JournalEntry: TypeAlias = tuple[int, str, object, float | None]


class _Journal:
    """The session-writes journal: read whole, replaced atomically under its lock."""

    def __init__(self, state_dir: Path) -> None:
        self.path = state_dir / JOURNAL_DIR / JOURNAL_FILE
        self._lock = self.path.with_name(_JOURNAL_LOCK)

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock, "a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def read(self) -> tuple[object, str]:
        """The parsed document and its text; ``(None, "")`` when there is none."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None, ""
        try:
            return json.loads(text), text
        except ValueError:
            return None, text

    def stamp(self) -> tuple[int, int, int] | None:
        """The file's (inode, mtime_ns, size), ``None`` when there is none."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def write(self, document: Mapping[str, object]) -> None:
        atomic_replace(
            self.path,
            json.dumps(document, sort_keys=True).encode("utf-8"),
            mode=_JOURNAL_FILE_MODE,
            sync="best_effort",
        )


def _seq(document: object) -> int | None:
    """A journal document's ``seq``, or ``None`` when it is not a journal."""
    if not isinstance(document, dict) or not isinstance(document.get("writes"), list):
        return None
    seq = document.get("seq")
    return seq if isinstance(seq, int) and not isinstance(seq, bool) else None


def _is_journal(document: object) -> TypeGuard[_JournalDocument]:
    """Whether ``document`` is a journal: :func:`_seq` finds its ``seq``."""
    return _seq(document) is not None


def _journal_entry(entry: object) -> _JournalEntry | None:
    """One journalled ``[seq, address, value]`` or ``[seq, address, value, t_s]`` write.

    ``None`` when it is malformed: ``t_s``, when present, is a finite number of
    epoch seconds.
    """
    if not isinstance(entry, list) or len(entry) not in (3, 4):
        return None
    seq_no, address, value, *rest = entry
    if not isinstance(seq_no, int) or isinstance(seq_no, bool) or not isinstance(address, str):
        return None
    if not rest:
        return seq_no, address, value, None
    t_s = rest[0]
    if not isinstance(t_s, int | float) or isinstance(t_s, bool) or not math.isfinite(t_s):
        return None
    return seq_no, address, value, float(t_s)


def _mark(document: object, text: str) -> int | str:
    """What one look at the journal saw: its ``seq``, else its text, ``0`` when empty."""
    seq = _seq(document)
    return (text or 0) if seq is None else seq


@dataclass
class _Subscription:
    """One subscription: its channel, its callbacks, and whether it was last told connected."""

    address: str
    callback: Callable[[ChannelValue], object]
    on_connection: Callable[[bool], None] | None
    connected: bool


def _tell_connection(
    address: str, on_connection: Callable[[bool], None] | None, connected: bool
) -> None:
    """Tell a subscription's ``on_connection`` its channel's state; a raise is logged."""
    if on_connection is None:
        return
    try:
        on_connection(connected)
    except Exception as exc:
        logger.warning(f"In-process connection callback for {address} raised: {exc}")


async def _deliver(
    address: str, callback: Callable[[ChannelValue], object], reading: ChannelValue
) -> None:
    """Hand a subscription's callback one reading, awaiting it; a raise is logged."""
    try:
        result = callback(reading)
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        logger.warning(f"In-process subscription callback for {address} raised: {exc}")


class VAInProcessConnector(ControlSystemConnector):
    """Serve the built facility's simulator view in process.

    Example:
        >>> connector = VAInProcessConnector()
        >>> await connector.connect({"response_delay_ms": 10})
        >>> value = await connector.read_channel("SR:DIAG:BPM:01:POSITION:X")
    """

    def __init__(self) -> None:
        self._connected = False
        self._composite: Composite | None = None
        self._records: dict[str, ChannelRecord] = {}
        self._served: frozenset[str] = frozenset()
        self._subscriptions: dict[str, _Subscription] = {}
        self._last_held: dict[str, object] = {}
        self._tick_task: asyncio.Task[None] | None = None
        self._tick_s = 1.0
        self._evolve = False
        self._channels: frozenset[str] = frozenset()
        self._journal: _Journal | None = None
        self._active_sha: str | None = None
        self._journal_mark: int | str | None = None
        # The stamp of the journal _journal_mark was read from; None when no read gave the mark.
        self._journal_seen: tuple[int, int, int] | None = None
        self._state_file: Path | None = None
        # The composite's state stamp, as the journal records it.
        self._state_mark: list[int] | None = None
        self._holds_writes = False

    @override
    async def connect(self, config: dict[str, ContractAny]) -> None:
        """Build the composite of the simulator view and start the tick.

        The composite is built in a worker thread: building it imports the
        model stack and instantiates every engine, and the event loop that
        awaits this call may be serving other requests meanwhile.

        Args:
            config: Connector settings:
                - response_delay_ms: Simulated response delay (default: 10)
                - simulator_view: The view directory to serve; absent serves
                  ``data/simulator/`` beside the loaded config.
                - evolve: ``True`` builds the composite to evolve, so its
                  time-driven models run in this connector (default: ``False``)

        Raises:
            RuntimeError: There is no built simulator view, or it is from an
                older build.
            ValueError: ``simulation.tick_s`` in the rendered config is not a
                number greater than zero, or ``evolve`` is not a boolean.
        """
        from osprey_connectors.simulation import resolve_tick_s

        delay_ms: float = config.get("response_delay_ms", 10)
        self._response_delay = delay_ms / 1000.0
        evolve = config.get(EVOLVE_SETTING, False)
        if not isinstance(evolve, bool):
            raise ValueError(f"{EVOLVE_SETTING} is {evolve!r}; use true or false")
        self._evolve = evolve

        from osprey_connectors.control_system._limits_validator import LimitsValidator

        self._limits_validator = LimitsValidator.from_config(connector_type=self._connector_type)
        if self._limits_validator:
            logger.debug("In-process simulator: limits validator initialized")

        view = simulator_view_dir(config.get(SIMULATOR_VIEW_SETTING))
        _config_path, rendered = _rendered_config(view.path)
        self._tick_s = resolve_tick_s(rendered)
        state_dir = simulation_state_dir(view.path)
        try:
            self._records = {
                str(entry["address"]): entry for entry in view.document(VARIABLES_FILE)["channels"]
            }
            self._channels = frozenset(view.channels())
            self._served = (
                self._channels
                | frozenset(view.status_addresses().values())
                | {
                    address
                    for signals in view.server_health_by_model().values()
                    for address in signals.values()
                }
            )

            def build() -> Composite:
                from osprey_connectors.simulation.composite import Composite

                return Composite(
                    view, state_dir=state_dir, instance="in_process", evolve=self._evolve
                )

            self._composite = await asyncio.to_thread(build)
        except ViewSchemaError as error:
            raise RuntimeError(str(error)) from None
        self._journal = _Journal(state_dir)
        _name_a_retired_journal(state_dir)
        from osprey_connectors.simulation.state import ACTIVE_SCENARIOS_FILENAME

        self._state_file = state_dir / ACTIVE_SCENARIOS_FILENAME
        self._state_mark = None
        self._active_sha = None
        self._journal_mark = None
        self._journal_seen = None
        self._holds_writes = False
        self._sync()
        self._connected = True
        self._tick_task = asyncio.create_task(self._tick())
        logger.debug(f"In-process simulator serving {view.path}")

    @override
    async def disconnect(self) -> None:
        """Stop the tick and drop the composite."""
        if self._tick_task is not None:
            self._tick_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._tick_task
            self._tick_task = None
        self._subscriptions.clear()
        self._last_held.clear()
        self._composite = None
        self._records = {}
        self._served = frozenset()
        self._channels = frozenset()
        self._connected = False
        logger.debug("In-process simulator disconnected")

    # -- the journal -----------------------------------------------------------

    def _sync(self) -> None:
        """Read the active set, then the journal; replay the journal when it moved."""
        if self._composite is None or self._journal is None:
            return
        # The composite looks at the state file, then says which set and which
        # file it built from: the journal is read and written under that.
        self._composite.active  # noqa: B018 - the look at the state file
        sha, state_mark = self._composite_epoch()
        if sha != self._active_sha or state_mark != self._state_mark:
            first = self._active_sha is None
            self._active_sha = sha
            self._state_mark = state_mark
            # Any rewrite of the state file -- a new set, the same set applied
            # again, a reset -- rebuilt the composite at its start state, so
            # the writes it held are gone. The first connector to see the
            # rewrite empties the journal; one that sees it later replays what
            # was written since. A connector's first look empties a journal
            # left from before the last rewrite of the same set.
            self._holds_writes = False
            self._journal_mark = None
            self._journal_seen = None
            if (not first or self._earlier_journal()) and self._truncate(unless_current=True):
                return
        stamp = self._journal.stamp()
        # Every write replaces the journal file, so an unchanged stamp is an
        # unchanged journal.
        if stamp is not None and self._journal_mark is not None and stamp == self._journal_seen:
            return
        document, text = self._journal.read()
        mark = _mark(document, text)
        self._journal_seen = stamp
        if mark == self._journal_mark:
            return
        self._journal_mark = mark
        self._replay(document if _is_journal(document) else None, text)

    def _composite_epoch(self) -> tuple[str, list[int] | None]:
        """The active set's hash and state stamp of what the composite built, as it last looked."""
        assert self._composite is not None
        active, signature = self._composite._state_epoch()
        return active_set_sha256(active), None if signature is None else list(signature)

    def _epoch(self) -> dict[str, object]:
        """What a journal records of the state it was written under."""
        return {"active_set_sha256": self._active_sha, "state_stamp": self._state_mark}

    def _current(self, document: object) -> TypeGuard[_JournalDocument]:
        """Whether ``document`` is a journal written since the last rewrite of the state."""
        return (
            _is_journal(document)
            and document.get("active_set_sha256") == self._active_sha
            and document.get("state_stamp") == self._state_mark
        )

    def _earlier_journal(self) -> bool:
        """Whether the journal was written under this set before the state was last rewritten."""
        assert self._journal is not None
        document, _text = self._journal.read()
        return (
            _is_journal(document)
            and document.get("active_set_sha256") == self._active_sha
            and not self._current(document)
        )

    def _replay(self, document: _JournalDocument | None, text: str) -> None:
        """Reset the composite and replay the journal in order, when it is well formed.

        The values are put back, not written: a journalled write was a client
        write once, in the connector that took it, and is none here.
        """
        assert self._composite is not None
        if self._holds_writes:
            self._composite._restart()
            self._holds_writes = False
        if document is None:
            if text:
                self._reject(JOURNAL_FILE, "not a journal")
            return
        writes = document["writes"]
        if not writes:
            return
        rejection = self._rejection(document)
        if rejection is not None:
            self._reject(*rejection)
            return
        # Every entry is well formed: _rejection found none that is not.
        entries = [entry for entry in map(_journal_entry, writes) if entry is not None]
        try:
            self._composite.replay(
                [
                    (address, value, t_s)
                    for _seq_no, address, value, t_s in sorted(entries, key=lambda entry: entry[0])
                ]
            )
        except Exception as exc:
            self._composite._restart()
            self._reject(getattr(exc, "address", None) or JOURNAL_FILE, str(exc))
            return
        self._holds_writes = True

    def _reject(self, address: str, reason: str) -> None:
        """Log a journal that is not replayed, in the process log and every physics
        model's, then empty it unless another connector moved it since."""
        logger.warning(f"{JOURNAL_REJECTED}: {address}: {reason}")
        if self._composite is not None:
            self._composite.log_event(JOURNAL_REJECTED_EVENT, address=address, reason=reason)
        self._truncate(unless_moved=True)

    def _rejection(self, document: _JournalDocument) -> tuple[str, str] | None:
        """The first address and reason that keep a journal from being replayed."""
        entries: list[_JournalEntry] = []
        for entry in document["writes"]:
            parsed = _journal_entry(entry)
            if parsed is None:
                return JOURNAL_FILE, f"malformed entry {entry!r}"
            entries.append(parsed)
        if document.get("active_set_sha256") != self._active_sha:
            return entries[0][1], "written under another active scenario set"
        if document.get("state_stamp") != self._state_mark:
            return entries[0][1], "written before the last apply or reset"
        for _seq_no, address, value, _t_s in entries:
            record = self._records.get(address)
            if record is None or address not in self._channels:
                return address, NOT_A_CHANNEL
            if record.get("role") != SETPOINT:
                return address, "not a setpoint"
            if record.get("writable") is not True:
                return address, NOT_WRITABLE
            # Read from the view's JSON, not trusted to its record type: a null
            # side is unbounded, as the simulator's texture reads the band.
            band: Sequence[float | None] | None = record.get("value_range")
            if band:
                if isinstance(value, bool | str) or value is None:
                    low, high = band
                    return address, f"{value!r} is outside [{low}, {high}]"
                from osprey_connectors.simulation.composite import _band_refusal

                reason = _band_refusal(value, band)
                if reason is not None:
                    return address, reason
        return None

    def _append(self, entries: Sequence[tuple[str, object, float]]) -> None:
        """Append the writes the composite took, each ``(address, value, t_s)`` with the
        instant it was taken at, in order, under the journal's lock: one replacement of
        the file however many writes there are."""
        assert self._journal is not None
        # The composite looks at the state file as it takes a write: one that
        # landed on models rebuilt since this connector's last look is
        # journalled under the state it landed on, never under the earlier one.
        sha, state_mark = self._composite_epoch()
        moved = (sha, state_mark) != (self._active_sha, self._state_mark)
        if moved:
            self._active_sha, self._state_mark = sha, state_mark
        with self._journal.locked():
            document, _text = self._journal.read()
            seq = _seq(document)
            synced = not moved and (
                seq == self._journal_mark or (seq is None and self._journal_mark == 0)
            )
            writes: list[object] = []
            if self._current(document):
                writes = list(document["writes"])
            seq = seq or 0
            for address, value, t_s in entries:
                seq += 1
                writes.append([seq, address, value, t_s])
            self._journal.write({**self._epoch(), "seq": seq, "writes": writes})
        self._holds_writes = True
        # A journal another process moved since the last look is replayed on
        # the next operation, these writes with it.
        self._journal_mark = seq if synced else None
        self._journal_seen = None

    def _truncate(self, *, unless_current: bool = False, unless_moved: bool = False) -> bool:
        """Empty the journal under its lock, recording the current active set and state;
        with ``unless_current`` a journal already written under both is kept, with
        ``unless_moved`` a journal that changed since the last look is kept.
        Returns whether the journal was emptied."""
        assert self._journal is not None
        with self._journal.locked():
            document, text = self._journal.read()
            if unless_current and self._current(document):
                return False
            if unless_moved and _mark(document, text) != self._journal_mark:
                return False
            seq = (_seq(document) or 0) + 1
            self._journal.write({**self._epoch(), "seq": seq, "writes": []})
        self._journal_mark = seq
        self._journal_seen = None
        return True

    async def reset(self) -> None:
        """Return the simulator to its start state and empty the journal.

        The reset ``osprey sim reset`` makes
        (:func:`~osprey_connectors.simulation.state.signal_reset`): every
        simulator reading the same ``active_scenarios`` file rebuilds each
        model at the active set, this connector at once. With no ``active_scenarios`` file, or one this process
        cannot touch, the composite is reset here alone and the others replay
        the emptied journal.

        Raises:
            ConnectorUnavailableError: The connector is not connected.
        """
        if self._composite is None:
            raise ConnectorUnavailableError(NOT_CONNECTED)
        self._sync()
        if self._signal_reset():
            self._sync()
            return
        self._composite.reset()
        self._holds_writes = False
        self._truncate()

    def _signal_reset(self) -> bool:
        """Move the ``active_scenarios`` file's time on; whether it was moved."""
        from osprey_connectors.simulation.state import signal_reset

        if self._state_file is None:
            return False
        try:
            signal_reset(self._state_file)
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning(f"In-process reset of this connector only: {exc}")
            return False
        return True

    # -- the view ------------------------------------------------------------

    def _require(self, address: str) -> Composite:
        """The composite, once ``address`` is one it serves.

        Raises:
            ChannelNotFoundError: ``address`` is not a channel of the facility.
            ConnectorUnavailableError: The connector is not connected.
        """
        if self._composite is None:
            raise ConnectorUnavailableError(NOT_CONNECTED)
        if address not in self._served:
            raise ChannelNotFoundError(address)
        return self._composite

    def _answering(self, address: str) -> Composite:
        """The composite, once ``address`` is served and an active scenario leaves it reachable.

        Raises:
            ChannelNotFoundError: ``address`` is not a channel of the facility.
            ChannelUnreachableError: An active scenario makes ``address``
                ``unreachable`` under ``channel_faults``: the channel gives no answer.
            ConnectorUnavailableError: The connector is not connected.
        """
        composite = self._require(address)
        if address in composite.stopped():
            raise ChannelUnreachableError(address)
        return composite

    def _wire(self, address: str, value: object) -> object:
        """A value as the wire carries it: a label as its index, a waveform as an array."""
        record = self._records.get(address)
        if record is None:
            return value
        value_type = record.get("value_type")
        if value_type in LABELLED_TYPES:
            from osprey_connectors.simulation import values

            options = values.channel_labels(record)
            return options.index(value) if isinstance(value, str) and value in options else value
        if value_type == "waveform":
            import numpy as np

            shape = tuple(int(size) for size in record.get("shape") or ())
            dtype = np.dtype(record.get("element_type") or "float64")
            return np.asarray(value, dtype=dtype).reshape(shape or (-1,))
        return value

    def _metadata(self, address: str, composite: Composite) -> ChannelMetadata:
        """Metadata from the channel record, alarm from the composite's severity.

        A seed's ``alarm_limits`` are reported as the channel's warning and
        alarm limits; the alarm a value is in under them is :meth:`_reading`'s
        to add, which holds the value.
        """
        record = self._records.get(address)
        variable = composite.supported_variables[address]
        unit = getattr(variable, "unit", None) or (record and record.get("unit")) or ""
        severity = composite.output_severity([address])
        limits = composite.alarm_limits(address)
        warning_low, warning_high = _band(limits, "warning")
        alarm_low, alarm_high = _band(limits, "alarm")
        labels: list[str] | None = None
        if record is not None and record.get("value_type") in LABELLED_TYPES:
            from osprey_connectors.simulation import values

            labels = values.channel_labels(record)
        return ChannelMetadata(
            units=str(unit),
            timestamp=datetime.now(get_facility_timezone()),
            description=None if record is None else record.get("description"),
            alarm_severity=UDF_SEVERITY if address in severity else None,
            alarm_status=UDF_STATUS if address in severity else None,
            enum_labels=labels,
            warning_low=warning_low,
            warning_high=warning_high,
            alarm_low=alarm_low,
            alarm_high=alarm_high,
        )

    def _reading(self, address: str, *, held: bool) -> ChannelValue:
        composite = self._answering(address)
        stored: object = composite.held([address])[address] if held else composite.get(address)
        metadata = self._metadata(address, composite)
        if metadata.enum_labels is not None and stored in metadata.enum_labels:
            metadata.enum_label = str(stored)
        if metadata.alarm_severity is None:
            # The alarm of the value this read returns, not of a second read.
            alarm = composite.limit_alarm(address, stored)
            if alarm is not None:
                metadata.alarm_status, metadata.alarm_severity = alarm
        return ChannelValue(
            value=self._wire(address, stored),
            timestamp=metadata.timestamp or datetime.now(get_facility_timezone()),
            metadata=metadata,
        )

    def _held_value(self, address: str) -> object:
        composite = self._answering(address)
        return self._wire(address, composite.held([address])[address])

    # -- reads -----------------------------------------------------------------

    @override
    async def read_channel(
        self,
        channel_address: str,
        timeout: float
        | None = None,  # ControlSystemConnector.read_channel signature; an in-process read never blocks
    ) -> ChannelValue:
        """Read a channel as the simulator serves it, motion included.

        Raises:
            ChannelNotFoundError: The address is not a channel of the facility.
            ChannelUnreachableError: An active scenario makes the channel
                ``unreachable``.
        """
        await asyncio.sleep(self._response_delay)
        self._sync()
        return self._reading(channel_address, held=False)

    async def _confirming_read(self, channel_address: str) -> ChannelValue:
        """Read a channel back to confirm a write: the held value, without motion.

        Confirmation reports what the simulated control system holds; the
        motion ``read_channel`` adds models measuring a live signal, so adding
        it here would manufacture a mismatch on every write.
        """
        await asyncio.sleep(self._response_delay)
        self._sync()
        return self._reading(channel_address, held=True)

    @override
    def current_value_reader(self) -> CurrentValueReader:
        """What the simulated control system holds, read without motion."""
        return self._held_value

    @override
    async def read_multiple_channels(
        self,
        channel_addresses: list[str],
        timeout: float | None = None,
    ) -> dict[str, ChannelValue]:
        """Read multiple channels concurrently."""
        return await self._read_concurrently(channel_addresses, timeout)

    @override
    async def get_metadata(self, channel_address: str) -> ChannelMetadata:
        """The channel record's description, its variable's unit and the alarm of its value now.

        Raises:
            ChannelNotFoundError: The address is not a channel of the facility.
        """
        self._require(channel_address)
        self._sync()
        return self._reading(channel_address, held=False).metadata

    @override
    async def validate_channel(self, channel_address: str) -> bool:
        """Whether the built facility file holds the address."""
        return channel_address in self._served

    # -- writes ----------------------------------------------------------------

    def _refused(self, address: str, value: object, message: str) -> ChannelWriteResult:
        logger.warning(f"In-process write refused: {address}: {message}")
        return ChannelWriteResult(
            channel_address=address,
            value_written=value,
            outcome=WriteOutcome.REFUSED,
            refusal_reason=RefusalReason.CONTROL_SYSTEM_REFUSED,
            error_message=message,
        )

    def _coerce(self, address: str, value: object) -> object:
        """``value`` in the stored representation of the channel's ``value_type``.

        Raises:
            ValueError: The channel cannot hold the value.
        """
        from osprey_connectors.simulation import values

        record = self._records[address]
        if hasattr(value, "tolist"):
            value = value.tolist()
        return values.coerce(
            value, record.get("value_type"), record.get("options"), record.get("shape")
        )

    @override
    def _write_precheck(
        self, channel_address: str, value: object
    ) -> tuple[str, ChannelWriteResult | None]:
        """Refuse an address outside the view and a channel that is no writable setpoint."""
        if self._composite is None:
            raise ConnectorUnavailableError(NOT_CONNECTED)
        if channel_address not in self._served:
            unknown = ChannelNotFoundError(channel_address)
            logger.warning(f"In-process write refused: {channel_address}: {unknown}")
            return channel_address, ChannelWriteResult(
                channel_address=channel_address,
                value_written=value,
                outcome=WriteOutcome.REFUSED,
                refusal_reason=ChannelNotFoundError.reason,
                error_message=str(unknown),
            )
        self._sync()
        if channel_address in self._composite.stopped():
            # As on the wire: an unreachable channel never connects, so nothing is sent.
            logger.warning(f"In-process write failed: {channel_address}: it is unreachable")
            return channel_address, ChannelWriteResult(
                channel_address=channel_address,
                value_written=value,
                outcome=WriteOutcome.FAILED,
                error_message=(
                    f"Failed to write to channel '{channel_address}': no value was sent "
                    f"({ChannelUnreachableError(channel_address)}: an active scenario makes it unreachable)"
                ),
            )
        if self._composite.supported_variables[channel_address].read_only:
            return channel_address, self._refused(
                channel_address, value, f"Write to '{channel_address}' refused: {NOT_WRITABLE}"
            )
        return channel_address, None

    @override
    async def _current_values(self, channel_addresses: list[str]) -> dict[str, object] | None:
        """What the simulated control system holds: read in process, no thread."""
        held: dict[str, object] = {}
        for address in channel_addresses:
            try:
                held[address] = self._held_value(address)
            except Exception as exc:
                held[address] = exc
        return held

    @override
    async def write_channel(
        self,
        channel_address: str,
        value: object,
        timeout: float
        | None = None,  # ControlSystemConnector.write_channel signature; an in-process write never blocks
        confirm: bool | None = None,
    ) -> ChannelWriteResult:
        """Write a value to a setpoint, confirming it unless asked not to.

        In order: an address outside the view, or a channel that is not a
        writable setpoint, is refused; the limits are validated; the value is
        put into the composite, whose refusal is a refusal with its text; the
        subscriptions fire; the channel is re-read and compared.

        Args:
            channel_address: A writable setpoint of the view.
            value: Value to write.
            timeout: Ignored in process.
            confirm: Whether to re-read the channel and compare, or ``None`` to
                resolve the policy for this channel from the limits database.

        Returns:
            ChannelWriteResult carrying the outcome and what the channel was
            seen to hold.

        Raises:
            ChannelLimitsViolationError: If limits validation fails (when enabled)
            ConnectorUnavailableError: The connector is not connected.
        """
        channel_address, refusal = self._write_precheck(channel_address, value)
        if refusal is not None:
            return refusal

        # Validate limits (FAIL CLOSED). A limits violation propagates
        # unchanged; any other error means the check could not be made, and an
        # unmade check is not permission to write.
        if self._limits_validator:
            from osprey_connectors.errors import ChannelLimitsViolationError

            try:
                self._limits_validator.validate(
                    channel_address, value, read_current=self.current_value_reader()
                )
                logger.debug(f"✓ Limits validation passed: {channel_address}={value}")
            except ChannelLimitsViolationError:
                raise
            except Exception as e:
                return self._validation_refusal(channel_address, value, e)

        if confirm is None:
            confirm = self._resolve_confirm(channel_address)

        await asyncio.sleep(self._response_delay)

        try:
            stored = self._coerce(channel_address, value)
        except Exception as e:
            return self._failed(channel_address, value, e)

        before = self._subscribed_held()
        try:
            t_s = self._put({channel_address: stored})
        except Exception as e:
            return self._put_verdict(channel_address, value, e)
        self._journal_writes([(channel_address, stored, t_s)])
        await self._notify(before)

        if not confirm:
            return self._unrequested(channel_address, value)
        try:
            observed = await self._confirming_read(channel_address)
        except Exception as e:
            return self._unconfirmed(channel_address, value, e)
        return self._compared(channel_address, value, observed)

    @override
    async def _send_batch(
        self,
        # Each value as write_channel takes it: the extension contract leaves it open.
        batch: list[tuple[str, ContractAny]],
        timeout: float | None,
        confirm: bool | None,
    ) -> list[ChannelWriteResult]:
        """Send a checked batch at once, with a result per write.

        The composite takes the writes together, so a batch costs one write
        into the simulator, one journal append, one round of subscriptions and
        one confirming look, however many channels it names. The write verdict
        is asked once more immediately before.

        A value its channel cannot hold fails alone and is not sent. When the
        composite refuses the writes it took together it is as it was before
        them, and each is then written on its own: a write is refused only
        when its own value is, and the others land.
        """
        refused = self._send_refusal(batch)
        if refused is not None:
            return [_verdict_refusal(address, value, refused) for address, value in batch]
        await asyncio.sleep(self._response_delay)

        results: dict[str, ChannelWriteResult] = {}
        stored: dict[str, object] = {}
        for address, value in batch:
            try:
                stored[address] = self._coerce(address, value)
            except Exception as e:
                results[address] = self._failed(address, value, e)
        sent = dict(batch)

        before = self._subscribed_held()
        landed: dict[str, float] = {}
        try:
            if stored:
                landed = dict.fromkeys(stored, self._put(stored))
        except Exception:
            for address, value in stored.items():
                try:
                    landed[address] = self._put({address: value})
                except Exception as e:
                    results[address] = self._put_verdict(address, sent[address], e)
        if landed:
            self._journal_writes(
                [(address, stored[address], landed[address]) for address in landed]
            )
            await self._notify(before)

        asked = [
            address
            for address in landed
            if (self._resolve_confirm(address) if confirm is None else confirm)
        ]
        for address in landed.keys() - set(asked):
            results[address] = self._unrequested(address, sent[address])
        if asked:
            await asyncio.sleep(self._response_delay)
            try:
                self._sync()
            except Exception as e:
                results.update(
                    {address: self._unconfirmed(address, sent[address], e) for address in asked}
                )
                asked = []
        for address in asked:
            try:
                observed = self._reading(address, held=True)
            except Exception as e:
                results[address] = self._unconfirmed(address, sent[address], e)
            else:
                results[address] = self._compared(address, sent[address], observed)
        return [results[address] for address, _value in batch]

    def _failed(self, address: str, value: object, error: Exception) -> ChannelWriteResult:
        """The result of a write the simulator did not take, for a reason that is no refusal."""
        logger.warning(f"In-process write failed for {address}: {error}")
        return ChannelWriteResult(
            channel_address=address,
            value_written=value,
            outcome=WriteOutcome.FAILED,
            error_message=f"In-process write failed: {error}",
        )

    def _put_verdict(self, address: str, value: object, error: Exception) -> ChannelWriteResult:
        """The result of a write the composite raised on: its refusal, else a failure."""
        from lume.exceptions import ReadOnlyError

        if isinstance(error, ValueError | ReadOnlyError):
            return self._refused(
                address, value, str(error) or f"Write to '{address}' refused by the simulator"
            )
        return self._failed(address, value, error)

    def _journal_writes(self, entries: Sequence[tuple[str, object, float]]) -> None:
        """Journal writes the composite took; a journal that cannot be written is logged."""
        try:
            self._append(entries)
        except OSError as exc:
            # The composite holds the writes; only their survival across
            # connectors is lost.
            self._holds_writes = True
            logger.warning(f"{JOURNAL_NOT_UPDATED}: {exc}")

    def _unrequested(self, address: str, value: object) -> ChannelWriteResult:
        logger.debug(f"In-process write (unconfirmed by policy): {address} = {value}")
        return ChannelWriteResult(
            channel_address=address,
            value_written=value,
            outcome=WriteOutcome.UNREQUESTED,
            notes="Confirmation not requested (in process)",
        )

    def _unconfirmed(self, address: str, value: object, error: Exception) -> ChannelWriteResult:
        logger.warning(f"In-process confirming read failed for {address}: {error}")
        return ChannelWriteResult(
            channel_address=address,
            value_written=value,
            outcome=WriteOutcome.UNCONFIRMED,
            error_message=f"In-process confirming read failed: {error}",
            notes=f"Confirming read raised: {error} (in process)",
        )

    def _compared(self, address: str, value: object, observed: ChannelValue) -> ChannelWriteResult:
        """The result of a write whose channel was read back: confirmed, or a mismatch."""
        held: object = observed.value
        outcome = (
            WriteOutcome.CONFIRMED
            if values_match(value, held, enum_label=observed.metadata.enum_label)
            else WriteOutcome.MISMATCH
        )
        if outcome is WriteOutcome.MISMATCH:
            logger.warning(f"In-process write mismatch: {address} sent {value}, observed {held}")
        return ChannelWriteResult(
            channel_address=address,
            value_written=value,
            outcome=outcome,
            observed_value=held,
            alarm_status=observed.metadata.alarm_status,
            alarm_severity=observed.metadata.alarm_severity,
            notes=f"Observed {held}, sent {value} (in process)",
        )

    def _put(self, values_by_address: Mapping[str, object]) -> float:
        """Write channels into the composite together; returns the write's instant.

        Where every write enters the simulator, one channel or a batch. Raises
        whatever the composite raises, which then holds none of the values.
        """
        if self._composite is None:
            raise ConnectorUnavailableError(NOT_CONNECTED)
        return self._composite.write(values_by_address)

    # -- subscriptions and the tick ------------------------------------------

    @override
    async def subscribe(
        self,
        channel_address: str,
        callback: Callable[[ChannelValue], None],
        *,
        on_connection: Callable[[bool], None] | None = None,
    ) -> str:
        """Subscribe to a channel; the callback fires now, then after a tick or a write.

        A channel of the facility is served by this process, so it drops only
        while an active scenario makes it ``unreachable`` under
        ``channel_faults``, as an unreachable channel does on the wire:
        ``on_connection`` is told the channel's state before this returns --
        ``False`` when it is unreachable, and the subscription then waits -- and
        told again each time it becomes unreachable or reachable again. The
        callback is given the channel's current value before this returns when
        the channel is up, and as its first callback once it is reachable again.

        Raises:
            ChannelNotFoundError: The address is not a channel of the facility.
        """
        composite = self._require(channel_address)
        self._sync()
        sub_id = f"in_process_{channel_address}_{id(callback)}"
        connected = channel_address not in composite.stopped()
        self._subscriptions[sub_id] = _Subscription(
            channel_address, callback, on_connection, connected
        )
        if connected:
            self._last_held[channel_address] = self._held_value(channel_address)
        logger.debug(f"In-process subscription created: {sub_id}")
        _tell_connection(channel_address, on_connection, connected)
        if connected:
            await _deliver(channel_address, callback, self._reading(channel_address, held=False))
        return sub_id

    @override
    async def unsubscribe(self, subscription_id: str) -> None:
        """Unsubscribe from channel changes."""
        if subscription_id in self._subscriptions:
            del self._subscriptions[subscription_id]
            logger.debug(f"In-process subscription removed: {subscription_id}")

    def _subscribed_held(self) -> dict[str, object]:
        addresses = sorted({subscription.address for subscription in self._subscriptions.values()})
        if not addresses or self._composite is None:
            return {}
        # An unreachable channel gives no answer, so its subscription is quiet.
        stopped = self._composite.stopped()
        return {
            address: self._held_value(address) for address in addresses if address not in stopped
        }

    async def _notify(self, before: Mapping[str, object] | None = None) -> None:
        """Fire each subscription whose held value changed, whose channel moves under the
        active scenarios, or whose channel a time-driven model emitted since the last call."""
        if self._composite is None:
            return
        # Drained with or without a subscriber, so one that subscribes later is
        # not told of what was emitted before it did.
        emitted = self._composite.emitted() if self._evolve else frozenset()
        if not self._subscriptions:
            return
        previous = self._last_held if before is None else before
        now = self._subscribed_held()
        stopped = self._composite.stopped()
        for address in stopped:
            # Forgotten while stopped, so the first answer after a restart fires.
            self._last_held.pop(address, None)
        for subscription in list(self._subscriptions.values()):
            connected = subscription.address not in stopped
            if connected != subscription.connected:
                subscription.connected = connected
                _tell_connection(subscription.address, subscription.on_connection, connected)
        moving = self._composite.moving()
        due = {
            address
            for address, value in now.items()
            if address in moving
            or address in emitted
            or not values_match(previous.get(address), value)
        }
        self._last_held.update(now)
        for subscription in list(self._subscriptions.values()):
            address, callback = subscription.address, subscription.callback
            if address in due:
                await _deliver(address, callback, self._reading(address, held=False))

    def _wait_s(self) -> float:
        """How long the tick sleeps: ``tick_s``, or less when a time-driven model's
        deadline falls sooner, and never under :data:`_MIN_TICK_S`."""
        if not self._evolve or self._composite is None:
            return self._tick_s
        deadline = self._composite.next_deadline()
        if deadline is None:
            return self._tick_s
        return min(self._tick_s, max(deadline - self._composite.now(), _MIN_TICK_S))

    async def _tick(self) -> None:
        """Every ``tick_s``, and at each deadline of an evolving composite: advance
        it and fire the subscriptions that are due."""
        while True:
            try:
                wait_s = self._wait_s()
            except Exception as exc:
                logger.warning(f"In-process tick failed: {exc}")
                wait_s = self._tick_s
            await asyncio.sleep(wait_s)
            try:
                self._sync()
                if self._evolve and self._composite is not None:
                    self._composite.advance()
                await self._notify()
            except Exception as exc:
                logger.warning(f"In-process tick failed: {exc}")
