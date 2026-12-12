"""Runtime safety switches: the safety features an admin may turn off without a restart.

A feature registers here at startup, and only when the rendered profile turns it
on: the profile decides what runs, this registry only lets an admin take a
running feature out, open-ended or until a given time. Its state comes from one
of two stores, chosen once when the registry is built:

* **The service store**, when ``OSPREY_LIVE_SWITCHES_DIR`` names this login's
  directory of the live-switches service
  (:mod:`osprey.interfaces.live_switches`). The terminal binds that directory
  read-only and never writes it: it reads the record at construction and again
  whenever the record file changes, and a move is the service's to make. An off
  survives a restart of the terminal, because the record does.
* **The memory store**, for a bare launch with no service. The state lives in
  this process and nowhere else, so here a restart returns to the profile.

Four rules keep the safe state the default.

* **Off is the only widening.** A switch moves between the profile's ``on`` and
  ``off``; it can never turn on what the profile left off, because there is
  nothing registered to turn on.
* **An end time that has passed reads on.** Whoever set it, an off with an
  ``until`` at or before now answers on through every reader at once, with no
  write: the service rewrites its record, this registry only stops believing it.
* **A store that cannot be read reads on.** A corrupt record, or a configured
  directory that is missing or unreadable, leaves every switch on and raises the
  registry's ``unreadable`` flag; a provisioned directory with no record yet is
  simply every switch on.
* **No registry, no off.** :func:`feature_is_on` answers ``True`` for an app
  that never built one and for a name nothing registered, so a missed wiring
  leaves a feature running rather than silently stopped.

The registry decides nothing about who may move a switch; the route does
(:mod:`osprey.interfaces.web_terminal.routes.safety_switches`). Each consumer asks
at the moment it would act, so a move takes effect on the next prompt without
respawning anything: an in-process one through :func:`feature_is_on`, code
review's consumers, which run in the agent's processes, through the terminal's
socket (:mod:`osprey.interfaces.web_terminal.code_review_switch`). Open tabs
learn of a change from a ``safety_switch`` frame, pushed by :meth:`SafetySwitches.watch`
when the record changes and when an end time passes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    RECORD_NAME,
    STORE_ROOT_ENV,
    WATCHDOG_SWITCH,
)
from osprey.interfaces.live_switches.store import Record, Records, read_history, read_record

__all__ = [
    "CODE_REVIEW_SWITCH",
    "SAFETY_SWITCH_FRAME",
    "WATCHDOG_SWITCH",
    "WATCH_INTERVAL_S",
    "MemoryStore",
    "SafetySwitches",
    "ServiceStore",
    "feature_is_on",
    "store_from_env",
    "switches_of",
]

logger = logging.getLogger(__name__)

#: The change notice open tabs re-read the switches on.
SAFETY_SWITCH_FRAME = "safety_switch"

#: How often the watcher compares the service record's file signature, in seconds.
WATCH_INTERVAL_S = 1.0

Clock = Callable[[], float]
Push = Callable[[dict[str, Any]], None]
_Signature = tuple[int, int, int] | None


class ServiceStore:
    """This login's record in the live-switches service, read through a read-only bind.

    Reads only: the record is read once here, and again by :meth:`poll` whenever
    the record file's ``(st_ino, st_mtime_ns, st_size)`` signature moves. The
    service replaces the file atomically on every write, so each write is a new
    inode even when two land inside one mtime tick.
    """

    def __init__(self, login_dir: Path | str) -> None:
        self.login_dir = Path(login_dir)
        self._signature: _Signature = None
        self._records = Records(unreadable=True)
        self.refresh()

    def _stat(self) -> _Signature:
        try:
            st = os.stat(self.login_dir / RECORD_NAME)
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def refresh(self) -> None:
        """Re-read the record now, whatever its signature."""
        self._signature = self._stat()
        records = read_record(self.login_dir)
        if records.unreadable and not self._records.unreadable:
            logger.warning(
                "The live switches in %s could not be read; every switch reads on", self.login_dir
            )
        self._records = records

    def records(self) -> Records:
        return self._records

    def history(self) -> list[dict[str, Any]]:
        """This login's moves and expiries, oldest first, as the service listed them."""
        return read_history(self.login_dir)

    def poll(self) -> bool:
        if self._signature is not None and self._stat() == self._signature:
            return False
        # A missing record file is re-read every time: the directory itself may
        # have come or gone, which no file signature can show.
        signature, before = self._signature, self._records
        self.refresh()
        return self._signature != signature or self._records != before


class MemoryStore:
    """The switches of a bare launch: in this process only, with its moves listed by :meth:`history`."""

    def __init__(self) -> None:
        self._by_name: dict[str, Record] = {}
        self._moves: list[dict[str, Any]] = []

    def records(self) -> Records:
        return Records(by_name=dict(self._by_name))

    def history(self) -> list[dict[str, Any]]:
        """Every move, oldest first, in the shape of the service's history lines."""
        return list(self._moves)

    def refresh(self) -> None:
        """Nothing to re-read: the state is this process's own."""

    def poll(self) -> bool:
        return False

    def move(
        self,
        name: str,
        *,
        on: bool,
        by: str,
        now: float,
        reason: str | None = None,
        until: float | None = None,
    ) -> Record:
        """Record a move of *name* and list it in :meth:`history`; the record written."""
        record = (
            Record(state="on", by=by, at=now, reason=reason)
            if on
            else Record(state="off", by=by, at=now, until=until, reason=reason)
        )
        self._by_name[name] = record
        self._moves.append({"kind": "move", "name": name, **record.to_json()})
        return record


def store_from_env(env: Mapping[str, str] | None = None) -> ServiceStore | MemoryStore:
    """The store ``OSPREY_LIVE_SWITCHES_DIR`` names, or a memory store when it is unset."""
    environ = os.environ if env is None else env
    login_dir = environ.get(STORE_ROOT_ENV, "").strip()
    return ServiceStore(login_dir) if login_dir else MemoryStore()


@dataclass
class _Switch:
    name: str
    label: str
    record: Record | None = None
    unreadable: bool = False
    clock: Clock = field(default=time.time, repr=False)

    def _off_record(self) -> Record | None:
        """The record holding this switch off now, or ``None`` when it runs."""
        record = self.record
        if self.unreadable or record is None or record.on:
            return None
        if record.until is not None and record.until <= self.clock():
            return None
        return record

    @property
    def on(self) -> bool:
        return self._off_record() is None

    def row(self) -> dict[str, Any]:
        off = self._off_record()
        return {
            "name": self.name,
            "label": self.label,
            "on": off is None,
            "off_by": None if off is None else off.by,
            "off_at": None if off is None else off.at,
            "reason": None if off is None else off.reason,
            "until": None if off is None else off.until,
            "unreadable": self.unreadable,
        }


class SafetySwitches:
    """The switchable safety features of one web terminal process."""

    def __init__(
        self, store: ServiceStore | MemoryStore | None = None, *, clock: Clock = time.time
    ):
        self.store: ServiceStore | MemoryStore = MemoryStore() if store is None else store
        self._clock = clock
        self._switches: dict[str, _Switch] = {}
        self._timers: list[asyncio.TimerHandle] = []
        self._push: Push | None = None

    @property
    def in_memory(self) -> bool:
        """Whether the switches live in this process only, so a restart returns to the profile."""
        return isinstance(self.store, MemoryStore)

    @property
    def unreadable(self) -> bool:
        """Whether the store could not be read, so every switch reads on."""
        return self.store.records().unreadable

    def register(self, name: str, label: str) -> None:
        """Make *name* switchable, in the state its record gives. Registering again changes nothing."""
        if name in self._switches:
            return
        switch = _Switch(name, label, clock=self._clock)
        self._switches[name] = switch
        self._apply_to(switch, self.store.records())

    def __contains__(self, name: object) -> bool:
        return name in self._switches

    def is_on(self, name: str) -> bool:
        """Whether *name* runs now; an unregistered name answers ``True``."""
        switch = self._switches.get(name)
        return switch is None or switch.on

    def set(
        self,
        name: str,
        *,
        on: bool,
        by: str,
        reason: str | None = None,
        until: float | None = None,
    ) -> bool:
        """Move *name* in the memory store; whether it changed. ``KeyError`` when unregistered.

        A service-backed registry moves nothing itself: the service writes the
        record and :meth:`refresh` reads it back. ``RuntimeError`` there.
        """
        switch = self._switches[name]
        store = self.store
        if not isinstance(store, MemoryStore):
            raise RuntimeError("the live-switches service moves this switch, not the terminal")
        if switch.on == on and (on or (switch.record is not None and switch.record.until == until)):
            return False
        switch.record = store.move(
            name, on=on, by=by, now=self._clock(), reason=reason, until=until
        )
        self._arm()
        return True

    def refresh(self) -> None:
        """Re-read the store now (after a move the service saved) and apply it."""
        self.store.refresh()
        self._apply()

    def poll(self) -> bool:
        """Re-read the store if its record changed and apply it; whether it was re-read."""
        if not self.store.poll():
            return False
        self._apply()
        return True

    def snapshot(self) -> list[dict[str, Any]]:
        """Every switch, in registration order, as the GET route serves it.

        Each row carries the registry's ``unreadable`` flag.
        """
        return [s.row() for s in self._switches.values()]

    def row(self, name: str) -> dict[str, Any] | None:
        """One switch as :meth:`snapshot` serves it, or ``None`` when *name* is unregistered."""
        switch = self._switches.get(name)
        return None if switch is None else switch.row()

    # -- applying the store --------------------------------------------------

    def _apply(self) -> None:
        records = self.store.records()
        for switch in self._switches.values():
            self._apply_to(switch, records)
        self._arm()

    @staticmethod
    def _apply_to(switch: _Switch, records: Records) -> None:
        switch.unreadable = records.unreadable
        switch.record = None if records.unreadable else records.by_name.get(switch.name)

    # -- telling open tabs ---------------------------------------------------

    def _frames(self) -> None:
        if self._push is None:
            return
        for switch in self._switches.values():
            try:
                self._push({"type": SAFETY_SWITCH_FRAME, "name": switch.name, "on": switch.on})
            except Exception:  # a missed notice costs a re-read, not the switch
                logger.warning("Could not push the safety-switch frame", exc_info=True)

    def _arm(self) -> None:
        """One loop timer at each pending end time; it only pushes the frame."""
        for timer in self._timers:
            timer.cancel()
        self._timers = []
        if self._push is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        now = self._clock()
        for switch in self._switches.values():
            record = switch.record
            if record is None or record.on or record.until is None or record.until <= now:
                continue
            self._timers.append(loop.call_later(record.until - now, self._frames))

    async def watch(self, push: Push, *, interval: float = WATCH_INTERVAL_S) -> None:
        """Push a ``safety_switch`` frame for each switch whenever the store changes.

        Runs until cancelled. With the service store it compares the record's
        signature every *interval* seconds; with either store it pushes again
        at each pending end time.
        """
        self._push = push
        self._arm()
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    changed = self.poll()
                except Exception:  # one bad read must not end the watcher
                    logger.warning("Could not re-read the live switches", exc_info=True)
                    continue
                if changed:
                    self._frames()
        finally:
            for timer in self._timers:
                timer.cancel()
            self._timers = []
            self._push = None


def switches_of(app: Any) -> SafetySwitches | None:
    """The registry the lifespan built, or ``None``."""
    switches = getattr(getattr(app, "state", None), "safety_switches", None)
    return switches if isinstance(switches, SafetySwitches) else None


def feature_is_on(app: Any, name: str) -> bool:
    """Whether the feature *name* runs now in *app*; ``True`` with no registry."""
    switches = switches_of(app)
    return switches is None or switches.is_on(name)
