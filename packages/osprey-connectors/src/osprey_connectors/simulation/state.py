"""The active scenario set and the composition rule scenarios must obey.

Every reader of the active set — ``sim apply``, the archive, the composite
and the stand-in — resolves it and checks it here, so they cannot
disagree on which scenarios run or on which sets compose; ``sim apply`` writes
it here too, with :func:`write_active_state`.

Two scenarios conflict when both write one target: they would apply in an
order-dependent way, so such a set is refused with a :class:`Conflict` naming
the target. An error is one field of one target of
its model, and that quantity is what two scenarios may not both write: a
polarity and an offset on one reading compose, and the engine applies both. The
engine applies an error to its model alone, so two models that each hold an
element of one name are written apart and never conflict on it. An override
writes the value of an address and an error what the supply or the readout
does with it, so the two compose on one channel. A ``noise`` or a ``couple``
sets the motion of a reading, which the readout error then acts on, so these
compose with an error on it too. A channel fault holds its channel whole, and
meets every error on it. A scenario's ``still`` meets only the
motion other scenarios set: it conflicts with the ``noise`` or ``couple`` of the
readings it stills, never another target and never another ``still``. A
driver is read by name across the set, so two scenarios that each define one
name conflict. An ``archiver`` entry writes no target: events several scenarios script on one
channel compose in set order in the archive, so they never refuse a set. A
process that serves without a scenario because of a conflict logs one
:func:`conflict_record`, and readers print it with :func:`format_conflict_record`.

The module imports neither numpy nor lume.
"""

from __future__ import annotations

import os
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from typing_extensions import override

from osprey_connectors.config import get_facility_timezone
from osprey_connectors.logger import get_logger
from osprey_connectors.safety_file import atomic_replace

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.records import ScenarioRecord

__all__ = [
    "ACTIVE_SCENARIOS_FILENAME",
    "DEFAULT_SCENARIO",
    "CONFLICT_EVENT",
    "STILL_SCENARIO",
    "Conflict",
    "composed_set",
    "format_conflict_record",
    "conflict_record",
    "parse_active_state",
    "read_active_state",
    "resolve_active_scenarios",
    "scenario_targets",
    "signal_reset",
    "validate_composition",
    "write_active_state",
]

#: Name of the plain-text file holding the active scenario set.
ACTIVE_SCENARIOS_FILENAME = "active_scenarios"

#: The base scenario, active in every set.
DEFAULT_SCENARIO = "nominal"

#: The scenario every view lists, which stills every reading.
STILL_SCENARIO = "still"

#: The ``event`` a conflict record carries in a simulator log.
CONFLICT_EVENT = "scenario-conflict"

#: The key of the state file's line that records when the set was applied, and
#: the key an older OSPREY wrote it under, which is refused.
_APPLY_TIME_KEY = "applied_at"
_RETIRED_APPLY_TIME_KEY = "anchor"

logger = get_logger("simulation_state")

#: Marks a target of the motion namespace, which ``noise``, ``couple`` and
#: ``still`` share; no address holds the character.
_MOTION_MARK = "\x00"
_SETS_MOTION = _MOTION_MARK + "sets:"
_STILLS = _MOTION_MARK + "stills:"

#: Marks an error target, ``<mark><model><mark><target><mark><field>``: one
#: field of one target of one model. No address, model name, target or field
#: holds the character.
_MODEL_MARK = "\x01"

#: Marks an address a scenario holds whole (a channel fault): every error on a
#: channel of that name meets it. No address holds the character.
_WHOLE_MARK = "\x02"

#: Marks a driver, a name of its scenario set and of no channel. No address
#: holds the character.
_DRIVER_MARK = "\x03"

#: Joins an error's target and its field in the name an :class:`Conflict` gives.
_FIELD_SEPARATOR = "/"


def _error_target(model: str, variable: str, field: str) -> str:
    """The target the error ``field`` on ``variable`` in ``model`` is."""
    return f"{_MODEL_MARK}{model}{_MODEL_MARK}{variable}{_MODEL_MARK}{field}"


def _split_target(target: str) -> tuple[str, str, str, str]:
    """The mark, model, name and field of a target.

    An address has no mark, model or field; an address held whole has
    :data:`_WHOLE_MARK` alone and a driver :data:`_DRIVER_MARK`; an error has :data:`_MODEL_MARK` and all three.
    """
    if target.startswith((_WHOLE_MARK, _DRIVER_MARK)):
        return target[0], "", target[1:], ""
    if not target.startswith(_MODEL_MARK):
        return "", "", target, ""
    model, variable, field = (target[1:].split(_MODEL_MARK, 2) + ["", ""])[:3]
    return _MODEL_MARK, model, variable, field


def _retired_apply_time(value: str) -> str:
    """The refusal of a state file that states its apply time as ``anchor=``."""
    return (
        f"the active-scenario file states `{_RETIRED_APPLY_TIME_KEY}={value}`, which is now "
        f"`{_APPLY_TIME_KEY}=`; write `{_APPLY_TIME_KEY}={value}` in its place"
    )


def parse_active_state(text: str) -> tuple[list[str], float | None]:
    """The scenario names and the apply time an ``active_scenarios`` file records.

    Blank lines and ``#`` comments are skipped. A ``key=value`` line is
    metadata, of which only ``applied_at=<ISO 8601>`` is read; every other line
    is a scenario name, kept in file order. A naive apply time is read in the
    facility timezone; a malformed one is logged and ignored.

    Args:
        text: The file's contents.

    Returns:
        The names, and the apply time as epoch seconds or ``None`` when the
        file records none.

    Raises:
        ValueError: The file states the apply time under its retired key,
            ``anchor``; the message names the new line.
    """
    names: list[str] = []
    applied_epoch: float | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" in stripped:
            key, _, value = (part.strip() for part in stripped.partition("="))
            if key == _RETIRED_APPLY_TIME_KEY:
                raise ValueError(_retired_apply_time(value))
            if key == _APPLY_TIME_KEY:
                try:
                    parsed = datetime.fromisoformat(value)
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=get_facility_timezone())
                    applied_epoch = parsed.timestamp()
                except ValueError:
                    logger.warning(f"Ignoring malformed apply time in state file: {stripped!r}")
            continue
        names.append(stripped)
    return names, applied_epoch


def read_active_state(state_dir: Path) -> tuple[list[str], float | None]:
    """The scenario names and the apply time the ``active_scenarios`` file in *state_dir* records.

    Args:
        state_dir: The directory holding the file.

    Returns:
        What :func:`parse_active_state` reads from the file, or ``([], None)``
        when the file is absent.

    Raises:
        ValueError: The file states a retired key; the message names the file.
    """
    path = state_dir / ACTIVE_SCENARIOS_FILENAME
    if not path.is_file():
        return [], None
    try:
        return parse_active_state(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


def write_active_state(
    path: Path,
    scenarios_view: Mapping[str, Collection[str]],
    names: Sequence[str],
    *,
    applied_at: datetime | None = None,
) -> list[str]:
    """Activate a scenario set by writing the ``active_scenarios`` file.

    The file holds an ``applied_at=<ISO 8601>`` line when ``applied_at`` is given, then
    the set's scenarios other than ``nominal``, or ``nominal`` alone. It is
    replaced whole through ``safety_file.atomic_replace``, so a reader polling
    it never reads a half-written set.

    Args:
        path: The state file.
        scenarios_view: Each scenario's name mapped to the targets it writes.
        names: The requested scenario names; ``nominal`` is always active.
        applied_at: The instant the set is applied at.

    Returns:
        The resolved set, ``nominal`` first.

    Raises:
        ValueError: If a name is unknown or the set does not compose; nothing
            is written.
    """
    resolved = resolve_active_scenarios(names)
    try:
        conflicts = validate_composition(scenarios_view, resolved)
    except ValueError as exc:
        raise ValueError(f"Cannot activate scenarios: {exc}") from None
    if conflicts:
        raise ValueError("Cannot activate scenarios: " + "; ".join(map(str, conflicts)))

    body = [] if applied_at is None else [f"{_APPLY_TIME_KEY}={applied_at.isoformat()}"]
    body.extend([name for name in resolved if name != DEFAULT_SCENARIO] or [DEFAULT_SCENARIO])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(path, ("\n".join(body) + "\n").encode("utf-8"), mode=0o644, sync="best_effort")
    return resolved


def signal_reset(path: Path) -> None:
    """Ask every reader of the ``active_scenarios`` file to rebuild at its set.

    Nothing is written into the file: its modification time moves to now, and
    at least a whole second past where it stood, so the move shows on a file
    system that keeps the time to the second. A reader that compares the
    file's inode, modification time and size sees a change, rebuilds its
    models at the active set and drops every client write, as after an apply.
    An apply that replaces the file meanwhile is never undone.

    Args:
        path: The ``active_scenarios`` file.

    Raises:
        FileNotFoundError: There is no such file: no set was ever applied.
    """
    before = path.stat().st_mtime_ns
    moved = max(time.time_ns(), before + 1_000_000_000)
    os.utime(path, ns=(moved, moved))


def resolve_active_scenarios(names: Sequence[str]) -> list[str]:
    """The active scenario set a request for ``names`` really means.

    ``nominal`` is the base scenario: it is always active, so
    it is prepended whether or not the caller named it. The rest keep the
    caller's order and are deduplicated, because activating a scenario twice
    would compose its physics twice.

    One function for a rule two callers depend on — activation writes the state
    file from it, and the composite runs the set it returns — so the two cannot
    describe different simulated facilities.
    """
    resolved: list[str] = [DEFAULT_SCENARIO]
    for name in names:
        if name != DEFAULT_SCENARIO and name not in resolved:
            resolved.append(name)
    return resolved


@dataclass(frozen=True)
class Conflict:
    """One target written by two scenarios of one set.

    Attributes:
        target: The address or variable both scenarios write.
        first: The scenario that claimed the target first, in set order.
        second: The scenario that writes it again.
        motion: True when one scenario stills the reading at ``target`` and
            the other sets its motion.
    """

    target: str
    first: str
    second: str
    motion: bool = False

    @override
    def __str__(self) -> str:
        if self.motion:
            return (
                f"Scenarios {self.first!r} and {self.second!r} conflict: both set the motion of "
                f"{self.target!r}"
            )
        return f"Scenarios {self.first!r} and {self.second!r} conflict: both change {self.target!r}"


def scenario_targets(scenario: ScenarioRecord) -> set[str]:
    """The targets a scenario writes: addresses, engine variables and coupled channels.

    Args:
        scenario: One entry of the simulator view's scenario list.

    Returns:
        The keys of its ``overrides``, every field of every error target of
        its ``errors`` each bound to its model, the keys of its
        ``channel_faults`` and ``inactive_channel_faults`` (an inactive fault
        still meets another scenario's target), each also as an address held
        whole, and the keys of ``couple`` and ``noise``; a block the scenario
        does not state contributes nothing.
        ``archiver`` entries are not targets: the archive merges the events
        of every active scenario on a channel in set order.
        The ``couple`` and ``noise`` keys and the ``still`` readings are also
        targets of the motion namespace, which :func:`validate_composition`
        reads apart. Each name in ``drivers`` is a target of its own namespace,
        since the drivers of a set are read by name.
    """
    targets: set[str] = set(scenario.get("overrides") or {})
    for model, errors in (scenario.get("errors") or {}).items():
        for target, fields in (errors.get("targets") or {}).items():
            targets.update(_error_target(str(model), str(target), str(f)) for f in fields or {})
    moved = {str(address) for address in scenario.get("couple") or {}}
    moved.update(str(address) for address in scenario.get("noise") or {})
    held = {str(address) for address in scenario.get("channel_faults") or {}}
    held.update(str(address) for address in scenario.get("inactive_channel_faults") or {})
    targets.update(moved | held)
    targets.update(_WHOLE_MARK + address for address in held)
    targets.update(_SETS_MOTION + address for address in moved)
    targets.update(_DRIVER_MARK + str(driver) for driver in scenario.get("drivers") or {})
    targets.update(_STILLS + str(address) for address in scenario.get("still") or ())
    return targets


def validate_composition(
    scenarios_view: Mapping[str, Collection[str]], names: Sequence[str]
) -> list[Conflict]:
    """Return the conflicts of a scenario set; an empty list means it composes.

    ``nominal`` writes nothing, so it is skipped when the view does not list
    it.

    Args:
        scenarios_view: Each scenario's name mapped to the targets it writes.
        names: Scenario names to check, in set order.

    The unit is the quantity written. An error meets the same field of the
    same target of its own model: two fields of one target compose, and the
    same element name in another model is another target. An address meets
    the same address: an override, a channel fault, a ``noise`` or a
    ``couple`` on it. An override and an error on one channel compose, since
    the override writes the value and the error what the supply or the readout
    does with it. A ``noise`` or a ``couple`` and an error on one reading
    compose as well: the motion is added to the reading, and the readout error
    acts on the moved reading. A channel fault holds its channel whole, so it
    meets every error on a channel of that name. A driver meets a driver of
    its name in another scenario.

    Returns:
        One :class:`Conflict` per target a later scenario writes again, sorted
        by target within each scenario, then one per reading and scenario pair
        where one scenario stills the reading and the other sets its motion.
        Two scenarios stating one error field conflict on ``<target>/<field>``.

    Raises:
        ValueError: If a name is not in ``scenarios_view``.
    """
    unknown = [n for n in names if n not in scenarios_view and n != DEFAULT_SCENARIO]
    if unknown:
        raise ValueError(f"Unknown scenarios {unknown!r}. Available: {sorted(scenarios_view)}")
    conflicts: list[Conflict] = []
    # The first scenario to claim each target, and for each variable name the
    # first to state an error on it in any model: what an address held whole meets.
    owner: dict[str, str] = {}
    error_writer: dict[str, str] = {}
    for name in names:
        found: dict[str, Conflict] = {}
        claimed = [t for t in scenarios_view.get(name, ()) if not t.startswith(_MOTION_MARK)]
        for target in sorted(claimed, key=_split_target):
            mark, _, plain, field = _split_target(target)
            # Its own quantity first; then the other namespace under the same name.
            same = owner.get(target)
            across = None
            if mark == _MODEL_MARK:
                across = owner.get(_WHOLE_MARK + plain)
            elif mark == _WHOLE_MARK:
                across = error_writer.get(plain)
            if same is not None and same != name:
                if mark != _WHOLE_MARK:  # the address itself already names this pair
                    shown = f"{plain}{_FIELD_SEPARATOR}{field}" if field else plain
                    if mark == _DRIVER_MARK:
                        shown = f"driver {plain}"
                    found.setdefault(shown, Conflict(shown, same, name))
            elif across is not None and across != name:
                found.setdefault(plain, Conflict(plain, across, name))
            else:
                owner.setdefault(target, name)
                if mark == _MODEL_MARK:
                    error_writer.setdefault(plain, name)
        conflicts.extend(found[shown] for shown in sorted(found))
    return conflicts + _motion_conflicts(scenarios_view, names)


def _motion_conflicts(
    scenarios_view: Mapping[str, Collection[str]], names: Sequence[str]
) -> list[Conflict]:
    """One motion :class:`Conflict` per reading one scenario stills and another moves."""
    movers: list[tuple[str, set[str]]] = []
    stillers: list[tuple[str, set[str]]] = []
    for name in names:
        targets = scenarios_view.get(name, ())
        moved = {t.removeprefix(_SETS_MOTION) for t in targets if t.startswith(_SETS_MOTION)}
        if moved:
            movers.append((name, moved))
        if stilled := {t.removeprefix(_STILLS) for t in targets if t.startswith(_STILLS)}:
            stillers.append((name, stilled))
    order = {name: index for index, name in enumerate(names)}
    found: dict[tuple[str, str, str], Conflict] = {}
    for mover, addresses in movers:
        for stiller, readings in stillers:
            if stiller == mover:
                continue
            first, second = sorted((mover, stiller), key=order.__getitem__)
            for address in sorted(addresses & readings):
                found.setdefault(
                    (first, second, address),
                    Conflict(target=address, first=first, second=second, motion=True),
                )
    return sorted(found.values(), key=lambda o: (order[o.second], order[o.first], o.target))


def composed_set(
    scenarios_view: Mapping[str, Collection[str]], names: Sequence[str]
) -> tuple[list[str], list[Conflict]]:
    """The set a reader serves for ``names``: the set itself, or ``nominal`` alone.

    A set whose scenarios write one target twice does not compose, and a
    reader serves the machine without its scenarios rather than in an
    order-dependent state.

    Args:
        scenarios_view: Each scenario's name mapped to the targets it writes.
        names: The resolved set, ``nominal`` first.

    Returns:
        The set to serve, and the conflicts that kept its scenarios out.

    Raises:
        ValueError: If a name is not in ``scenarios_view``.
    """
    conflicts = validate_composition(scenarios_view, names)
    if conflicts:
        return resolve_active_scenarios([]), conflicts
    return list(names), []


def conflict_record(conflict: Conflict, *, instance: str, pid: int) -> dict[str, str | int]:
    """The log record a process writes when it serves without a scenario.

    Args:
        conflict: The conflict that kept the scenario out.
        instance: The serving instance that logs it.
        pid: The process id of that instance.

    Returns:
        The record, one JSON line in the simulator log.
    """
    return {"instance": instance, "pid": pid, "event": CONFLICT_EVENT, "target": conflict.target}


def format_conflict_record(model: str, record: Mapping[str, object]) -> str:
    """One printable line for a conflict record read back from a model's log.

    The line names where it came from, so a reader never takes it for the
    model's status.

    Args:
        model: The model whose log holds the record.
        record: The record as :func:`conflict_record` wrote it.

    Returns:
        ``<model> (log, instance <i>, pid <p>): <event> on <target>``.
    """
    return (
        f"{model} (log, instance {record['instance']}, pid {record['pid']}): "
        f"{record['event']} on {record['target']}"
    )
