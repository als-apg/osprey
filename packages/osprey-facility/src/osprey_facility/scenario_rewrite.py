"""Rewrite a facility tree's scenarios from the form of OSPREY 2026.11.1.

That form stated a scenario's errors under ``faults`` by model, its channel
faults by address, a silent server under ``stopped_servers``, the start set by
a ``start`` mark on the scenario, and could select channels by the model that
simulates them. The build refuses each of them.

:func:`old_form_keys` names the scenarios of a tree that still state one;
:func:`rewrite_scenarios` rewrites them in place:

* An error under ``faults`` goes under ``errors`` where it sits: on its channel,
  on the device of the monitor for a ``roll``, on an element under its place, or
  on the place that holds the whole lattice. A bare value on a setpoint becomes
  an override. A negative ``cal_factor`` becomes ``polarity: -1`` and the
  factor without its sign, which deliver the same.
* ``stopped_servers`` becomes ``channel_faults.unreachable``, listing the
  channels the server answered for. The server's own status and health
  addresses are no channels, so no scenario can fault them:
  :attr:`ScenarioRewrite.answering` names those that answer again.
* ``channel_faults`` keyed by address is keyed by the fault word.
* A ``still`` selection that names a model names the deepest place that selects
  the same readings, or else lists them.
* ``start`` goes only where the caller lists the scenario in the deployment's
  start set (``starts``); :attr:`ScenarioRewrite.started` names each one.

A scenario with one entry the tree does not decide is left whole as it was, and
:attr:`ScenarioRewrite.problems` says what its author has to state. The others
are rewritten all or none: every new text is worked out, read back, and built
with the rest of the tree in a scratch copy before any file is replaced, and a
scenario the build refuses there is a problem too. The tree has to be at its
current layout, its wiring in its current form.

Two scenarios that could be active together before may conflict in the current
form, where a channel that gives no answer is held whole:
:attr:`ScenarioRewrite.conflicts` names them.

A comment is kept where the lines it belongs to are copied; one inside a value
that is written anew is not, and :attr:`ScenarioRewrite.lost` names it.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

from osprey_connectors.simulation.state import scenario_targets, validate_composition
from osprey_facility import DEFAULT_ROLE, TEXTURE, source_tree
from osprey_facility.build import LATER_STAGES
from osprey_facility.errors import FacilityBuildError, FacilityError
from osprey_facility.records import ChannelSelection, FacilityRecords
from osprey_facility.scenario_channels import channel_faults
from osprey_facility.scenario_errors import BLOCKS, _Facility, scenario_errors
from osprey_facility.scenarios import _SHARED_LOGBOOK_SCENARIO
from osprey_facility.simulated import (
    _float_addresses,
    resolved_still,
    server_health_addresses,
    status_address,
)
from osprey_facility.validate import _address_keyed_faults, run_stages
from osprey_facility.wiring_rewrite import (
    _dumped,
    _Entry,
    _in_flow,
    _lost_comments,
    _plain,
    _Stop,
    _Text,
    replace_files,
)

__all__ = ["ScenarioRewrite", "old_form_keys", "rewrite_scenarios"]

_FAULTS = "faults"
_SERVERS = "stopped_servers"
_WORDS = "channel_faults"
_START = "start"
_START_ON = "start_on"
_STILL = "still"
_UNREACHABLE = "unreachable"
_SERVER_PREFIX = "sim-"

#: What an author writes in place of each key of the earlier form.
_REMEDIES = {
    _FAULTS: "state its errors under `errors`, by where each sits",
    _SERVERS: "list the channels that give no answer under `channel_faults.unreachable`",
    _WORDS: "key `channel_faults` by the fault word, each listing its channels",
    _STILL: "select by `place` or `group` in place of `model`",
    _START: "remove it and list the scenario under `simulation.default_scenarios` "
    "in the deployment's profile",
    _START_ON: "remove it and list the scenario under each target's "
    "`simulation.default_scenarios` list in the deployment's profile",
}


@dataclass
class ScenarioRewrite:
    """What :func:`rewrite_scenarios` did.

    Attributes:
        texts: Each rewritten file's new text, by its path relative to the
            facility directory.
        started: Each rewritten scenario whose ``start: true`` was removed, by
            name, for the caller to list in the start set.
        answering: Per rewritten file, the status and health addresses of the
            servers it stopped, which answer while the scenario is active.
        conflicts: Per pair of scenarios that composed before the rewrite and
            no longer do, by name, what both now change.
        lost: Per rewritten file, each comment its new text does not hold, as
            ``line <number>: <comment>``.
        problems: Per file left as it was, what the tree does not decide.
    """

    texts: dict[str, str] = field(default_factory=dict)
    started: list[str] = field(default_factory=list)
    answering: dict[str, list[str]] = field(default_factory=dict)
    conflicts: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    lost: dict[str, list[str]] = field(default_factory=dict)
    problems: dict[str, list[str]] = field(default_factory=dict)


def old_form_keys(facility_dir: Path) -> dict[str, list[str]]:
    """The keys of the earlier form each scenario of a facility tree still states.

    A scenario is read at its current directory and at each retired one, and
    named at its current path.

    Args:
        facility_dir: The ``facility`` directory.

    Returns:
        The keys by file, relative to ``facility_dir``, both sorted. A file
        that does not parse is left to the reader's own stop.
    """
    pattern = Path(source_tree.keyed_file("scenarios", "*")).name
    directories = (source_tree.path("scenarios"), *source_tree.slot("scenarios").retired)
    found = {}
    for directory in directories:
        for path in (facility_dir / directory).glob(pattern):
            stated = _plain(path)
            keys = _old_keys(stated) if isinstance(stated, dict) else []
            if keys:
                found[source_tree.keyed_file("scenarios", path.stem)] = keys
    return dict(sorted(found.items()))


def _old_keys(scenario: Mapping[str, Any]) -> list[str]:
    keys = [key for key in (_FAULTS, _SERVERS, _START, _START_ON) if key in scenario]
    if _address_keyed_faults(scenario.get(_WORDS)):
        keys.append(_WORDS)
    if any(_names_model(entry) for entry in _listed(scenario.get(_STILL))):
        keys.append(_STILL)
    return sorted(keys)


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _names_model(entry: Any) -> bool:
    return isinstance(entry, dict) and "model" in entry


def rewrite_scenarios(
    facility_dir: Path,
    *,
    starts: bool = False,
    listed: Collection[str] = (),
    simulated: Collection[str] | None = None,
    write: bool = True,
) -> ScenarioRewrite:
    """Rewrite a facility tree's scenarios of the earlier form in place.

    Args:
        facility_dir: The ``facility`` directory.
        starts: Whether the caller lists :attr:`ScenarioRewrite.started` in the
            deployment's start set; without it a ``start`` is a problem.
        listed: The scenarios the deployment's start set lists already, whose
            ``start: true`` says nothing more.
        simulated: The models the deployment simulates; ``None`` for all. A
            bare value or a stopped server of any other model had no effect,
            and what replaces it would have one, so it is a problem.
        write: ``False`` to work the rewrite out and write nothing.

    Returns:
        The new texts and what the author is left with.
    """
    done = ScenarioRewrite()
    old = old_form_keys(facility_dir)
    if not old:
        return done
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "facility"
        held = facility_dir / source_tree.path("scenarios")

        def scenarios(directory: str, names: list[str]) -> list[str]:
            return [name for name in names if Path(directory) / name == held]

        # An editor's lock file is a link to nowhere.
        shutil.copytree(facility_dir, copy, ignore=scenarios, ignore_dangling_symlinks=True)
        try:
            report = _run(copy)
            report.raise_first()
            tree = _Tree(report.validated.document, starts, listed, simulated)
            if not (copy / source_tree.path("identity")).is_file():
                # The code is then the deployment's name, which the tree does not hold.
                tree.code = "<code>"
            shutil.copytree(
                held, copy / source_tree.path("scenarios"), ignore_dangling_symlinks=True
            )
        except (FacilityError, OSError, yaml.YAMLError) as error:
            reason = " ".join(str(error).split())
            for rel, keys in old.items():
                done.problems[rel] = [f"`{key}`: {_REMEDIES[key]}" for key in keys]
                done.problems[rel].append(
                    f"the tree does not build, so nothing says where an entry sits: {reason}"
                )
            return done
        for rel in old:
            try:
                _File(facility_dir / rel, rel, tree, done).rewrite()
            except _Stop as stop:
                done.problems[rel] = [str(stop).removeprefix(f"{rel}: ")]
        document = _build(copy, done)
        if document is not None:
            stated = {rel: _plain(facility_dir / rel) for rel in done.texts}
            done.conflicts = _new_conflicts(document, stated)
    for kept in (done.answering, done.lost):
        for rel in set(kept) - set(done.texts):
            del kept[rel]
    done.started = [name for name in done.started if _file_of(name) in done.texts]
    if write:
        replace_files({facility_dir / rel: text for rel, text in done.texts.items()})
    return done


def _file_of(name: str) -> str:
    return source_tree.keyed_file("scenarios", name)


def _run(facility_dir: Path) -> Any:
    """The build's stages up to the one that checks a scenario against the decks."""
    later = LATER_STAGES[: [name for name, _stage in LATER_STAGES].index("compute") + 1]
    return run_stages(facility_dir, project_name=facility_dir.name, later=later, extra_checks=())


def _build(copy: Path, done: ScenarioRewrite) -> Mapping[str, Any] | None:
    """Build the scratch copy with the new texts; a scenario it refuses is a problem.

    The scenarios that stay as they were are taken out first, and one the
    build refuses is taken out before the next try, so each is judged. The
    scenario whose logbook the others may cite leaves that logbook in place.

    Returns:
        The finished document; ``None`` when no new text is left.
    """
    logbooks: set[str] = set()

    def take_out(rel: str) -> None:
        stated = _plain(copy / rel)
        shared = rel == _file_of(_SHARED_LOGBOOK_SCENARIO) and rel not in logbooks
        if shared and isinstance(stated, dict) and "logbook" in stated:
            logbooks.add(rel)
            text = yaml.safe_dump({"logbook": stated["logbook"]}, allow_unicode=True)
            (copy / rel).write_text(text, encoding="utf-8")
        else:
            (copy / rel).unlink()

    for rel in done.problems:
        take_out(rel)
    for rel, text in done.texts.items():
        (copy / rel).write_text(text, encoding="utf-8")
    while done.texts:
        refused: dict[str, list[str]] = {}
        try:
            report = _run(copy)
            errors = report.errors
        except FacilityBuildError as stop:
            errors = [stop]
        if not errors:
            document: Mapping[str, Any] = report.validated.document
            return document
        present = {
            path.relative_to(copy).as_posix()
            for path in (copy / source_tree.path("scenarios")).glob("*.yaml")
        }
        for error in errors:
            for rel in present.intersection(error.sources) or done.texts:
                refused.setdefault(rel, []).append(f"{error.detail}; {error.remedy}")
        for rel, reasons in refused.items():
            take_out(rel)
            if done.texts.pop(rel, None) is not None:
                done.problems[rel] = reasons
    return None


def _new_conflicts(
    document: Mapping[str, Any], stated: Mapping[str, Mapping[str, Any]]
) -> dict[tuple[str, str], list[str]]:
    """The pairs that composed before the rewrite and conflict after it, with what both change.

    Args:
        document: The finished document with the rewritten scenarios.
        stated: What each rewritten file stated before.
    """
    records = FacilityRecords(document)
    before, after = {}, {}
    for scenario in document.get("scenarios") or ():
        name = str(scenario["name"])
        old = stated.get(_file_of(name))
        before[name] = _targets_before(document, records, scenario if old is None else old)
        now: Any = {
            **_motion(records, scenario),
            "overrides": scenario.get("overrides") or {},
            "errors": scenario_errors(document, scenario),
            "channel_faults": channel_faults(records, scenario),
            "drivers": scenario.get("drivers") or {},
        }
        after[name] = scenario_targets(now)
    rewritten = {name for name in after if _file_of(name) in stated}
    found = {}
    for pair in combinations(sorted(after), 2):
        if not rewritten.intersection(pair) or validate_composition(before, pair):
            continue
        shared = [conflict.target for conflict in validate_composition(after, pair)]
        if shared:
            found[pair] = shared
    return found


def _targets_before(
    document: Mapping[str, Any], records: FacilityRecords, scenario: Mapping[str, Any]
) -> set[str]:
    """What a scenario changed by the earlier form's rule: an address, or one field of a target."""
    changed = {str(address) for address in scenario.get("overrides") or {}}
    for targets in (scenario.get(_FAULTS) or {}).values():
        for key, value in targets.items():
            fields = [f"{key}/{name}" for name in value] if isinstance(value, dict) else [str(key)]
            changed.update(fields)
    for errors in scenario_errors(document, scenario).values():
        for target, fields in errors["targets"].items():
            changed.update(f"{target}/{name}" for name in fields)
    words = scenario.get(_WORDS)
    by_address = dict(_address_keyed_faults(words))
    changed.update(map(str, by_address or channel_faults(records, scenario)))
    was: Any = {
        **_motion(records, scenario),
        "overrides": dict.fromkeys(changed),
        "drivers": scenario.get("drivers") or {},
    }
    return scenario_targets(was)


def _motion(records: FacilityRecords, scenario: Mapping[str, Any]) -> dict[str, Any]:
    """The blocks of a scenario that set or still a motion, its ``still`` as addresses."""
    name = str(scenario.get("name"))
    still = resolved_still(records, {**scenario, "name": name}) if scenario.get(_STILL) else []
    moved = {key: scenario.get(key) or {} for key in ("couple", "noise")}
    return {"name": name, _STILL: still, **moved}


class _Tree:
    """What the rewrite reads of the built facility."""

    def __init__(
        self,
        document: Mapping[str, Any],
        starts: bool,
        listed: Collection[str],
        simulated: Collection[str] | None,
    ) -> None:
        self.facility = _Facility(document, check=True)
        self.records = self.facility.records
        self.code = str((document.get("identity") or {}).get("code"))
        self.models = {
            name
            for name, model in self.facility.models.items()
            if model.get("engine") not in (None, TEXTURE)
        }
        self.starts = starts
        self.listed = listed
        self.idle = set() if simulated is None else self.models - set(simulated)

    def monitor_device(self, model: str, address: str) -> str | None:
        """The one device whose only wired element is the monitor ``address`` reads."""
        roster = self.facility.roster(model)
        element = None if roster is None else roster.element(address)
        devices = [
            device
            for device, held in self.facility.device_elements.items()
            if held == [(model, element)]
        ]
        return devices[0] if len(devices) == 1 else None

    def place_of(self, model: str, element: str | None = None) -> str | None:
        """The place that leads to ``model`` alone: the element's own, else the lattice's."""
        own = {
            at
            for name, held, _device, at in self.facility.wired
            if element is not None and (name, held) == (model, element)
        }
        places: list[str | None] = list(own) if len(own) == 1 else []
        for place in [*places, self.facility.whole_place(model)]:
            if place is not None and self.facility.models_at(place) == [model]:
                return place
        return None

    def served(self, server: str) -> tuple[list[str], list[str]]:
        """The channels a stopped server answered for, and its own addresses."""
        model = server.removeprefix(_SERVER_PREFIX)
        if model == server or model not in {*self.models, TEXTURE}:
            raise _Stop(f"`{_SERVERS}` names `{server}`, which no model of the facility serves")
        if model in self.idle or (model == TEXTURE and self.idle):
            raise _Stop(
                f"`{_SERVERS}` names `{server}`, and this deployment does not simulate "
                f"{', '.join(sorted(self.idle))} (`simulation.models`); {_REMEDIES[_SERVERS]}"
            )
        owner = None if model == TEXTURE else model
        channels = sorted(
            address for address in self.records.ids("channel") if self._owner(address) == owner
        )
        if not channels:
            raise _Stop(f"`{_SERVERS}` names `{server}`, which answers for no channel; remove it")
        own = [] if owner is None else [status_address(self.code, model)]
        return channels, [*own, *server_health_addresses(self.code, model)]

    def _owner(self, address: str) -> str | None:
        model = self.records.wiring_model(address)
        return model if model in self.models else None

    def still(self, entry: Mapping[str, Any]) -> list[Any]:
        """What selects the readings a selection by model does, without naming the model."""

        def readings(facets: Mapping[str, Any]) -> set[str]:
            return _float_addresses(self.records.select_channels(ChannelSelection(**facets)))

        others = {key: value for key, value in entry.items() if key != "model"}
        try:
            wanted = readings(entry)
            if not wanted:
                raise _Stop(f"`{_STILL}` selection {dict(entry)!r} matches no reading; remove it")
            if "place" in others or "group" in others:
                tries = [others]
            else:
                places = sorted(self.facility.places, key=lambda at: (-at.count("/"), at))
                tries = [{"place": place, **others} for place in places]
            for facets in tries:
                if readings(facets) == wanted:
                    return [facets]
        except (TypeError, ValueError) as error:
            raise _Stop(f"`{_STILL}` selection {dict(entry)!r}: {error}") from error
        return sorted(wanted)


@dataclass
class _Error:
    """One location's error fields, and the lines that state them where they are copied."""

    fields: dict[str, Any] = field(default_factory=dict)
    lines: list[str] | None = None
    above: list[str] = field(default_factory=list)


class _File:
    """One scenario's rewrite."""

    def __init__(self, path: Path, rel: str, tree: _Tree, done: ScenarioRewrite) -> None:
        self.doc = _Text(path, rel)
        self.rel = rel
        self.name = path.stem
        self.tree = tree
        self.done = done
        self.stated: dict[str, Any] = self.doc.data
        if self.doc.root.flow_style:
            raise _Stop("the file is written on one line; rewrite it by hand")
        self.top = _Entry(self.doc, self.doc.root, (0, len(self.doc.lines)))
        #: What the new file states.
        self.new = dict(self.stated)
        #: Per key to replace, its new lines; none removes it.
        self.lines: dict[str, list[str]] = {}
        self.problems: list[str] = []

    def rewrite(self) -> None:
        answering: list[str] = []
        for step in (self._faults, lambda: self._channel_faults(answering), self._still):
            self._try(step)
        self._try(self._start)
        if self.problems:
            self.done.problems[self.rel] = self.problems
            return
        if not self.new:
            self.lines[next(reversed(self.lines))] = ["{}\n"]
        for key, lines in self.lines.items():
            span = self.top.spans[key]
            self.doc.replace_lines(span.start, span.stop, "".join(lines))
        text = self.doc.checked(self.new)
        self.done.texts[self.rel] = text
        if self.stated.get(_START) is True and self.name not in self.tree.listed:
            self.done.started.append(self.name)
        if answering:
            self.done.answering[self.rel] = answering
        lost = _lost_comments(self.doc.text, text)
        if lost:
            self.done.lost[self.rel] = lost

    def _try(self, step: Any) -> None:
        try:
            step()
        except _Stop as stop:
            self.problems.append(str(stop))

    def _children(self, parent: _Entry, key: str) -> _Entry | None:
        """The entries of a key's mapping, to copy from; ``None`` where its value is written anew."""
        node = parent.value(key)
        if self.doc.anchored or not isinstance(node, yaml.MappingNode) or node.flow_style:
            return None
        if not parent.block or not node.value:
            return None
        lines = parent.spans[key]
        held = _Entry(self.doc, node, (lines.start, lines.stop))
        first = str(node.value[0][0].value)
        held.above[first] = [
            self.doc.lines[line].strip() + "\n"
            for line in range(lines.start + 1, node.start_mark.line)
            if self.doc.lines[line].strip()
        ]
        return held

    # -- faults ------------------------------------------------------------------------

    def _faults(self) -> None:
        if _FAULTS not in self.stated:
            return
        faults = self.new.pop(_FAULTS)
        if "errors" in self.stated:
            raise _Stop(f"it states `{_FAULTS}` and `errors`; {_REMEDIES[_FAULTS]}")
        if not isinstance(faults, dict):
            raise _Stop(f"`{_FAULTS}` is no mapping of models; {_REMEDIES[_FAULTS]}")
        errors: dict[tuple[str, ...], _Error] = {}
        overrides: dict[str, Any] = {}
        blocks = self._children(self.top, _FAULTS)
        for model, targets in faults.items():
            if model not in self.tree.models or not isinstance(targets, dict):
                self.problems.append(
                    f"`{_FAULTS}.{model}` states no errors of a model of the facility; "
                    f"{_REMEDIES[_FAULTS]}"
                )
                continue
            entries = None if blocks is None else self._children(blocks, str(model))
            for key, value in targets.items():
                try:
                    self._fault(str(model), str(key), value, entries, errors, overrides)
                except _Stop as stop:
                    self.problems.append(f"`{_FAULTS}.{model}.{key}` {stop}")
        for where, error in errors.items():
            self._try(lambda where=where, error=error: self._signed(where, error))
        lines = self._error_lines(errors) + self._override_lines(overrides)
        self.lines[_FAULTS] = lines
        if errors:
            self.new["errors"] = _nested(errors)

    def _fault(
        self,
        model: str,
        key: str,
        value: Any,
        entries: _Entry | None,
        errors: dict[tuple[str, ...], _Error],
        overrides: dict[str, Any],
    ) -> None:
        """Put one entry of ``faults`` where it sits."""
        channel = self.tree.records.record("channel", key)
        if not isinstance(value, dict):
            if channel is not None:
                self._start_value(model, key, value, channel, overrides)
                return
            target, _slash, name = key.rpartition("/")
            if not target:
                raise _Stop(
                    "names no channel and no error field; state it under `errors` as "
                    "`{<field>: <value>}`, by where it sits"
                )
            key, value, entries = target, {name: value}, None
            channel = self.tree.records.record("channel", key)
        fields = dict(value)
        if channel is not None:
            if self.tree.records.wiring_model(key) != model:
                raise _Stop(
                    f"names a channel model {model} does not wire; state the error on a channel "
                    "it wires, under `errors.channels`"
                )
            if "roll" in fields:
                device = self.tree.monitor_device(model, key)
                if device is None:
                    raise _Stop(
                        "states the `roll` of a monitor no device holds alone; state it under "
                        "`errors.devices.<device>`, on a device whose one wired element is the "
                        "monitor"
                    )
                self._put(errors, ("devices", device), {"roll": fields.pop("roll")})
            where: tuple[str, ...] = ("channels", key)
        elif key == "lattice":
            place = self.tree.place_of(model)
            if place is None or self.tree.facility.whole_place(model) != place:
                raise _Stop(
                    f"is an error of the lattice of model {model}, which no place holds whole "
                    "and alone; add such a place and state the error under `errors.places`"
                )
            where = ("places", place)
        else:
            place = self.tree.place_of(model, key)
            if place is None:
                raise _Stop(
                    f"is an error of an element of model {model}, to which no place leads "
                    "alone; state it under `errors.elements.<place>`"
                )
            where = ("elements", place, key)
        if not fields:
            return
        copied = where[-1] == key and fields == value
        self._put(errors, where, fields, entries if copied else None)

    def _signed(self, where: tuple[str, ...], error: _Error) -> None:
        """State a negative ``cal_factor`` as a polarity, once every entry of a channel is in."""
        factor = error.fields.get("cal_factor")
        if where[0] != "channels" or not isinstance(factor, int | float) or factor >= 0:
            return
        key = f"`{_FAULTS}.{self.tree.records.wiring_model(where[1])}.{where[1]}`"
        if "cal_offset" in error.fields:
            raise _Stop(
                f"{key} states a negative `cal_factor` and a `cal_offset`; state `polarity: -1`, "
                "the factor without its sign and the offset with its sign turned"
            )
        if "polarity" in error.fields:
            raise _Stop(
                f"{key} states a negative `cal_factor` and a `polarity`; state the one `polarity` "
                "they make together and the factor without its sign"
            )
        del error.fields["cal_factor"]
        error.fields["polarity"] = -1
        if factor != -1:
            error.fields["cal_factor"] = -factor
        error.lines, error.above = None, []

    def _put(
        self,
        errors: dict[tuple[str, ...], _Error],
        where: tuple[str, ...],
        fields: Mapping[str, Any],
        entries: _Entry | None = None,
    ) -> None:
        """Add error fields at a location, with the lines of ``entries`` that state them."""
        held = errors.setdefault(where, _Error())
        for name, value in fields.items():
            if held.fields.get(name, value) != value:
                raise _Stop(f"states `{name}` a second time with another value; state it once")
        if entries is not None and not held.fields:
            held.lines, held.above = entries.own[where[-1]], entries.above[where[-1]]
        elif any(name not in held.fields for name in fields):
            held.lines = None
        held.fields.update(fields)

    def _start_value(
        self,
        model: str,
        address: str,
        value: Any,
        channel: Mapping[str, Any],
        overrides: dict[str, Any],
    ) -> None:
        """A bare value: an override of the setpoint."""
        if channel.get("role", DEFAULT_ROLE) != "setpoint":
            raise _Stop(
                "gives a bare value to a reading, which a model computes; state an error of the "
                "reading under `errors.channels`"
            )
        if self.tree.records.wiring_model(address) != model:
            raise _Stop(
                f"names a setpoint model {model} does not wire; state its value under `overrides`"
            )
        if model in self.tree.idle:
            raise _Stop(
                f"had no effect here, because this deployment does not simulate {model} "
                "(`simulation.models`), and an override would have one; remove it, or state the "
                "value under `overrides`"
            )
        stated = self.stated.get("overrides") or {}
        if not isinstance(stated, dict) or stated.get(address, value) != value:
            raise _Stop("and `overrides` state two values for one setpoint; state one override")
        if address not in stated:
            overrides[address] = value

    def _error_lines(self, errors: Mapping[tuple[str, ...], _Error]) -> list[str]:
        if not errors:
            return []
        lines = ["errors:\n"]
        for block in BLOCKS:
            held = {where: error for where, error in errors.items() if where[0] == block}
            if not held:
                continue
            lines.append(f"  {block}:\n")
            place = None
            for where, error in sorted(held.items(), key=lambda pair: pair[0][:-1]):
                indent = "  " * len(where)
                if len(where) > 2 and where[1] != place:
                    place = where[1]
                    lines.append(f"    {_dumped(place)}:\n")
                own = error.lines or [f"{_dumped(where[-1])}: {_dumped(error.fields)}\n"]
                lines.extend(_indented([*error.above, *own], indent))
        return lines

    def _override_lines(self, overrides: Mapping[str, Any]) -> list[str]:
        """The lines of a new ``overrides`` block; a block the file has takes them itself."""
        if not overrides:
            return []
        stated = self.stated.get("overrides")
        self.new["overrides"] = {**(stated or {}), **overrides}
        entries = [f"{_dumped(key)}: {_in_flow(value)}\n" for key, value in overrides.items()]
        if "overrides" not in self.stated:
            return ["overrides:\n", *_indented(entries, "  ")]
        node = self.top.value("overrides")
        if stated and not node.flow_style:
            own = _indented(entries, " " * node.start_mark.column)
            self.lines["overrides"] = [*_ended(self.top.own["overrides"]), *own]
        else:
            self.lines["overrides"] = [f"overrides: {_dumped(self.new['overrides'])}\n"]
        return []

    # -- channel faults ----------------------------------------------------------------

    def _channel_faults(self, answering: list[str]) -> None:
        block = self.stated.get(_WORDS)
        by_address = dict(_address_keyed_faults(block))
        if not by_address and _SERVERS not in self.stated:
            return
        listed: dict[str, list[Any]] = {}
        written: dict[str, list[str]] = {}
        entries = self._children(self.top, _WORDS)
        for key, held in (block or {}).items():
            word, items = (held, [str(key)]) if key in by_address else (str(key), held)
            if not isinstance(items, list):
                raise _Stop(f"`{_WORDS}.{key}` is {held!r}, not a list; {_REMEDIES[_WORDS]}")
            listed.setdefault(word, []).extend(items)
            comment = entries.comment(str(key)) if entries is not None else ""
            above = entries.above[str(key)] if entries is not None else []
            lines = [f"- {_dumped(item)}\n" for item in items]
            if key in by_address:
                lines = [*above, f"- {_dumped(items[0])}{comment}\n"]
            written.setdefault(word, []).extend(lines)
        servers = self.new.pop(_SERVERS, None)
        if _SERVERS in self.stated and not isinstance(servers, list):
            raise _Stop(f"`{_SERVERS}` is {servers!r}, not a list; {_REMEDIES[_SERVERS]}")
        for server in dict.fromkeys(map(str, servers or ())):
            channels, own = self.tree.served(server)
            answering.extend(own)
            listed.setdefault(_UNREACHABLE, []).extend(channels)
            written.setdefault(_UNREACHABLE, []).extend(f"- {_dumped(a)}\n" for a in channels)
        lines = [f"{_WORDS}:\n"] if listed else []
        for word, own in written.items():
            lines += [f"  {word}:\n", *_indented(own, "    ")]
        self.new.pop(_WORDS, None)
        if listed:
            self.new[_WORDS] = listed
        home = _WORDS if _WORDS in self.stated else _SERVERS
        if _SERVERS in self.stated:
            self.lines[_SERVERS] = []
        self.lines[home] = lines

    # -- still and start ---------------------------------------------------------------

    def _still(self) -> None:
        still = _listed(self.stated.get(_STILL))
        if not any(_names_model(entry) for entry in still):
            return
        items = [self.tree.still(item) if _names_model(item) else [item] for item in still]
        self.new[_STILL] = [entry for entries in items for entry in entries]
        node = self.top.value(_STILL)
        if node.flow_style:
            self.lines[_STILL] = [f"{_STILL}: {_dumped(self.new[_STILL])}\n"]
            return
        dash, spans = self.doc.items(node, f"`{_STILL}`")
        for item, entries, (first, after) in zip(still, items, spans, strict=True):
            if _names_model(item):
                text = "".join(_indented((f"- {_dumped(e)}\n" for e in entries), " " * dash))
                self.doc.replace_lines(first, after, text)

    def _start(self) -> None:
        if _START_ON in self.stated:
            raise _Stop(f"`{_START_ON}`: {_REMEDIES[_START_ON]}")
        if _START not in self.stated:
            return
        start = self.new.pop(_START)
        settled = self.tree.starts or self.name in self.tree.listed
        if not isinstance(start, bool) or (start and not settled):
            raise _Stop(f"`{_START}`: {_REMEDIES[_START]}")
        self.lines[_START] = []


def _ended(lines: Iterable[str]) -> list[str]:
    return [line if line.endswith("\n") else f"{line}\n" for line in lines]


def _indented(lines: Iterable[str], indent: str) -> list[str]:
    return [f"{indent}{line}" if line.strip() else "\n" for line in _ended(lines)]


def _nested(errors: Mapping[tuple[str, ...], _Error]) -> dict[str, Any]:
    nested: dict[str, Any] = {}
    for where, error in errors.items():
        held = nested
        for step in where[:-1]:
            held = held.setdefault(step, {})
        held[where[-1]] = error.fields
    return nested


def _main(arguments: list[str]) -> int:
    """Rewrite each facility directory named on the command line; say what was done."""
    import sys

    if not arguments:
        sys.stderr.write(
            "usage: python -m osprey_facility.scenario_rewrite <facility directory> ...\n"
        )
        return 2
    failed = False
    for name in arguments:
        done = rewrite_scenarios(Path(name))
        lines = [f"rewrote {Path(name) / rel}" for rel in done.texts]
        lines += [
            f"comment not kept, {Path(name) / rel} {comment}"
            for rel, comments in done.lost.items()
            for comment in comments
        ]
        lines += [
            f"no longer silent in {Path(name) / rel}: {', '.join(addresses)}"
            for rel, addresses in done.answering.items()
        ]
        lines += [
            f"can no longer be active together: {first} and {second}, both change "
            f"{', '.join(shared)}"
            for (first, second), shared in done.conflicts.items()
        ]
        lines += [
            f"not rewritten: {Path(name) / rel}: {problem}"
            for rel, problems in done.problems.items()
            for problem in problems
        ]
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        failed = failed or bool(done.problems)
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
