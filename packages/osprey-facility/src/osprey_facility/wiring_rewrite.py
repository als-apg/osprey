"""Rewrite a facility tree's wiring from one record per address to one per quantity.

Until facility file ``/6`` a model's wiring held one record per channel: an
``address`` with the element and engine block it reads or sets, further
addresses under ``also`` and further inputs under ``sum``. A record is now one
quantity of a node, with the channels that set it under ``inputs`` and those
that read it back under ``reads``.

:func:`old_form_files` names the files of a tree that still state the old
form; the build refuses such a tree. :func:`rewrite_wiring` rewrites them in
place: ``simulation/models.yaml``, each imported layer's ``models.yaml`` and
the wiring fixes of ``provenance/fixes.yaml``. Comments and key order of the
files are kept; a record that joins another gives up the comment written above
it.

The rewrite groups a model's old records by the node their channel is on and
by what they name in the model (the element or slices and the engine block).
In a group the setpoint and the entries of its ``sum`` become ``inputs``, every
other channel a read. A wired channel on no device or place is given a device
named ``<model>/<address>``: the build places every wired channel, and the
rewrite cannot know the device a person would name. Rename such a device at
will.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from osprey_facility import DEFAULT_ROLE, source_tree
from osprey_facility.wiring_records import node_text, target_key, wiring_id

__all__ = ["Rewrite", "old_form_files", "records_by_quantity", "rewrite_wiring"]

#: The keys only the old form writes on a wiring record.
_OLD_KEYS = ("address", "also", "sum")
_WHY = "No layer places the channel; the build places every wired channel."


@dataclass
class Rewrite:
    """What :func:`rewrite_wiring` did.

    Attributes:
        files: Each file written, relative to the facility directory, sorted.
        devices: The id of each device added for channels on no node.
        held: The channels each added device holds, by device id.
        problems: What the rewrite could not decide, one line each; a tree
            with problems is left as it was.
    """

    files: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)
    held: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def old_form_files(facility_dir: Path) -> list[str]:
    """The files of a facility tree that state wiring in the old form.

    Args:
        facility_dir: The ``facility`` directory.

    Returns:
        Each models file with a wiring record keyed by ``address``, and the
        fixes file when a wiring fix states ``address``, ``also`` or ``sum``;
        relative to ``facility_dir``, sorted. A file that does not parse is
        left to the reader's own stop.
    """
    found = []
    for path in _models_files(facility_dir):
        models = _plain(path)
        for model in models if isinstance(models, list) else []:
            wiring = model.get("wiring") if isinstance(model, dict) else None
            if any(_is_old(entry) for entry in (wiring if isinstance(wiring, list) else [])):
                found.append(path.relative_to(facility_dir).as_posix())
                break
    fixes = facility_dir / source_tree.path("fixes")
    if any(_is_old(_stated(fix)) for fix in _wiring_fixes(_plain(fixes))):
        found.append(fixes.relative_to(facility_dir).as_posix())
    return sorted(found)


def rewrite_wiring(facility_dir: Path, *, write: bool = True) -> Rewrite:
    """Rewrite a facility tree's old-form wiring in place.

    Args:
        facility_dir: The ``facility`` directory.
        write: ``False`` to work the rewrite out and write nothing, so a
            caller can read every problem of several trees before any of
            them changes.

    Returns:
        The files written and the devices added, each with the channels it
        holds. With ``problems``, or with ``write`` off, nothing was written.
    """
    from osprey_facility.sources import _Reader

    done = Rewrite()
    if not old_form_files(facility_dir):
        return done
    reader = _Reader(facility_dir)
    reader.read()
    channels: dict[str, dict[str, Any]] = {}
    homes: dict[str, str] = {}
    for record in reader.sources.records:
        if record.kind == "channel":
            channels.setdefault(record.id, {}).update(
                {k: v for k, v in record.fields.items() if k not in channels.get(record.id, {})}
            )
            homes.setdefault(record.id, record.file)
    fixes_path = facility_dir / source_tree.path("fixes")
    fixes_doc = _load(fixes_path) if fixes_path.is_file() else None
    fix_list = fixes_doc.get("fixes") if isinstance(fixes_doc, dict) else None
    for fix in fix_list if isinstance(fix_list, list) else []:
        if (
            isinstance(fix, dict)
            and fix.get("kind") == "channel"
            and fix.get("op") in ("set", "add")
        ):
            stated = fix.get("fields") if fix.get("op") == "set" else fix.get("record")
            if isinstance(stated, dict) and isinstance(fix.get("id"), str):
                channels.setdefault(fix["id"], {}).update(stated)

    documents = {path: _load(path) for path in _models_files(facility_dir)}
    work = _Work(channels, done)
    for number, models in enumerate(documents.values()):
        for model in models if isinstance(models, list) else []:
            wiring = model.get("wiring") if isinstance(model, dict) else None
            if isinstance(wiring, list):
                work.survey(str(model.get("name")), wiring, number)
    for path, models in documents.items():
        rel = path.relative_to(facility_dir).as_posix()
        layer = "authored" if _authored(rel) else path.parent.name
        for model in models if isinstance(models, list) else []:
            wiring = model.get("wiring") if isinstance(model, dict) else None
            if isinstance(wiring, list) and any(_is_old(entry) for entry in wiring):
                work.model(str(model.get("name")), wiring, layer)
    if isinstance(fix_list, list):
        work.fixes(fix_list)
    if done.problems:
        return done
    done.devices = sorted(work.new_devices)
    done.held = {device: list(work.new_devices[device]) for device in done.devices}
    if not write:
        return done

    written: set[Path] = set()
    for path, models in documents.items():
        if any(name in work.rewritten for name in _model_names(models)):
            _dump(path, models)
            written.add(path)
    placed = work.placed
    if placed:
        devices_path = facility_dir / source_tree.path("devices")
        devices = _load(devices_path) if devices_path.is_file() else None
        if not isinstance(devices, list):
            devices = _sequence()
        for device, addresses in sorted(work.new_devices.items()):
            devices.append(
                _flow(
                    {
                        "id": device,
                        "description": f"Holds {', '.join(addresses)}, which no layer "
                        "places on a device or place.",
                    }
                )
            )
        devices_path.parent.mkdir(parents=True, exist_ok=True)
        _dump(devices_path, devices)
        written.add(devices_path)
        by_file: dict[str, list[str]] = {}
        for address in sorted(placed):
            by_file.setdefault(homes.get(address, ""), []).append(address)
        for rel, addresses in by_file.items():
            path = facility_dir / rel
            records = _load(path) if rel.endswith(".yaml") and _authored(rel) else None
            held = {
                str(r.get("id")): r
                for r in (records if isinstance(records, list) else [])
                if isinstance(r, dict)
            }
            for address in addresses:
                on = _flow({"device": placed[address]})
                if address in held:
                    held[address][_on_key()] = on
                    written.add(path)
                else:
                    if fixes_doc is None:
                        fixes_doc = _mapping()
                    if not isinstance(fixes_doc.get("fixes"), list):
                        fixes_doc["fixes"] = _sequence()
                    fixes_doc["fixes"].append(
                        {
                            "op": "set",
                            "kind": "channel",
                            "id": address,
                            "fields": {_on_key(): {"device": placed[address]}},
                            "why": _WHY,
                        }
                    )
                    work.fixes_changed = True
            if path in written and path not in documents and path != devices_path:
                _dump(path, records)
    if work.fixes_changed and fixes_doc is not None:
        fixes_path.parent.mkdir(parents=True, exist_ok=True)
        _dump(fixes_path, fixes_doc)
        written.add(fixes_path)
    done.files = sorted(path.relative_to(facility_dir).as_posix() for path in written)
    return done


def records_by_quantity(
    model: str,
    wiring: Iterable[Mapping[str, Any]],
    channels: Mapping[str, Mapping[str, Any]],
    *,
    placed: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One model's records, one per quantity, from a list of one entry per address.

    An importer derives what each address reads or sets one address at a
    time; this joins those entries the way :func:`rewrite_wiring` joins the
    records of a file.

    Args:
        model: The model's name.
        wiring: One entry per address: ``address``, the element or slices and
            engine block, with ``also``, ``sum`` and ``calibration`` where
            they apply.
        channels: The channel record of each address, for its ``role`` and
            the node it is ``on``.
        placed: Where given, a channel on no node is given a device the way
            the rewrite gives it one, and this takes the device of each such
            address; the caller writes the devices and each channel's ``on``.

    Returns:
        The records, in the order their first address was given.

    Raises:
        ValueError: An address is on no node and ``placed`` is not given, or
            two setpoints of one node set one quantity.
    """
    done = Rewrite()
    work = _Work(channels, done)
    live = _sequence()
    for entry in wiring:
        live.append(_live(entry))
    work.survey(model, live, 0)
    work.model(model, live, "")
    problems = list(done.problems)
    if placed is None:
        problems += [
            f"model {model}: wired channel {address} is on no device or place"
            for addresses in work.new_devices.values()
            for address in addresses
        ]
    else:
        placed.update(work.placed)
    if problems:
        raise ValueError("; ".join(problems))
    plain: list[dict[str, Any]] = _plain_copy(live)
    return plain


def _live(value: Any) -> Any:
    """A copy of plain data as the mappings and sequences the rewrite edits."""
    if isinstance(value, Mapping):
        held = _mapping()
        for key, item in value.items():
            held[key] = _live(item)
        return held
    if isinstance(value, list | tuple):
        held = _sequence()
        for item in value:
            held.append(_live(item))
        return held
    return value


class _Work:
    """One tree's rewrite: the records as they stand, by model and old address."""

    def __init__(self, channels: Mapping[str, Mapping[str, Any]], done: Rewrite) -> None:
        self.channels = channels
        self.done = done
        self.rewritten: set[str] = set()
        #: Channel address to the device the rewrite places it on.
        self.placed: dict[str, str] = {}
        self.new_devices: dict[str, list[str]] = {}
        #: (model, old address) to (record, side, entry); the record is the live one.
        self.where: dict[tuple[str, str], tuple[Any, str, Any]] = {}
        self.fixes_changed = False
        #: The files that state each quantity: (model, node, target) to file numbers.
        self.stated_in: dict[tuple[str, str, str], set[int]] = {}
        #: Each layer's record of a quantity, by the new id, in file order.
        self.stated: dict[str, list[tuple[str, Any]]] = {}
        #: The new id of each rewritten record, by the record's identity.
        self.ids: dict[int, str] = {}

    def _node(self, address: str) -> str | None:
        if address in self.placed:
            return self.placed[address]
        return node_text(self.channels.get(address, {}).get("on"))

    def _is_setpoint(self, address: str) -> bool:
        return bool(self.channels.get(address, {}).get("role", DEFAULT_ROLE) == "setpoint")

    def survey(self, name: str, wiring: Any, number: int) -> None:
        """Note which file states each quantity; one that several state is joined by the build."""
        for entry in wiring:
            if isinstance(entry, dict) and "address" in entry:
                node = self._node(str(entry["address"])) or f"\0{entry['address']}"
                self.stated_in.setdefault((name, node, target_key(entry)), set()).add(number)

    def model(self, name: str, wiring: Any, layer: str) -> None:
        """Rewrite one model's wiring list in place."""
        self.rewritten.add(name)
        old = [entry for entry in wiring if isinstance(entry, dict)]
        mixed = [e for e in old if not _is_old(e)]
        if mixed:
            self.done.problems.append(
                f"model {name} states wiring records in both forms; rewrite the "
                f"{len(mixed)} without `address` by hand or remove them"
            )
            return
        summed: dict[str, Any] = {}
        for entry in old:
            for term in entry.get("sum") or []:
                if isinstance(term, dict):
                    for value in (term.get("address"), term.get("weight")):
                        if isinstance(value, str):
                            summed.setdefault(value, None)
        held = {
            str(e["address"]): e
            for e in old
            if str(e.get("address")) in summed and not _names_quantity(e)
        }
        above, below = _lift_comments(wiring)
        groups: dict[tuple[str, str], list[Any]] = {}
        for entry in old:
            address = str(entry.get("address"))
            if address in held:
                continue
            node = self._node(address)
            if node is None and address in self.channels:
                node = self._place(name, entry, old)
            key = (node if node is not None else f"\0{address}", target_key(entry))
            groups.setdefault(key, []).append(entry)
        kept: list[Any] = []
        for (node, target), members in groups.items():
            several = len(self.stated_in.get((name, node, target), ())) > 1
            setpoints = [e for e in members if self._is_setpoint(str(e["address"]))]
            if len(setpoints) > 1:
                names = ", ".join(str(e["address"]) for e in setpoints)
                self.done.problems.append(
                    f"model {name}: setpoints {names} are on one node and set one quantity; "
                    "put them on different devices, or keep one"
                )
                continue
            record = self._record(name, members, setpoints, held, several)
            self.stated.setdefault(self.ids[id(record)], []).append((layer, record))
            kept.append(record)
        wiring[:] = kept
        _lay_comments(wiring, old, above, below)

    def _place(self, model: str, entry: Any, old: list[Any]) -> str:
        """Give a wired channel on no node a device.

        Each setpoint leads a device of its own; a read joins the device of
        the first setpoint of its quantity, else of the quantity's first read.
        """
        address = str(entry["address"])
        target = target_key(entry)
        mates = [
            str(e["address"])
            for e in old
            if target_key(e) == target
            and str(e.get("address")) in self.channels
            and node_text(self.channels[str(e["address"])].get("on")) is None
        ]
        setpoints = [a for a in mates if self._is_setpoint(a)]
        lead = address if self._is_setpoint(address) else (setpoints or mates)[0]
        device = f"{model}/{lead}"
        self.placed[address] = device
        self.new_devices.setdefault(device, []).append(address)
        return device

    def _record(
        self,
        model: str,
        members: list[Any],
        setpoints: list[Any],
        held: Mapping[str, Any],
        several: bool,
    ) -> Any:
        """Turn a group's first record into the group's one record, in place."""
        record = members[0]
        lead = setpoints[0] if setpoints else members[0]
        reads = [e for e in members if e is not lead] if setpoints else members
        calibration = lead.get("calibration")
        differ = any(_text(e.get("calibration")) != _text(calibration) for e in reads)
        if not setpoints and (differ or several):
            # Reads that convert differently, or a quantity another file states
            # too, keep each read's conversion on the read.
            calibration = None
        inputs: list[Any] = []
        if setpoints:
            inputs.append(self._entry(lead, None, read=False))
            for term in lead.get("sum") or []:
                item = {"address": term.get("address")}
                if term.get("weight") is not None:
                    item["weight"] = term["weight"]
                extra = held.get(str(term.get("address")), {}).get("also")
                if extra:
                    item["also"] = list(extra)
                inputs.append(_flow(item))
        read_entries = [self._entry(e, calibration) for e in reads]
        lead_address = str(lead["address"])
        names = [lead_address] * bool(setpoints) + [str(e["address"]) for e in reads]
        position = list(record.keys()).index("address")
        for key in ("address", "also", "sum", "calibration"):
            record.pop(key, None)
        for key in ("element", "slices", "engine"):
            if key in lead and key not in record:
                record[key] = lead[key]
        if read_entries:
            record.insert(position, "reads", read_entries)
        if inputs:
            record.insert(position, "inputs", inputs)
        if calibration is not None:
            record["calibration"] = calibration
        node = self._node(lead_address)
        new_id = wiring_id(model, node or lead_address, record)
        sides = [("inputs", e) for e in inputs[:1]] + [("reads", e) for e in read_entries]
        for (side, entry), address in zip(sides, names, strict=True):
            self.where[(model, address)] = (record, side, entry)
        self.ids[id(record)] = new_id
        return record

    def _entry(self, source: Any, calibration: Any, *, read: bool = True) -> Any:
        item: dict[str, Any] = {"address": source["address"]}
        own = source.get("calibration")
        if not read:
            own = None
        if (
            calibration is None
            and own is not None
            or own is not None
            and calibration is not None
            and _text(own) != _text(calibration)
        ):
            item["calibration"] = own
        if source.get("also"):
            item["also"] = list(source["also"])
        return _flow(item) if "calibration" not in item else _block(item)

    def fixes(self, fixes: list[Any]) -> None:
        """Rewrite each wiring fix that names a record by ``<model>/<address>``."""
        merged: dict[tuple[str, str], Any] = {}
        drop: list[int] = []
        for index, fix in enumerate(fixes):
            if not isinstance(fix, dict) or fix.get("kind") != "wiring":
                continue
            model, _, address = str(fix.get("id")).partition("/")
            found = self.where.get((model, address))
            op = fix.get("op")
            if found is None:
                if _is_old(_stated(fix)) or op != "add":
                    self.done.problems.append(
                        f"fix {index} ({op} wiring {fix.get('id')}): no wiring record of the "
                        "layers names the address; rewrite the fix by hand"
                    )
                continue
            record, side, entry = found
            new_id = self.ids[id(record)]
            self.fixes_changed = True
            if op == "drop":
                entries = [e for e in record.get(side, []) if e is not entry]
                others = [k for k in ("inputs", "reads") if k != side and record.get(k)]
                fix["id"] = new_id
                if not entries and not others and (new_id, side) not in merged:
                    continue
                first = (new_id, side) not in merged
                state = self._side(merged, new_id, side, fix, after="id")
                index_of = [e is entry for e in state["origin"]].index(True)
                del state["origin"][index_of]
                del state["entries"][index_of]
                if first:
                    fix["op"] = "set"
                    kept: Any = fix  # a ruamel mapping, which keeps the place of a new key
                    kept.insert(
                        list(fix.keys()).index("id") + 1, "fields", {side: state["entries"]}
                    )
                else:
                    self._why(state["fix"], fix)
                    drop.append(index)
                continue
            fields = fix.get("fields")
            if op != "set" or not isinstance(fields, dict) or set(fields) - {"also", "calibration"}:
                self.done.problems.append(
                    f"fix {index} ({op} wiring {fix.get('id')}): only a `set` of `also` or "
                    "`calibration` is rewritten; rewrite the fix by hand"
                )
                continue
            fix["id"] = new_id
            new_fields: dict[str, Any] = {}
            if "calibration" in fields and side == "inputs":
                new_fields["calibration"] = fields["calibration"]
            if "also" in fields or (side == "reads" and "calibration" in fields):
                state = self._side(merged, new_id, side, fix, after="fields")
                position = [e is entry for e in state["origin"]].index(True)
                target = state["entries"][position]
                if "also" in fields:
                    target["also"] = list(fields["also"])
                if side == "reads" and "calibration" in fields:
                    target["calibration"] = fields["calibration"]
                if state["fix"] is fix:
                    new_fields[side] = state["entries"]
                else:
                    self._why(state["fix"], fix)
                    if not new_fields:
                        drop.append(index)
                        continue
            fix["fields"] = new_fields
        for index in reversed(drop):
            del fixes[index]

    def _side(
        self, merged: dict[tuple[str, str], Any], new_id: str, side: str, fix: Any, *, after: str
    ) -> Any:
        """The channels of one side of a record as the fixes so far leave them.

        The first fix of a side carries the side whole, and the ``was`` the
        build holds it to; a later fix of the same side changes that list.
        """
        state = merged.get((new_id, side))
        if state is not None:
            return state
        layers = [(layer, held) for layer, held in self.stated[new_id] if held.get(side)]
        joined = [e for _layer, held in layers for e in held[side]]
        state = merged[(new_id, side)] = {
            "entries": _plain_copy(joined),
            "origin": list(joined),
            "fix": fix,
        }
        was = fix.get("was") if isinstance(fix.get("was"), dict) else {}
        was = {k: v for k, v in was.items() if k not in ("also", "calibration")}
        was[side] = {layer: _plain_copy(held[side]) for layer, held in layers}
        if "was" in fix:
            fix["was"] = was
        else:
            fix.insert(list(fix.keys()).index(after) + 1, "was", was)
        return state

    @staticmethod
    def _why(first: Any, fix: Any) -> None:
        """Join a fix's reason onto the fix that carries its change."""
        if str(fix.get("why")) not in str(first.get("why")):
            first["why"] = f"{first.get('why')} {fix.get('why')}"


def _names_quantity(entry: Mapping[str, Any]) -> bool:
    return "element" in entry or bool(entry.get("slices")) or bool(entry.get("engine"))


def _is_old(entry: Any) -> bool:
    return isinstance(entry, Mapping) and any(key in entry for key in _OLD_KEYS)


def _stated(fix: Mapping[str, Any]) -> Any:
    return fix.get("fields") if fix.get("op") == "set" else fix.get("record")


def _wiring_fixes(document: Any) -> Iterable[Mapping[str, Any]]:
    fixes = document.get("fixes") if isinstance(document, dict) else None
    for fix in fixes if isinstance(fixes, list) else []:
        if isinstance(fix, dict) and fix.get("kind") == "wiring":
            yield fix


def _model_names(models: Any) -> list[str]:
    return [
        str(m.get("name"))
        for m in (models if isinstance(models, list) else [])
        if isinstance(m, dict)
    ]


def _models_files(facility_dir: Path) -> list[Path]:
    found = [facility_dir / source_tree.path("models")]
    layers = facility_dir / source_tree.layer_root()
    if layers.is_dir():
        found.extend(sorted(layers.glob(f"*/{Path(source_tree.path('models')).name}")))
    return [path for path in found if path.is_file()]


def _authored(rel: str) -> bool:
    return not rel.startswith(f"{source_tree.layer_root()}/")


def _text(value: Any) -> str:
    return json.dumps(_plain_copy(value), sort_keys=True, default=str)


def _plain_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_copy(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain_copy(v) for v in value]
    return value


def _plain(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError):
        return None


# --- YAML that keeps comments and order ------------------------------------------


def _yaml(text: str = "") -> Any:
    from ruamel.yaml import YAML

    rt = YAML()
    rt.preserve_quotes = True
    rt.brace_single_entry_mapping_in_flow_sequence = True
    lines = text.splitlines()
    rt.width = max([80, *(len(line) for line in lines)])
    nested = _nested_dash(lines)
    if nested:
        rt.indent(mapping=2, sequence=4, offset=2)
    return rt


def _nested_dash(lines: list[str]) -> bool:
    """Whether the file indents a list's dashes under the key that holds it."""
    previous = ""
    for line in lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and previous.rstrip().endswith(":"):
            before = len(previous) - len(previous.lstrip())
            if previous.lstrip().startswith("- "):
                before += 2
            return len(line) - len(stripped) > before
        previous = line
    return False


def _load(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return _yaml(text).load(text)


def _dump(path: Path, document: Any) -> None:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    out = io.StringIO()
    lines = text.splitlines()
    _yaml(text).dump(document, out)
    written = out.getvalue()
    if _nested_dash(lines) and any(line.startswith("- ") for line in lines):
        # The file indents nested lists and not its top one; the writer indents both.
        written = "".join(line.removeprefix("  ") for line in written.splitlines(True))
    path.write_text(written, encoding="utf-8")


def _lift_comments(wiring: Any) -> tuple[dict[int, list[tuple[str, int]]], list[tuple[str, int]]]:
    """Take the comment lines above each record off a wiring list.

    The parser hangs a comment line on what precedes it: the list, by the
    position of the record below, or the last key of the record above. Both
    move when records join, so the lines are taken off here and laid back by
    record.

    Returns:
        The lines above each record, by the record's ``id()``, each line as
        its text and column; and the lines below the last record.
    """
    above: dict[int, list[tuple[str, int]]] = {}
    carried: list[tuple[str, int]] = []
    if not hasattr(wiring, "ca"):
        return above, carried
    for index, record in enumerate(wiring):
        lines, carried = carried, []
        held = wiring.ca.items.pop(index, None)
        for token in held[1] if held and held[1] else []:
            lines.append((token.value, token.column))
        if lines:
            above[id(record)] = lines
        if not hasattr(record, "ca") or not record:
            continue
        last = list(record)[-1]
        slots = record.ca.items.get(last)
        token = slots[2] if slots else None
        if token is None or not isinstance(token.value, str):
            continue
        ends, _, rest = token.value.partition("\n")
        if not rest.strip():
            continue
        for line in rest.splitlines():
            stripped = line.lstrip()
            carried.append((f"{stripped}\n", len(line) - len(stripped) if stripped else 0))
        if ends:
            token.value = f"{ends}\n"
        else:
            del record.ca.items[last]
    return above, carried


def _lay_comments(
    wiring: Any,
    old: list[Any],
    above: Mapping[int, list[tuple[str, int]]],
    below: list[tuple[str, int]],
) -> None:
    """Lay the comment lines back: above the record they were above, or the next one kept."""
    if not hasattr(wiring, "ca"):
        return
    from ruamel.yaml.error import CommentMark
    from ruamel.yaml.tokens import CommentToken

    position = {id(record): index for index, record in enumerate(wiring)}
    pending: list[tuple[str, int]] = []
    for record in old:
        pending += above.get(id(record), [])
        if id(record) in position and pending:
            wiring.ca.items[position[id(record)]] = [
                None,
                [CommentToken(line, CommentMark(column), None) for line, column in pending],
                None,
                None,
            ]
            pending = []
    pending += below
    if not pending or not len(wiring) or not hasattr(wiring[-1], "ca") or not wiring[-1]:
        return
    record = wiring[-1]
    last = list(record)[-1]
    trailing = "".join(f"{' ' * column}{line}" for line, column in pending)
    slots = record.ca.items.get(last)
    if slots and slots[2] is not None:
        slots[2].value += trailing
    else:
        record.ca.items[last] = [
            None,
            None,
            CommentToken(f"\n{trailing}", CommentMark(0), None),
            None,
        ]


def _flow(mapping: Mapping[str, Any]) -> Any:
    from ruamel.yaml.comments import CommentedMap

    held = CommentedMap(mapping)
    held.fa.set_flow_style()
    return held


def _block(mapping: Mapping[str, Any]) -> Any:
    from ruamel.yaml.comments import CommentedMap

    return CommentedMap(mapping)


def _mapping() -> Any:
    from ruamel.yaml.comments import CommentedMap

    return CommentedMap()


def _sequence() -> Any:
    from ruamel.yaml.comments import CommentedSeq

    return CommentedSeq()


def _on_key() -> Any:
    """``on`` as a quoted key: YAML 1.1 reads the bare word as a boolean."""
    from ruamel.yaml.scalarstring import SingleQuotedScalarString

    return SingleQuotedScalarString("on")


def _main(arguments: list[str]) -> int:
    """Rewrite each facility directory named on the command line; say what was done."""
    import sys

    if not arguments:
        sys.stderr.write(
            "usage: python -m osprey_facility.wiring_rewrite <facility directory> ...\n"
        )
        return 2
    failed = False
    for name in arguments:
        done = rewrite_wiring(Path(name))
        lines = [f"rewrote {Path(name) / rel}" for rel in done.files]
        lines += [
            f"added device {device} for {', '.join(done.held.get(device, []))}; "
            "rename it in records/devices.yaml where the facility has a better name"
            for device in done.devices
        ]
        lines += [f"not rewritten: {problem}" for problem in done.problems]
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        failed = failed or bool(done.problems)
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
