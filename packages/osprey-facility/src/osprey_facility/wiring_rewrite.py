"""Rewrite a facility tree's wiring from one record per address to one per quantity.

Until facility file ``/6`` a model's wiring held one record per channel: an
``address`` with the element and engine block it reads or sets, further
addresses under ``also`` and further inputs under ``sum``. A record is now one
quantity of a node, with the channels that set it under ``inputs`` and those
that read it back under ``reads``.

:func:`old_form_files` names the files of a tree that still state the old
form; the build refuses such a tree. :func:`rewrite_wiring` rewrites them in
place: ``simulation/models.yaml``, each imported layer's ``models.yaml`` and
the wiring fixes of ``provenance/fixes.yaml``.

The rewrite groups a model's old records by the node their channel is on and
by what they name in the model (the element or slices and the engine block).
In a group the setpoint and the entries of its ``sum`` become ``inputs``, every
other channel a read. A wired channel on no device or place is given a device
named ``<model>/<address>``: the build places every wired channel, and the
rewrite cannot know the device a person would name. Rename such a device at
will. An entry that states a ``calibration`` or an ``also`` for an address
another file wires becomes a fix of that file's record.

The new text of a file is its old text with the rewritten records put in
place of the old ones: the lines of a key that is kept are copied, the lines
of ``inputs`` and ``reads`` are written, and nothing else of the file is
touched. A channels or devices file only gains text. Every new text is read
back and compared with the records the rewrite worked out before any file is
replaced, so a tree is rewritten whole or left as it was.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from osprey_facility import DEFAULT_ROLE, source_tree
from osprey_facility.errors import FacilityError
from osprey_facility.wiring_join import Joined, Joining, join_channels, names_quantity
from osprey_facility.wiring_records import INPUTS, READS, is_retired, node_text, target_key

__all__ = ["Rewrite", "old_form_files", "rewrite_wiring"]

_WHY = "No layer places the channel; the build places every wired channel."
_FOLDED = "Stated for the address alone in {file}; the record is another layer's."
#: The engines that converted a channel through its own calibration alone, so
#: that a readback stating none served the model's own value.
_READS_UNCONVERTED = frozenset({"pyorbit", "dt4acc"})
_BY_HAND = "rewrite it by hand"


@dataclass
class Rewrite:
    """What :func:`rewrite_wiring` did.

    Attributes:
        files: Each file the rewrite writes, relative to the facility
            directory, sorted.
        devices: The id of each device added for channels on no node.
        held: The channels each added device holds, by device id.
        problems: What the rewrite could not decide, one line each; a tree
            with problems is left as it was.
    """

    files: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)
    held: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


class _Stop(Exception):
    """One thing the rewrite cannot write; its text is the problem reported."""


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
            if any(is_retired(entry) for entry in (wiring if isinstance(wiring, list) else [])):
                found.append(path.relative_to(facility_dir).as_posix())
                break
    fixes = facility_dir / source_tree.path("fixes")
    if any(is_retired(_stated(fix)) for fix in _wiring_fixes(_plain(fixes))):
        found.append(fixes.relative_to(facility_dir).as_posix())
    return sorted(found)


def rewrite_wiring(facility_dir: Path, *, write: bool = True) -> Rewrite:
    """Rewrite a facility tree's old-form wiring in place.

    Every file's new text is worked out and read back first. Only then, and
    only with ``write``, are the files replaced, each by a rename.

    Args:
        facility_dir: The ``facility`` directory.
        write: ``False`` to work the rewrite out and write nothing, so a
            caller can read every problem of several trees before any of
            them changes.

    Returns:
        The files the rewrite writes and the devices it adds, each with the
        channels it holds. With ``problems``, or with ``write`` off, nothing
        was written.
    """
    done = Rewrite()
    if not old_form_files(facility_dir):
        return done
    work = _Work(facility_dir, done)
    try:
        texts = work.run()
    except _Stop as stop:
        done.problems.append(str(stop))
        texts = {}
    if done.problems:
        return done
    done.devices = sorted(work.devices)
    done.held = {device: list(work.devices[device]) for device in done.devices}
    done.files = sorted(path.relative_to(facility_dir).as_posix() for path in texts)
    if write:
        _replace(texts)
    return done


def _replace(texts: Mapping[Path, str]) -> None:
    """Write each text beside its file, then put each in the file's place."""
    staged: list[tuple[Path, Path]] = []
    try:
        for path, text in texts.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            beside = path.with_name(f".{path.name}.rewritten")
            beside.write_text(text, encoding="utf-8")
            staged.append((beside, path))
    except OSError:
        for beside, _path in staged:
            beside.unlink(missing_ok=True)
        raise
    for beside, path in staged:
        os.replace(beside, path)


# --- A file's text and where its records are ---------------------------------------


class _Text:
    """One file: its text, what it states and where each node of it is."""

    def __init__(self, path: Path, rel: str) -> None:
        from osprey_facility.sources import read_yaml

        self.path = path
        self.rel = rel
        self.text = path.read_text(encoding="utf-8") if path.is_file() else ""
        self.lines = self.text.splitlines(keepends=True)
        try:
            self.data: Any = read_yaml(self.text) if self.text.strip() else None
            self.root: Any = yaml.compose(self.text, Loader=yaml.SafeLoader) if self.text else None
            anchored = any(
                getattr(event, "anchor", None) is not None
                for event in yaml.parse(self.text, Loader=yaml.SafeLoader)
            )
        except (yaml.YAMLError, FacilityError) as error:
            raise _Stop(f"{rel} does not read: {' '.join(str(error).split())}") from error
        #: An anchor makes a node's text mean something only where it stands.
        self.anchored = anchored
        #: The edits, each ``(start, end, text)`` by character.
        self.edits: list[tuple[int, int, str]] = []

    def start(self, line: int) -> int:
        """The character a line starts at; the text's end past the last line."""
        return sum(len(text) for text in self.lines[:line])

    def blank(self, line: int) -> bool:
        stripped = self.lines[line].strip()
        return not stripped or stripped.startswith("#")

    def items(self, sequence: Any, what: str) -> tuple[int, list[tuple[int, int]]]:
        """The dash column of a block list and the lines of each item.

        An item's lines end at its last line of content: the comment and
        blank lines under it stand above the next item, or after the list.
        """
        if not isinstance(sequence, yaml.SequenceNode) or sequence.flow_style or not sequence.value:
            raise _Stop(f"{self.rel}: {what} is no block list; {_BY_HAND}")
        firsts = []
        dash = -1
        for node in sequence.value:
            line = node.start_mark.line
            before = self.lines[line][: node.start_mark.column]
            if before.strip() != "-" or (dash >= 0 and before.index("-") != dash):
                raise _Stop(
                    f"{self.rel} line {line + 1}: {what} is not written one item to a dash "
                    f"of one column; {_BY_HAND}"
                )
            dash = before.index("-")
            firsts.append(line)
        end = sequence.end_mark.line
        if sequence.end_mark.index >= len(self.text) and not self.text.endswith("\n"):
            end += 1
        spans = []
        for first, after in zip(firsts, [*firsts[1:], end], strict=True):
            last = after
            while last > first + 1 and self.blank(last - 1):
                last -= 1
            spans.append((first, last))
        return dash, spans

    def replace_lines(self, first: int, after: int, text: str) -> None:
        if after >= len(self.lines) and not self.text.endswith("\n"):
            text = text.removesuffix("\n")
        self.edits.append((self.start(first), self.start(after), text))

    def insert(self, at: int, text: str) -> None:
        self.edits.append((at, at, text))

    def insert_lines(self, line: int, text: str) -> None:
        """Add whole lines before a line; past the last line, at the end of the file."""
        if line >= len(self.lines):
            self.append(text)
        else:
            self.insert(self.start(line), text)

    def append(self, text: str) -> None:
        """Add lines at the end of the file."""
        joint = "" if not self.text or self.text.endswith("\n") else "\n"
        self.edits.append((len(self.text), len(self.text), joint + text))

    def new_text(self) -> str:
        out = self.text
        for start, end, text in sorted(self.edits, key=lambda edit: edit[:2], reverse=True):
            out = out[:start] + text + out[end:]
        return out

    def checked(self, expected: Any) -> str:
        """The new text, read back and held to what it was worked out to state."""
        from osprey_facility.sources import read_yaml

        text = self.new_text()
        try:
            stated = read_yaml(text)
        except (yaml.YAMLError, FacilityError) as error:
            raise _Unread(f"{self.rel}: the rewritten text does not read: {error}") from error
        if _canonical(stated) != _canonical(expected):
            raise _Unread(f"{self.rel}: the rewritten text states other records than worked out")
        return text


class _Unread(_Stop):
    """A new text that does not read back as worked out."""


def _pairs(node: Any) -> dict[str, tuple[Any, Any]]:
    """A mapping node's key and value nodes, by key."""
    if not isinstance(node, yaml.MappingNode):
        return {}
    return {str(key.value): (key, value) for key, value in node.value}


def _dumped(value: Any) -> str:
    """A value on one line."""
    text: str = yaml.safe_dump(value, default_flow_style=True, width=1 << 30, sort_keys=False)
    return text.strip().removesuffix("...").strip()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _inline(doc: _Text, node: Any) -> str | None:
    """A node's own text where it may stand in a one-line entry; ``None`` to write the value."""
    if node is None or doc.anchored:
        return None
    text = doc.text[node.start_mark.index : node.end_mark.index]
    if "\n" in text or not text:
        return None
    if isinstance(node, yaml.ScalarNode):
        quoted = text[0] in "'\""
        return text if quoted or not any(mark in text for mark in ",[]{}#") else None
    return text if node.flow_style else None


class _Entry:
    """One old wiring entry of a file: the lines of each of its keys."""

    def __init__(self, doc: _Text, node: Any, span: tuple[int, int]) -> None:
        self.doc = doc
        self.node = node
        self.pairs = _pairs(node)
        self.block = not node.flow_style
        #: Per key, the comment lines above it and its own lines, without the entry's indent.
        self.above: dict[str, list[str]] = {}
        self.own: dict[str, list[str]] = {}
        if not self.block:
            return
        column = node.start_mark.column
        firsts = [(name, key.start_mark.line) for name, (key, _value) in self.pairs.items()]
        if [line for _name, line in firsts] != sorted({line for _name, line in firsts}):
            raise _Stop(
                f"{doc.rel} line {span[0] + 1}: a wiring record is not written one key "
                f"to a line; {_BY_HAND}"
            )
        carried: list[str] = []
        for (name, first), after in zip(
            firsts, [*(line for _n, line in firsts[1:]), span[1]], strict=True
        ):
            last = after
            while last > first + 1 and doc.blank(last - 1):
                last -= 1
            self.above[name] = carried
            self.own[name] = [self._content(line, column) for line in range(first, last)]
            carried = [self._content(line, column) for line in range(last, after)]

    def _content(self, line: int, column: int) -> str:
        text = self.doc.lines[line]
        if not text.endswith("\n"):
            text += "\n"
        head = text[:column]
        return text[column:] if head.strip() in ("", "-") else text.lstrip()

    def value(self, key: str, *path: Any) -> Any:
        """The value node of a key, then of each further key or position."""
        node = self.pairs.get(key, (None, None))[1]
        for step in path:
            if isinstance(step, int):
                held = node.value if isinstance(node, yaml.SequenceNode) else []
                node = held[step] if step < len(held) else None
            else:
                node = _pairs(node).get(step, (None, None))[1]
        return node

    def comment(self, key: str) -> str:
        """What follows a key's one-line value on its line: a comment and the space before it."""
        node = self.value(key)
        if not self.block or node is None or node.start_mark.line != node.end_mark.line:
            return ""
        rest = self.doc.lines[node.end_mark.line][node.end_mark.column :].rstrip("\n")
        return rest if rest.strip().startswith("#") else ""

    def key_lines(self, key: str) -> list[str] | None:
        """The lines of a key as the file writes them; ``None`` to write the value."""
        if self.block:
            return self.own.get(key)
        key_node, value = self.pairs.get(key, (None, None))
        if key_node is None or self.doc.anchored:
            return None
        text = self.doc.text
        name = text[key_node.start_mark.index : key_node.end_mark.index]
        return [f"{name}: {text[value.start_mark.index : value.end_mark.index]}\n"]


# --- The rewrite of one tree -------------------------------------------------------


class _Work:
    """One tree's rewrite: every file's new text, worked out before any is written."""

    def __init__(self, facility_dir: Path, done: Rewrite) -> None:
        self.dir = facility_dir
        self.done = done
        self.channels: dict[str, dict[str, Any]] = {}
        self.homes: dict[str, str] = {}
        self.placed: dict[str, str] = {}
        self.devices: dict[str, list[str]] = {}
        #: (model, old address) to (record, side, entry) of the record that names it.
        self.where: dict[tuple[str, str], tuple[dict[str, Any], str, dict[str, Any]]] = {}
        #: Each layer's record of a quantity, by the new id, in file order.
        self.stated: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.ids: dict[int, str] = {}
        #: The fixes the rewrite adds: entries stated for an address alone, channels placed.
        self.folded: list[dict[str, Any]] = []
        self.new_fixes: list[dict[str, Any]] = []

    def run(self) -> dict[Path, str]:
        self._read_channels()
        fixes = _Text(self.dir / source_tree.path("fixes"), source_tree.path("fixes"))
        if fixes.data is not None and not isinstance(fixes.data, dict):
            raise _Stop(f"{fixes.rel} is no mapping; {_BY_HAND}")
        self._channel_fixes(fixes.data)
        files = [
            _Text(path, path.relative_to(self.dir).as_posix()) for path in _models_files(self.dir)
        ]
        plans = self._join(files)
        expected_fixes = self._fixes(fixes)
        if self.done.problems:
            return {}
        texts: dict[Path, str] = {}
        for doc, plan in zip(files, plans, strict=True):
            if plan:
                texts[doc.path] = self._models_text(doc, plan)
        self._place_channels(texts)
        if self.new_fixes or fixes.edits:
            texts[fixes.path] = self._fixes_text(fixes, expected_fixes)
        return texts

    # --- what the tree states ---

    def _read_channels(self) -> None:
        from osprey_facility.sources import _Reader

        reader = _Reader(self.dir)
        try:
            reader.read()
        except FacilityError as error:
            raise _Stop(f"the tree does not read: {' '.join(str(error).split())}") from error
        for record in reader.sources.records:
            if record.kind == "channel":
                held = self.channels.setdefault(record.id, {})
                held.update({k: v for k, v in record.fields.items() if k not in held})
                self.homes.setdefault(record.id, record.file)

    def _channel_fixes(self, document: Any) -> None:
        fixes = document.get("fixes") if isinstance(document, dict) else None
        for fix in fixes if isinstance(fixes, list) else []:
            if (
                isinstance(fix, dict)
                and fix.get("kind") == "channel"
                and fix.get("op") in ("set", "add")
            ):
                stated = _stated(fix)
                if isinstance(stated, dict) and isinstance(fix.get("id"), str):
                    self.channels.setdefault(fix["id"], {}).update(stated)

    def _node(self, address: str) -> str | None:
        return self.placed.get(address) or node_text(self.channels.get(address, {}).get("on"))

    # --- the records ---

    def _join(self, files: list[_Text]) -> list[dict[int, list[Joined]]]:
        """Each file's new records, by the position of the model in the file."""
        old: list[tuple[int, int, str, list[dict[str, Any]]]] = []
        engines: dict[str, Any] = {}
        for number, doc in enumerate(files):
            for position, model in enumerate(doc.data if isinstance(doc.data, list) else []):
                if not isinstance(model, dict):
                    continue
                name = str(model.get("name"))
                if model.get("engine") is not None:
                    engines.setdefault(name, model["engine"])
                wiring = model.get("wiring")
                if not isinstance(wiring, list) or not any(is_retired(e) for e in wiring):
                    continue
                mixed = [e for e in wiring if not is_retired(e)]
                if mixed:
                    self.done.problems.append(
                        f"model {name} states wiring records in both forms; rewrite the "
                        f"{len(mixed)} without `address` by hand or remove them"
                    )
                    continue
                old.append((number, position, name, wiring))
        full: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
        alone: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
        stated_in: dict[tuple[str, str, str], set[int]] = {}
        for number, _position, name, wiring in old:
            terms = {
                term.get("address")
                for entry in wiring
                for term in entry.get("sum") or []
                if isinstance(term, dict)
            }
            for entry in wiring:
                address = str(entry.get("address"))
                held = full if names_quantity(entry) or address in terms else alone
                held.setdefault((name, address), []).append((number, entry))
                node = self._node(address) or f"\0{address}"
                stated_in.setdefault((name, node, target_key(entry)), set()).add(number)
        plans: list[dict[int, list[Joined]]] = [{} for _doc in files]
        for number, position, name, wiring in old:
            kept: list[int] = []
            entries: list[dict[str, Any]] = []
            lent: set[int] = set()
            for index, entry in enumerate(wiring):
                address = str(entry.get("address"))
                wired = full.get((name, address), [])
                if wired and all(n != number for n, _e in wired):
                    self._fold(files[number], name, entry, wired[0][1])
                    continue
                entry = dict(entry)
                lenders = [
                    e["calibration"]
                    for n, e in alone.get((name, address), [])
                    if n != number and e.get("calibration") is not None
                ]
                if lenders and "calibration" not in entry and self._sets(address):
                    entry["calibration"] = lenders[0]
                    lent.add(len(entries))
                kept.append(index)
                entries.append(entry)
            shared = {
                (node, target)
                for (model, node, target), numbers in stated_in.items()
                if model == name and len(numbers) > 1
            }
            joining = join_channels(
                name,
                entries,
                self.channels,
                place=True,
                placed=self.placed,
                reads_unconverted=engines.get(name) in _READS_UNCONVERTED,
                shared=shared,
            )
            self.done.problems.extend(joining.problems)
            for device, addresses in joining.devices.items():
                self.devices.setdefault(device, []).extend(addresses)
            layer = "authored" if _authored(files[number].rel) else files[number].path.parent.name
            for joined in joining.records:
                if joined.calibration in lent:
                    # Another file states the setpoint's calibration: a fix of this record.
                    del joined.record["calibration"]
                    joined.calibration = None
                joined.members = [kept[member] for member in joined.members]
                joined.sources = {
                    side: [None if s is None else kept[s] for s in sources]
                    for side, sources in joined.sources.items()
                }
                if joined.calibration is not None:
                    joined.calibration = kept[joined.calibration]
                for side in (INPUTS, READS):
                    for entry in joined.record.get(side, [])[: 1 if side == INPUTS else None]:
                        self.where[(name, str(entry["address"]))] = (joined.record, side, entry)
                self.ids[id(joined.record)] = joined.id
                self.stated.setdefault(joined.id, []).append((layer, joined.record))
            plans[number][position] = joining.records
        return plans

    def _sets(self, address: str) -> bool:
        return bool(self.channels.get(address, {}).get("role", DEFAULT_ROLE) == "setpoint")

    def _fold(self, doc: _Text, name: str, entry: dict[str, Any], full: dict[str, Any]) -> None:
        """Turn an entry stated for an address alone into a fix of the record that names it."""
        address = str(entry.get("address"))
        fields = {key: value for key, value in entry.items() if key != "address"}
        more = sorted(set(fields) - {"calibration", "also"})
        clash = sorted(
            k for k in fields if k in full and _canonical(full[k]) != _canonical(fields[k])
        )
        if more or clash:
            what = (
                f"states {', '.join(more)}, which only the record's own file can state"
                if more
                else f"states another {', '.join(clash)} than the file that wires the address"
            )
            self.done.problems.append(
                f"model {name}: the entry of {address} in {doc.rel} {what}; {_BY_HAND}"
            )
            return
        fields = {key: value for key, value in fields.items() if key not in full}
        if fields:
            self.folded.append(
                {
                    "op": "set",
                    "kind": "wiring",
                    "id": f"{name}/{address}",
                    "fields": copy.deepcopy(fields),
                    "why": _FOLDED.format(file=doc.rel),
                }
            )

    # --- a models file's new text ---

    def _models_text(self, doc: _Text, plan: Mapping[int, list[Joined]]) -> str:
        expected = copy.deepcopy(doc.data)
        for position, records in plan.items():
            expected[position]["wiring"] = [joined.record for joined in records]
        try:
            return self._spliced(doc, plan, copied=True).checked(expected)
        except _Unread:
            return self._spliced(doc, plan, copied=False).checked(expected)

    def _spliced(self, doc: _Text, plan: Mapping[int, list[Joined]], *, copied: bool) -> _Text:
        doc.edits = []
        models = doc.root.value if isinstance(doc.root, yaml.SequenceNode) else []
        for position, records in plan.items():
            key, wiring = _pairs(models[position])["wiring"]
            dash, spans = doc.items(wiring, f"the wiring of model {position + 1}")
            entries = [
                _Entry(doc, node, span) for node, span in zip(wiring.value, spans, strict=True)
            ]
            if not records:
                # Every entry was stated for an address alone and is now a fix.
                doc.edits.append((key.end_mark.index, doc.start(spans[-1][1]), ": []\n"))
                continue
            # The lines above an entry stay above the record the entry is part of;
            # those above an entry that is now a fix, above the next record.
            waiting = list(range(1, len(spans)))
            out: list[str] = []
            for joined in records:
                first = joined.members[0]
                for item in [i for i in waiting if i < first or i in joined.members]:
                    waiting.remove(item)
                    out += doc.lines[spans[item - 1][1] : spans[item][0]]
                out += _record_lines(joined, entries, dash, copied)
            for item in waiting:
                out += doc.lines[spans[item - 1][1] : spans[item][0]]
            doc.replace_lines(spans[0][0], spans[-1][1], "".join(out))
        return doc

    # --- channels and devices ---

    def _place_channels(self, texts: dict[Path, str]) -> None:
        if not self.placed:
            return
        devices = _Text(self.dir / source_tree.path("devices"), source_tree.path("devices"))
        if devices.data is not None and not isinstance(devices.data, list):
            raise _Stop(
                f"{devices.rel} is no list of records, and the rewrite adds a device for each "
                "wired channel on none; write the file as a list"
            )
        indent = ""
        if devices.data:
            dash, _spans = devices.items(devices.root, "the list of devices")
            indent = " " * dash
        added = []
        for device, addresses in sorted(self.devices.items()):
            added.append(
                {
                    "id": device,
                    "description": f"Holds {', '.join(addresses)}, which no layer "
                    "places on a device or place.",
                }
            )
        devices.append("".join(f"{indent}- {_dumped(record)}\n" for record in added))
        texts[devices.path] = devices.checked([*(devices.data or []), *added])
        by_file: dict[str, list[str]] = {}
        for address in sorted(self.placed):
            by_file.setdefault(self.homes.get(address, ""), []).append(address)
        for rel, addresses in by_file.items():
            if not (rel.endswith(".yaml") and _authored(rel)):
                self.new_fixes += [self._placing_fix(address) for address in addresses]
                continue
            doc = _Text(self.dir / rel, rel)
            expected = copy.deepcopy(doc.data)
            dash, spans = doc.items(doc.root, "the list of channels")
            for address in addresses:
                on = {"device": self.placed[address]}
                found = [
                    index
                    for index, record in enumerate(expected)
                    if isinstance(record, dict) and str(record.get("id")) == address
                ]
                if not found:
                    self.new_fixes.append(self._placing_fix(address))
                    continue
                expected[found[0]]["on"] = on
                node = doc.root.value[found[0]]
                if node.flow_style:
                    close = node.end_mark.index - 1
                    if doc.text[close] != "}":
                        raise _Stop(f"{rel}: the record of {address} does not read; {_BY_HAND}")
                    doc.insert(close, f", 'on': {_dumped(on)}")
                else:
                    column = " " * node.start_mark.column
                    doc.insert_lines(spans[found[0]][1], f"{column}'on': {_dumped(on)}\n")
            if doc.edits:
                texts[doc.path] = doc.checked(expected)

    def _placing_fix(self, address: str) -> dict[str, Any]:
        return {
            "op": "set",
            "kind": "channel",
            "id": address,
            "fields": {"on": {"device": self.placed[address]}},
            "why": _WHY,
        }

    # --- fixes ---

    def _fixes(self, doc: _Text) -> list[Any]:
        """Rewrite each wiring fix that names a record by ``<model>/<address>``.

        Returns:
            The file's own fixes as it is to state them; the edits are laid
            on ``doc``, and each fix the rewrite adds is in ``new_fixes``.
        """
        stated = doc.data.get("fixes") if isinstance(doc.data, dict) else None
        fixes: list[Any] = copy.deepcopy(stated) if isinstance(stated, list) else []
        count = len(fixes)
        fixes += self.folded
        merged: dict[tuple[str, str], Any] = {}
        drop: list[int] = []
        changed: set[int] = set()
        added: dict[str, int] = {}
        for index, fix in enumerate(fixes):
            if not isinstance(fix, dict) or fix.get("kind") != "wiring":
                continue
            model, _, address = str(fix.get("id")).partition("/")
            found = self.where.get((model, address))
            op = fix.get("op")
            named = f"fix {index} ({op} wiring {fix.get('id')})"
            if index >= count:
                named = f"model {model}: the entry stated for {address} alone"
            if found is None:
                if op == "add" and is_retired(fix.get("record")):
                    self._add_fix(named, model, fix, added, index, merged)
                    changed.add(index)
                    if fix.get("op") is None:
                        # Its read went onto the fix that already sets the record's reads.
                        drop.append(index)
                        changed.add(_position(fixes, merged[(fix["id"], READS)]["fix"]))
                elif is_retired(_stated(fix)) or op != "add":
                    self.done.problems.append(
                        f"{named}: no wiring record of the layers names the address {address}, "
                        f"and a `{op}` fix changes a record the layers state; {_BY_HAND}"
                    )
                continue
            record, side, entry = found
            new_id = self.ids[id(record)]
            changed.add(index)
            if op == "drop":
                entries = [e for e in record.get(side, []) if e is not entry]
                others = [k for k in (INPUTS, READS) if k != side and record.get(k)]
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
                    _put_after(fix, "id", "fields", {side: state["entries"]})
                else:
                    self._why(state["fix"], fix)
                    changed.add(_position(fixes, state["fix"]))
                    drop.append(index)
                continue
            fields = fix.get("fields")
            if op == "add":
                self.done.problems.append(
                    f"{named}: an `add` fix adds a record no layer states, and a layer wires "
                    f"{address}: it is a channel of the record {new_id}; remove the fix, or "
                    "make it a `set` of that record"
                )
                continue
            if op != "set" or not isinstance(fields, dict) or set(fields) - {"also", "calibration"}:
                self.done.problems.append(
                    f"{named}: only a `set` of `also` or `calibration` is rewritten; {_BY_HAND}"
                )
                continue
            fix["id"] = new_id
            new_fields: dict[str, Any] = {}
            if "calibration" in fields and side == INPUTS:
                new_fields["calibration"] = fields["calibration"]
            if "also" in fields or (side == READS and "calibration" in fields):
                state = self._side(merged, new_id, side, fix, after="fields")
                position = [e is entry for e in state["origin"]].index(True)
                target = state["entries"][position]
                if "also" in fields:
                    target["also"] = list(fields["also"])
                if side == READS and "calibration" in fields:
                    target["calibration"] = fields["calibration"]
                if state["fix"] is fix:
                    new_fields[side] = state["entries"]
                else:
                    self._why(state["fix"], fix)
                    changed.add(_position(fixes, state["fix"]))
                    if not new_fields:
                        drop.append(index)
                        continue
            fix["fields"] = new_fields
        if self.done.problems:
            return fixes
        if count and changed | set(drop):
            dash, spans = doc.items(_pairs(doc.root)["fixes"][1], "the list of fixes")
            for index in sorted(changed | set(drop)):
                if index >= count:
                    continue
                text = "" if index in drop else _item_text(fixes[index], dash)
                doc.replace_lines(spans[index][0], spans[index][1], text)
        self.new_fixes += [
            fix for index, fix in enumerate(fixes) if index >= count and index not in drop
        ]
        return [fix for index, fix in enumerate(fixes[:count]) if index not in drop]

    def _fixes_text(self, doc: _Text, expected_fixes: list[Any]) -> str:
        expected = copy.deepcopy(doc.data) if isinstance(doc.data, dict) else {}
        expected["fixes"] = [*expected_fixes, *self.new_fixes]
        if self.new_fixes:
            held = _pairs(doc.root).get("fixes")
            if held is None:
                head = ""
                if not doc.text.strip():
                    from osprey_facility.combine import FIXES_HEADER

                    head = f"schema: {FIXES_HEADER}\n"
                    expected = {"schema": FIXES_HEADER, **expected}
                doc.append(f"{head}fixes:\n" + "".join(_item_text(f, 0) for f in self.new_fixes))
            elif not held[1].value:
                lines = "".join(_item_text(fix, 0) for fix in self.new_fixes)
                end = held[1].end_mark.index
                rest = doc.text[end:]
                doc.edits.append((held[0].end_mark.index, end + (rest[:1] == "\n"), ":\n" + lines))
            else:
                dash, spans = doc.items(held[1], "the list of fixes")
                lines = "".join(_item_text(fix, dash) for fix in self.new_fixes)
                doc.insert_lines(spans[-1][1], lines)
        return doc.checked(expected)

    def _add_fix(
        self,
        named: str,
        model: str,
        fix: dict[str, Any],
        added: dict[str, int],
        index: int,
        merged: dict[tuple[str, str], Any],
    ) -> None:
        """Rewrite an ``add`` fix whose record is one channel's entry.

        Where no layer states the channel's quantity the fix adds the
        quantity's record. Where one does, a read is added to that record: the
        fix becomes a ``set`` of its ``reads``.
        """
        entry = fix["record"]
        address = str(entry.get("address"))
        if self._node(address) is None:
            self.done.problems.append(
                f"{named}: the channel {address} it wires is on no device or place, so the "
                "record it adds has no node; place the channel and run again"
            )
            return
        joining: Joining = join_channels(model, [entry], self.channels)
        joined = joining.records[0]
        if joined.id in self.stated and joined.record.get(READS) and joined.id not in added:
            item = dict(joined.record[READS][0])
            if "calibration" in joined.record:
                item["calibration"] = joined.record["calibration"]
            fix["op"] = "set"
            fix["id"] = joined.id
            del fix["record"]
            if (joined.id, READS) in merged or any(
                held.get(READS) for _layer, held in self.stated[joined.id]
            ):
                state = self._side(merged, joined.id, READS, fix, after="id")
            else:
                state = merged[(joined.id, READS)] = {"entries": [], "origin": [], "fix": fix}
            state["entries"].append(item)
            state["origin"].append(item)
            if state["fix"] is fix:
                _put_after(fix, "id", "fields", {READS: state["entries"]})
            else:
                self._why(state["fix"], fix)
                fix["op"] = None
            return
        if joined.id in self.stated or joined.id in added:
            where = (
                f"fix {added[joined.id]} adds" if joined.id in added else "the layers already state"
            )
            side = INPUTS if joined.record.get(INPUTS) else READS
            self.done.problems.append(
                f"{named}: an `add` fix adds a whole record, and {where} the record "
                f"{joined.id} that {address} is a channel of; state the channel under "
                f"`{side}` of that record and remove the fix"
            )
            return
        added[joined.id] = index
        fix["id"] = joined.id
        fix["record"] = joined.record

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
            "entries": copy.deepcopy(joined),
            "origin": list(joined),
            "fix": fix,
        }
        was = fix.get("was") if isinstance(fix.get("was"), dict) else {}
        was = {k: v for k, v in was.items() if k not in ("also", "calibration")}
        was[side] = {layer: copy.deepcopy(held[side]) for layer, held in layers}
        if "was" in fix:
            fix["was"] = was
        else:
            _put_after(fix, after if after in fix else "id", "was", was)
        return state

    @staticmethod
    def _why(first: Any, fix: Any) -> None:
        """Join a fix's reason onto the fix that carries its change."""
        if str(fix.get("why")) not in str(first.get("why")):
            first["why"] = f"{first.get('why')} {fix.get('why')}"


def _position(fixes: list[Any], fix: Any) -> int:
    return next(index for index, held in enumerate(fixes) if held is fix)


def _put_after(mapping: dict[str, Any], after: str, key: str, value: Any) -> None:
    """Set a key of a mapping right after another."""
    items = [(k, v) for k, v in mapping.items() if k != key]
    place = [k for k, _v in items].index(after) + 1
    items.insert(place, (key, value))
    mapping.clear()
    mapping.update(items)


def _item_text(record: Mapping[str, Any], dash: int) -> str:
    """One record as an item of a block list, a key to a line."""
    lines = [f"{key}: {_dumped(value)}" for key, value in record.items()]
    indent = " " * dash
    return "".join(
        f"{indent}{'- ' if not number else '  '}{line}\n" for number, line in enumerate(lines)
    )


def _record_lines(joined: Joined, entries: list[_Entry], dash: int, copied: bool) -> list[str]:
    """A new record's lines: the kept keys as their entry wrote them, the channels written."""
    first = entries[joined.members[0]]
    record = joined.record
    lines: list[str] = []
    emitted: set[str] = set()

    def channels(side: str) -> None:
        lines.append(f"{side}:\n")
        for number, (item, source) in enumerate(
            zip(record[side], joined.sources[side], strict=True)
        ):
            entry = entries[source] if source is not None else None
            head = joined.sources[INPUTS][0] if side == INPUTS and number else None
            lead = entries[head] if head is not None else None
            parts = []
            for key, value in item.items():
                node = None
                if lead is not None and key in ("address", "weight"):
                    node = lead.value("sum", number - 1, key)
                elif (
                    entry is not None
                    and key in ("address", "also")
                    or entry is not None
                    and key == "calibration"
                    and "calibration" in entry.pairs
                ):
                    node = entry.value(key)
                doc = (lead or entry or first).doc
                text = _inline(doc, node) if copied else None
                parts.append(f"{key}: {text if text is not None else _dumped(value)}")
            comment = entry.comment("address") if entry is not None and copied else ""
            lines.append(f"  - {{{', '.join(parts)}}}{comment}\n")
        emitted.add(side)

    def written(key: str) -> None:
        lines.append(f"{key}: {_dumped(record[key])}\n")
        emitted.add(key)

    def kept(entry: _Entry, key: str) -> None:
        own = entry.key_lines(key) if copied else None
        if own is None:
            written(key)
        else:
            lines.extend(own)
            emitted.add(key)

    for key in first.pairs:
        if copied:
            lines.extend(first.above.get(key, []))
        if key == "address":
            for side in (INPUTS, READS):
                if side in record:
                    channels(side)
        elif key == "calibration":
            if "calibration" in record and joined.calibration == joined.members[0]:
                kept(first, key)
        elif key in record and key not in ("also", "sum"):
            kept(first, key)
    for key in record:
        if key in emitted:
            continue
        if key == "calibration" and joined.calibration is not None:
            kept(entries[joined.calibration], key)
        else:
            written(key)
    indent = " " * dash
    out = []
    for number, line in enumerate(lines):
        head = "- " if not number else "  "
        out.append(f"{indent}{head}{line}" if line.strip() else "\n")
    return out


def _stated(fix: Mapping[str, Any]) -> Any:
    return fix.get("fields") if fix.get("op") == "set" else fix.get("record")


def _wiring_fixes(document: Any) -> Iterable[Mapping[str, Any]]:
    fixes = document.get("fixes") if isinstance(document, dict) else None
    for fix in fixes if isinstance(fixes, list) else []:
        if isinstance(fix, dict) and fix.get("kind") == "wiring":
            yield fix


def _models_files(facility_dir: Path) -> list[Path]:
    found = [facility_dir / source_tree.path("models")]
    layers = facility_dir / source_tree.layer_root()
    if layers.is_dir():
        found.extend(sorted(layers.glob(f"*/{Path(source_tree.path('models')).name}")))
    return [path for path in found if path.is_file()]


def _authored(rel: str) -> bool:
    return not rel.startswith(f"{source_tree.layer_root()}/")


def _plain(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError):
        return None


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
