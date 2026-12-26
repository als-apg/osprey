"""Rewrite a facility tree's wiring from an earlier form to the current one.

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
other channel a read; a record that gets several inputs states the summing
setpoint as its ``setpoint``, so it stays the quantity's own. A wired channel on no device or place is given a device
named ``<model>/<address>``: the build places every wired channel, and the
rewrite cannot know the device a person would name. Rename such a device at
will. An entry that states a ``calibration`` or an ``also`` for an address
another file wires becomes a fix of that file's record.

A wiring fix of the old form names one address, ``<model>/<address>``, and a
record takes one fix, so the fixes of the channels of one record become one
fix of it: the first of them carries what all of them state, in the order they
were stated, and the others go, their ``why`` joined onto it. A ``set`` of
``sum`` becomes the record's ``inputs`` and states the summing setpoint as its
``setpoint`` where no layer does, a ``set`` of ``slices`` its
``slices``, a ``set`` of ``calibration`` the record's calibration for a
setpoint and the entry's for a read, a ``set`` of ``also`` the entry's
``also``. A ``drop`` removes the channel from the record, and the record when
none is left. A record whose sum takes a channel of another node states the
node of its setpoint under ``on``.

The earlier build held a ``set`` fix to its ``was``, which states what each
layer holds of every field the fix sets, and took one fix per record. A fix
whose ``was`` is missing or does not match the layers, and two fixes of one
record, were refused by that build and never applied, so they are problems
here too. Only then is ``was`` stated anew, for each field the new fix sets:
it is the translation of a ``was`` that was true. The
``add`` fixes of the channels of one quantity become one ``add`` of its record,
and an ``add`` that wires a channel a sum names goes, because an input needs no
record of its own. A fix whose outcome the tree does not decide is a problem
that says what to state instead.

Until facility file ``/7`` a record of several inputs did not say which of
them was its own setpoint: it was served under its first input when that
input had weight 1 and no earlier record of the model was served under it,
and mixed otherwise. A record of several inputs now states ``setpoint``: the
address of that input, or ``null`` for none. The rewrite writes the key on
each record that lacks it, with what the record had, on a line after its
``inputs`` (behind them in a record written on one line). The key goes where
the inputs are stated: in the fix that sets or adds them, else in the models
file that states the most of them, the hand-kept file before an imported one.
Nothing else of such a file changes.

The new text of a file is its old text with the rewritten records put in
place of the old ones: the lines of a key that is kept are copied, the lines
of ``inputs`` and ``reads`` are written, and nothing else of the file is
touched. A channels or devices file only gains text. Every new text is read
back and compared with the records the rewrite worked out before any file is
replaced, so a tree is rewritten whole or left as it was. The rewrite does not
build the tree: a rewritten tree is built by the person who ran it.

Comments are kept as follows. In a models file the comment lines above an old
record stand above the record it became or joined, a comment above a key the
record still states stays above that key, and a comment behind an ``address``
stays behind the channel's entry. In a rewritten fix a comment above a key the
fix still states stays above it and one behind a one-line value stays behind
it. A comment inside a value the rewrite changes (between the entries of a
``sum``), on a key the new record or fix does not state (the ``engine`` line
of a readback that joined its setpoint) and on a fix that joined another is
not kept, and :attr:`Rewrite.lost` names each with its file and line.

A YAML anchor stays with its lines, and an alias stays where its anchor is
still stated above it. A value whose anchor was on the lines of a record that
joined another is written out in full. Should the copied text of a file not
read back all the same, its rewritten records or fixes are written out anew
and :attr:`Rewrite.relaid` names the file, since a comment inside one of them
is then not kept.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from osprey_facility import DEFAULT_ROLE, source_tree
from osprey_facility.errors import FacilityError
from osprey_facility.wiring_join import Joined, Joining, join_channels, names_quantity
from osprey_facility.wiring_records import (
    INPUTS,
    READS,
    is_retired,
    is_retired_fix,
    node_text,
    target_key,
)
from osprey_facility.wiring_setpoints import UnstatedSetpoint, unstated_setpoint_records

__all__ = [
    "Rewrite",
    "old_form_files",
    "replace_files",
    "rewrite_wiring",
]

_WHY = "No layer places the channel; the build places every wired channel."
_FOLDED = "Stated for the address alone in {file}; the record is another layer's."
#: The engines that converted a channel through its own calibration alone, so
#: that a readback stating none served the model's own value.
_READS_UNCONVERTED = frozenset({"pyorbit", "dt4acc"})
_BY_HAND = "rewrite it by hand"
#: What a `set` fix of the earlier form may state of a record.
_SET = frozenset({"also", "calibration", "slices", "sum"})


@dataclass
class Rewrite:
    """What :func:`rewrite_wiring` did.

    Attributes:
        files: Each file the rewrite writes, relative to the facility
            directory, sorted.
        devices: The id of each device added for channels on no node.
        held: The channels each added device holds, by device id.
        relaid: Each file whose rewritten records or fixes are written out
            anew and not copied key by key, because the copied text did not
            read back: a comment inside one of them is not kept there.
        lost: Per file, each comment of it that the new text does not hold,
            as ``line <number>: <comment>``: one inside the changed value of a
            rewritten fix, on a key a rewritten fix or record no longer
            states, or on a fix that joined another.
        setpoints: Each record given the ``setpoint`` key, as
            ``<file>: <record id> states setpoint <address>`` or
            ``<file>: <record id> states no setpoint``.
        conflicts: Each record given a ``setpoint`` that another record of
            its model has for its own, as
            ``<file>: wiring <record id> — `setpoint` names <address>, which
            is the setpoint of record <other id>``: the detail of the
            ``wiring-conflict`` the build stops with until the two are
            settled by hand.
        problems: What the rewrite could not decide, one line each; a tree
            with problems is left as it was.
    """

    files: list[str] = field(default_factory=list)
    setpoints: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)
    held: dict[str, list[str]] = field(default_factory=dict)
    relaid: list[str] = field(default_factory=list)
    lost: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


class _Stop(Exception):
    """One thing the rewrite cannot write; its text is the problem reported."""


def old_form_files(facility_dir: Path) -> list[str]:
    """The files of a facility tree that state wiring in an earlier form.

    Args:
        facility_dir: The ``facility`` directory.

    Returns:
        Each models file with a wiring record keyed by ``address``, and the
        fixes file when a wiring fix states ``address``, ``also`` or ``sum``
        or adds a record with neither ``inputs`` nor ``reads``. For a tree
        with none of those, each file that states the inputs of a record of
        several inputs that states no ``setpoint``. Relative to
        ``facility_dir``, sorted. A file that does not parse, and a tree that does not combine,
        are left to the build's own stop.
    """
    found = _address_form_files(facility_dir)
    if found:
        return found
    return sorted({record.file for record in _unstated(facility_dir)[1]})


def _address_form_files(facility_dir: Path) -> list[str]:
    """The files that state wiring one record per address."""
    found = []
    for path in _models_files(facility_dir):
        models = _plain(path)
        for model in models if isinstance(models, list) else []:
            wiring = model.get("wiring") if isinstance(model, dict) else None
            if any(is_retired(entry) for entry in (wiring if isinstance(wiring, list) else [])):
                found.append(path.relative_to(facility_dir).as_posix())
                break
    fixes = facility_dir / source_tree.path("fixes")
    if any(is_retired_fix(fix) for fix in _wiring_fixes(_plain(fixes))):
        found.append(fixes.relative_to(facility_dir).as_posix())
    return sorted(found)


def _unstated(facility_dir: Path) -> tuple[Any, list[UnstatedSetpoint]]:
    """A tree's sources and its records of several inputs without ``setpoint``.

    Neither for a tree that does not combine.
    """
    from osprey_facility.combine import combine
    from osprey_facility.sources import load_sources

    try:
        loaded = load_sources(facility_dir)
    except FacilityError:
        return None, []
    if loaded.errors:
        return None, []
    combined = combine(loaded.sources)
    if combined.errors:
        return None, []
    return loaded.sources, unstated_setpoint_records(loaded.sources, combined.document)


def rewrite_wiring(facility_dir: Path, *, write: bool = True) -> Rewrite:
    """Rewrite a facility tree's earlier-form wiring in place.

    Wiring stated one record per address becomes one record per quantity.
    Then each record of several inputs that states no ``setpoint`` is given
    the key, after its ``inputs``: the address it was served under until
    ``/7``, or ``null`` where it was served mixed.

    Every file's new text is worked out and read back first. Only then, and
    only with ``write``, are the files replaced, each by a rename.

    Args:
        facility_dir: The ``facility`` directory.
        write: ``False`` to work the rewrite out and write nothing, so a
            caller can read every problem of several trees before any of
            them changes.

    Returns:
        The files the rewrite writes, the devices it adds, each with the
        channels it holds, and the records it gave a ``setpoint``. With
        ``problems``, or with ``write`` off, nothing was written.
    """
    done = Rewrite()
    texts: dict[Path, str] = {}
    work: _Work | None = None
    try:
        if _address_form_files(facility_dir):
            work = _Work(facility_dir, done)
            texts = work.run()
        if not done.problems:
            texts = _with_setpoints(facility_dir, texts, done)
    except _Stop as stop:
        done.problems.append(str(stop))
    if done.problems:
        done.setpoints = []
        done.conflicts = []
        return done
    if work is not None:
        done.devices = sorted(work.devices)
        done.held = {device: list(work.devices[device]) for device in done.devices}
    done.files = sorted(path.relative_to(facility_dir).as_posix() for path in texts)
    for path in sorted(texts):
        before = path.read_text(encoding="utf-8") if path.is_file() else ""
        gone = _lost_comments(before, texts[path])
        if gone:
            done.lost[path.relative_to(facility_dir).as_posix()] = gone
    if write:
        replace_files(texts)
    return done


def _with_setpoints(facility_dir: Path, texts: dict[Path, str], done: Rewrite) -> dict[Path, str]:
    """*texts* with ``setpoint`` stated on each record of several inputs that lacks it.

    The records are read from the tree as *texts* leave it, so with texts
    pending they are worked out on a copy of the tree that holds them.
    """
    if not texts:
        return _setpoint_texts(facility_dir, done)
    with tempfile.TemporaryDirectory() as scratch:
        copy_dir = Path(scratch) / facility_dir.name
        shutil.copytree(facility_dir, copy_dir, symlinks=True)
        replace_files(
            {copy_dir / path.relative_to(facility_dir): text for path, text in texts.items()}
        )
        more = _setpoint_texts(copy_dir, done)
        return {
            **texts,
            **{facility_dir / path.relative_to(copy_dir): text for path, text in more.items()},
        }


def _setpoint_texts(facility_dir: Path, done: Rewrite) -> dict[Path, str]:
    """Each file's text with ``setpoint`` stated on its records of several inputs that lack it."""
    from osprey_facility.sources import source_wiring_id

    sources, records = _unstated(facility_dir)
    by_file: dict[str, list[UnstatedSetpoint]] = {}
    for record in records:
        by_file.setdefault(record.file, []).append(record)
    fixes_file = source_tree.path("fixes")
    texts: dict[Path, str] = {}
    for rel, held in sorted(by_file.items()):
        doc = _Text(facility_dir / rel, rel)
        expected = copy.deepcopy(doc.data)
        holders: list[tuple[UnstatedSetpoint, Any, dict[str, Any]]] = []
        if rel == fixes_file:
            nodes = _pairs(doc.root).get("fixes", (None, None))[1]
            for record in held:
                if record.fix is None:
                    raise _Stop(
                        f"no file states the inputs of {record.record}; state "
                        f"`{_key_text(record)}` for it by hand"
                    )
                key = "fields" if expected["fixes"][record.fix].get("op") == "set" else "record"
                holder = _pairs(nodes.value[record.fix])[key][1]
                holders.append((record, holder, expected["fixes"][record.fix][key]))
        else:
            wanted = {record.record: record for record in held}
            models = _models_nodes(doc)
            for position, model in enumerate(expected if isinstance(expected, list) else []):
                wiring = model.get("wiring") if isinstance(model, dict) else None
                for at, entry in enumerate(wiring if isinstance(wiring, list) else []):
                    if not isinstance(entry, dict) or INPUTS not in entry:
                        continue
                    wid, _reason = source_wiring_id(
                        str(model.get("name")), entry, sources.channel_nodes
                    )
                    if wid in wanted:
                        node = _pairs(models[position])["wiring"][1].value[at]
                        holders.append((wanted.pop(wid), node, entry))
            for record in wanted.values():
                raise _Stop(
                    f"{rel} does not state the inputs of {record.record} where the tree "
                    f"was read; state `{_key_text(record)}` for it by hand"
                )
        seen: set[int] = set()
        for record, node, stated in holders:
            if id(node) not in seen:
                seen.add(id(node))
                _state_setpoint(doc, node, record)
            stated["setpoint"] = record.address
            said = "no setpoint" if record.address is None else f"setpoint {record.address}"
            done.setpoints.append(f"{rel}: {record.record} states {said}")
            if record.shared_with is not None:
                done.conflicts.append(
                    f"{rel}: wiring {record.record} — `setpoint` names {record.address}, "
                    f"which is the setpoint of record {record.shared_with}"
                )
        texts[doc.path] = doc.checked(expected)
    return texts


def _key_text(record: UnstatedSetpoint) -> str:
    """The line that states a record's setpoint, or that it has none."""
    return f"setpoint: {_in_flow(record.address)}"


def _models_nodes(doc: _Text) -> Sequence[Any]:
    return doc.root.value if isinstance(doc.root, yaml.SequenceNode) else ()


def _scalars(node: Any) -> Iterable[Any]:
    """Every scalar node under a node."""
    if isinstance(node, yaml.ScalarNode):
        yield node
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            yield from _scalars(item)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            yield from _scalars(key)
            yield from _scalars(value)


def _state_setpoint(doc: _Text, holder: Any, record: UnstatedSetpoint) -> None:
    """Write ``setpoint`` into a mapping, after its ``inputs``.

    A mapping on one line takes it behind the inputs; one of a key to a line
    takes a line of its own, under the last line of the inputs.
    """
    text = _key_text(record)
    by_hand = f"state `{text}` for {record.record} by hand"
    if INPUTS not in _pairs(holder):
        # A merge key brings the inputs in from a mapping written elsewhere.
        raise _Stop(
            f"{doc.rel} line {holder.start_mark.line + 1}: `inputs` is not written out here; "
            f"{by_hand}"
        )
    key, value = _pairs(holder)[INPUTS]
    scalars = list(_scalars(value))
    if not scalars or any(scalar.start_mark.index < key.end_mark.index for scalar in scalars):
        # An alias stands for text written elsewhere.
        raise _Stop(
            f"{doc.rel} line {key.start_mark.line + 1}: `inputs` is not written out here; {by_hand}"
        )
    if holder.flow_style:
        if not value.flow_style:
            raise _Stop(f"{doc.rel} line {key.start_mark.line + 1}: {by_hand}")
        doc.insert(value.end_mark.index, f", {text}")
        return
    last = value.end_mark.line if value.flow_style else max(s.end_mark.line for s in scalars)
    ending = "\r\n" if doc.lines[key.start_mark.line].endswith("\r\n") else "\n"
    doc.insert_lines(last + 1, " " * key.start_mark.column + text + ending)


def _comments(text: str) -> list[tuple[int, str]]:
    """Each comment of a YAML text with the number of its line."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        quote = ""
        for at, char in enumerate(line):
            if quote:
                quote = "" if char == quote else quote
            elif char in "'\"" and line[:at].rstrip()[-1:] in ("", ":", "-", "[", "{", ","):
                quote = char
            elif char == "#" and (not at or line[at - 1] in " \t"):
                found.append((number, line[at:].rstrip()))
                break
    return found


def _lost_comments(before: str, after: str) -> list[str]:
    """The comments of a text that its new text does not hold, each with its line."""
    held = Counter(comment for _number, comment in _comments(after))
    lost = []
    for number, comment in _comments(before):
        if held[comment]:
            held[comment] -= 1
        else:
            lost.append(f"line {number}: {comment}")
    return lost


def replace_files(texts: Mapping[Path, str]) -> None:
    """Write each text beside its file, then put each in the file's place.

    A file whose first line ends in CRLF keeps those line ends.
    """
    staged: list[tuple[Path, Path]] = []
    try:
        for path, text in texts.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            beside = path.with_name(f".{path.name}.rewritten")
            first = path.read_bytes().partition(b"\n")[0] if path.is_file() else b""
            newline = "\r\n" if first.endswith(b"\r") else None
            beside.write_text(text, encoding="utf-8", newline=newline)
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
            events = list(yaml.parse(self.text, Loader=yaml.SafeLoader)) if self.text else []
            anchored = any(getattr(event, "anchor", None) is not None for event in events)
        except (yaml.YAMLError, FacilityError) as error:
            raise _Stop(f"{rel} does not read: {' '.join(str(error).split())}") from error
        #: An anchor makes a node's text mean something only where it stands.
        self.anchored = anchored
        #: Per line, the anchors defined on it and the aliases that stand on it.
        self.anchors: dict[int, set[str]] = {}
        self.aliases: dict[int, set[str]] = {}
        for event in events if anchored else []:
            name = getattr(event, "anchor", None)
            if name is not None and event.start_mark is not None:
                held = self.aliases if isinstance(event, yaml.AliasEvent) else self.anchors
                held.setdefault(event.start_mark.line, set()).add(name)
        #: The anchors defined in the text written so far, while records are laid out.
        self.defined: set[str] = set()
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


class _Unshared(yaml.SafeDumper):
    """Writes a value that stands at two places twice, with no anchor and alias.

    A file may state one value at two places by an anchor. A rewritten record
    is written apart from the others, so it states each of its values itself.
    """

    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002
        return True


def _dumped(value: Any) -> str:
    """A value on one line."""
    text: str = yaml.dump(
        value, Dumper=_Unshared, default_flow_style=True, width=1 << 30, sort_keys=False
    )
    return text.strip().removesuffix("...").strip()


def _in_flow(value: Any) -> str:
    """A value on one line as it stands inside a one-line entry.

    A text with a comma or a bracket is written bare at the top of a file and
    in quotes between braces.
    """
    text = _dumped(value)
    if isinstance(value, str) and any(mark in text for mark in ",[]{}"):
        return _dumped([value])[1:-1]
    return text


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
    """One mapping of a file: the lines of each of its keys."""

    def __init__(self, doc: _Text, node: Any, span: tuple[int, int]) -> None:
        self.doc = doc
        self.node = node
        self.pairs = _pairs(node)
        self.block = not node.flow_style
        #: Per key, the comment lines above it and its own lines, without the entry's indent.
        self.above: dict[str, list[str]] = {}
        self.own: dict[str, list[str]] = {}
        #: Per key, the lines of the file its own lines are.
        self.spans: dict[str, range] = {}
        if not self.block:
            return
        column = node.start_mark.column
        firsts = [(name, key.start_mark.line) for name, (key, _value) in self.pairs.items()]
        if [line for _name, line in firsts] != sorted({line for _name, line in firsts}):
            raise _Stop(
                f"{doc.rel} line {span[0] + 1}: a record is not written one key "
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
            self.spans[name] = range(first, last)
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
            # An alias reads only below its anchor, and the anchor's lines may be
            # of a record that joined another: such a value is written out.
            lines = self.spans.get(key, range(0))
            doc = self.doc
            if any(doc.aliases.get(line, set()) - doc.defined for line in lines):
                return None
            for line in lines:
                doc.defined |= doc.anchors.get(line, set())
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
        #: (model, old address) to each layer's entry of it, in file order.
        self.old: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
        #: Each layer's record of a quantity, by the new id, in file order.
        self.stated: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.ids: dict[int, str] = {}
        #: The fixes the rewrite adds: entries stated for an address alone, channels placed.
        self.folded: list[dict[str, Any]] = []
        self.new_fixes: list[dict[str, Any]] = []
        #: Each model's engine, as the first file that states one names it.
        self.engines: dict[str, Any] = {}
        #: (record id, side) to the channels of that side as the fixes leave them.
        self.sides: dict[tuple[str, str], dict[str, Any]] = {}
        #: The (model, address) of each old entry that states a calibration.
        self.calibrated: set[tuple[str, str]] = set()
        #: The file's fixes the rewrite changes, by position; ``None`` for one that goes.
        self.rewritten: dict[int, Any] = {}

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
        if self.new_fixes or self.rewritten:
            try:
                texts[fixes.path] = self._fixes_text(fixes, expected_fixes, whole=False)
            except _Unread:
                # A fix left as it was may state a value by the anchor of one
                # that is rewritten: every fix is written out then.
                self.done.relaid.append(fixes.rel)
                texts[fixes.path] = self._fixes_text(fixes, expected_fixes, whole=True)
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
        engines = self.engines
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
                self.old.setdefault((name, address), []).append((self._layer(files[number]), entry))
                if any(not _names_address(term) for term in entry.get("sum") or []):
                    self.done.problems.append(
                        f"model {name}: an entry of the `sum` of {address} in "
                        f"{files[number].rel} names no address; name the channel it adds, or "
                        "remove the entry"
                    )
                if entry.get("calibration") is not None:
                    self.calibrated.add((name, address))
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
            layer = self._layer(files[number])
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

    @staticmethod
    def _layer(doc: _Text) -> str:
        return "authored" if _authored(doc.rel) else doc.path.parent.name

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
            self.done.relaid.append(doc.rel)
            return self._spliced(doc, plan, copied=False).checked(expected)

    def _spliced(self, doc: _Text, plan: Mapping[int, list[Joined]], *, copied: bool) -> _Text:
        doc.edits = []
        models = doc.root.value if isinstance(doc.root, yaml.SequenceNode) else []
        rewritten: set[int] = set()
        for position in plan:
            _dash, spans = doc.items(
                _pairs(models[position])["wiring"][1], f"the wiring of model {position + 1}"
            )
            rewritten.update(range(spans[0][0], spans[-1][1]))
        # An anchor outside the rewritten records stays where it is.
        doc.defined = {
            name for line, names in doc.anchors.items() if line not in rewritten for name in names
        }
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

        A record takes one fix, and the channels several old records named
        are one record now. The first fix of a record's channels carries what
        every fix of them states, and the others go, their reasons joined
        onto it.

        Returns:
            The file's own fixes as it is to state them; the edits are laid
            on ``doc``, and each fix the rewrite adds is in ``new_fixes``.
        """
        stated = doc.data.get("fixes") if isinstance(doc.data, dict) else None
        fixes: list[Any] = copy.deepcopy(stated) if isinstance(stated, list) else []
        count = len(fixes)
        fixes += self.folded
        #: Per record a fix changes, the fix that carries the change and the others.
        carried: dict[str, dict[str, Any]] = {}
        #: Per record the fixes add, the fix that adds it and each channel's entry.
        added: dict[str, dict[str, Any]] = {}
        alone = self._summed_alone(fixes)
        #: Per fix of ``alone``, the fixes its channel became an input of.
        takers: dict[int, list[Any]] = {}
        #: The fixes of ``alone`` whose ``also`` is on an input.
        placed: set[int] = set()
        times = Counter(
            str(fix.get("id"))
            for fix in fixes[:count]
            if isinstance(fix, dict) and fix.get("kind") == "wiring"
        )
        said: set[str] = set()
        for index, fix in enumerate(fixes):
            if not isinstance(fix, dict) or fix.get("kind") != "wiring":
                continue
            model, _, address = str(fix.get("id")).partition("/")
            op = fix.get("op")
            named = f"fix {index} ({op} wiring {fix.get('id')})"
            if index >= count:
                named = f"model {model}: the entry stated for {address} alone"
            elif times[str(fix.get("id"))] > 1:
                # The earlier build refused them, so none of them was ever applied.
                if str(fix.get("id")) not in said:
                    said.add(str(fix.get("id")))
                    self.done.problems.append(
                        f"{named}: {times[str(fix.get('id'))]} fixes name the wiring record "
                        f"{fix.get('id')}, and a record takes one fix, so the earlier build "
                        "refused them; keep one fix that states all of the change and run again"
                    )
                continue
            if _old_add(fix):
                address = str(fix["record"].get("address", address))
            found = self.where.get((model, address))
            if found is None:
                if _old_add(fix):
                    if alone.get((model, address)) != index:
                        self._add_fix(named, model, fix, carried, added)
                elif is_retired(_stated(fix)) or op != "add":
                    self.done.problems.append(
                        f"{named}: no wiring record of the layers names the address {address}, "
                        f"and a `{op}` fix changes a record the layers state; {_BY_HAND}"
                    )
                continue
            record, side, entry = found
            new_id = self.ids[id(record)]
            if op == "add":
                self.done.problems.append(
                    f"{named}: an `add` fix adds a record no layer states, and a layer wires "
                    f"{address}: it is a channel of the record {new_id}; remove the fix, or "
                    "make it a `set` of that record"
                )
                continue
            fields = fix.get("fields")
            if op == "drop":
                state = self._side(new_id, side)
                position = _at(state, entry)
                if side == INPUTS and len(state["entries"]) > 1:
                    further = ", ".join(str(e.get("address")) for e in state["entries"][1:])
                    self.done.problems.append(
                        f"{named}: the fix drops the setpoint of the record {new_id}, whose "
                        f"quantity {further} set too; say what becomes of them: `set` the "
                        "record's `inputs` to the ones that stay, or `drop` the record"
                    )
                    continue
                del state["origin"][position]
                del state["entries"][position]
                self._carry(carried, new_id, fix)
                continue
            if op != "set" or not isinstance(fields, dict):
                self.done.problems.append(f"{named}: the fix does not read; {_BY_HAND}")
                continue
            if index < count and not self._was_true(named, model, address, fix):
                continue
            if set(fields) - _SET:
                keys = ", ".join(f"`{key}`" for key in sorted(set(fields) - _SET))
                self.done.problems.append(
                    f"{named}: the fix sets {keys}; a `set` of `also`, `calibration`, `slices` "
                    f"or `sum` is rewritten, and what else a record states is part of what "
                    f"the record {new_id} is: state the change as a `set` of that record, or "
                    "as a `drop` of it and an `add` of the record that takes its place"
                )
                continue
            if "slices" in fields and not self._slices_fit(named, model, fix, found):
                continue
            if "sum" in fields and side != INPUTS:
                self.done.problems.append(
                    f"{named}: the fix sets `sum` for {address}, which the record {new_id} "
                    "reads and does not set, so the sum has no setpoint to add to; remove "
                    "`sum` from the fix, or make the channel a setpoint"
                )
                continue
            terms = self._terms(named, model, fields.get("sum"), alone, fixes)
            if terms is None:
                continue
            plan = self._carry(carried, new_id, fix)
            if "slices" in fields:
                plan["fields"]["slices"] = fields["slices"]
            if "calibration" in fields and side == INPUTS:
                plan["fields"]["calibration"] = fields["calibration"]
            if set(fields) & {"also", "sum"} or (side == READS and "calibration" in fields):
                state = self._side(new_id, side)
                position = _at(state, entry)
                target = state["entries"][position]
                if "also" in fields:
                    target["also"] = list(fields["also"])
                if side == READS and "calibration" in fields:
                    target["calibration"] = fields["calibration"]
                if "sum" in fields:
                    # The sum is the setpoint's whole list of further inputs.
                    plan["summed"] = True
                    state["entries"][position + 1 :] = [item for item, _source in terms]
                    state["origin"][position + 1 :] = [item for item, _source in terms]
                    for item, source in terms:
                        for name in (item["address"], item.get("weight")):
                            if isinstance(name, str) and (model, name) in alone:
                                takers.setdefault(alone[(model, name)], []).append(plan["fix"])
                        if source is not None:
                            placed.add(source)
        drop: list[int] = []
        changed: set[int] = set()
        for new_id, plan in carried.items():
            fix = plan["fix"]
            layers = self.stated[new_id]
            if "calibration" in plan["fields"]:
                self._keep_read_calibrations(new_id, plan["fields"]["calibration"])
            new_fields: dict[str, Any] = {
                key: plan["fields"][key]
                for key in ("calibration", "slices")
                if key in plan["fields"]
            }
            left = False
            for side in (INPUTS, READS):
                changed_side = self.sides.get((new_id, side))
                if changed_side is not None:
                    new_fields[side] = changed_side["entries"]
                left = left or bool(
                    changed_side["entries"]
                    if changed_side is not None
                    else any(held.get(side) for _layer, held in layers)
                )
            on = self._on(new_fields.get(INPUTS) or [])
            if on is not None and not any("on" in held for _layer, held in layers):
                new_fields["on"] = on
            summed = new_fields.get(INPUTS) or []
            if (
                plan.get("summed")
                and len(summed) > 1
                and not any("setpoint" in held for _layer, held in layers)
            ):
                # The summing setpoint stays the quantity's own, as in a joined record.
                new_fields["setpoint"] = summed[0]["address"]
            for key in ("fields", "record", "was"):
                fix.pop(key, None)
            fix["id"] = new_id
            # A record every channel of which is dropped is dropped whole.
            fix["op"] = "set" if left else "drop"
            if left:
                _put_after(fix, "id", "fields", new_fields)
                # The build holds a fix to what each layer states of every field it sets.
                was = {
                    key: {
                        layer: copy.deepcopy(held[key])
                        for layer, held in layers
                        if (held.get(key) if key in (INPUTS, READS) else key in held)
                    }
                    for key in new_fields
                }
                if any(was.values()):
                    _put_after(fix, "fields", "was", {k: v for k, v in was.items() if v})
            changed.add(_position(fixes, fix))
            for other in plan["others"]:
                self._why(fix, other)
                drop.append(_position(fixes, other))
        for group in added.values():
            fix = group["fix"]
            model = group["model"]
            lent = sorted(
                {
                    alone[(model, name)]: None
                    for entry in group["entries"]
                    for name in _summed(entry.get("sum"))
                    if (model, name) in alone
                }
            )
            joining: Joining = join_channels(
                model,
                [*group["entries"], *(_add_entry(fixes[index]) for index in lent)],
                self.channels,
                reads_unconverted=self.engines.get(model) in _READS_UNCONVERTED,
            )
            if joining.problems or len(joining.records) != 1:
                self.done.problems += [
                    f"{group['named']}: {problem}"
                    for problem in joining.problems
                    or ["the `add` fixes of one quantity do not join into one record"]
                ]
                continue
            joined = joining.records[0]
            fix["id"] = joined.id
            fix["record"] = joined.record
            changed.add(_position(fixes, fix))
            inputs = {str(item.get("address")) for item in joined.record.get(INPUTS, [])[1:]}
            for index in lent:
                takers.setdefault(index, []).append(fix)
                if _add_entry(fixes[index])["address"] in inputs:
                    placed.add(index)
            for other in group["others"]:
                self._why(fix, other)
                drop.append(_position(fixes, other))
        for (_model, address), index in alone.items():
            fix = fixes[index]
            named = f"fix {index} (add wiring {fix.get('id')})"
            more = sorted(set(fix["record"]) - {"address", "also"})
            if more:
                stated_more = ", ".join(f"`{key}`" for key in more)
                self.done.problems.append(
                    f"{named}: the fix wires {address}, which a `sum` names, and states "
                    f"{stated_more}; "
                    "an input of a record states its `address`, `weight` and `also` and no "
                    f"more; {_BY_HAND}"
                )
            elif fix["record"].get("also") and index not in placed:
                self.done.problems.append(
                    f"{named}: the fix states `also` for {address}, which a `sum` names, and "
                    "no fix sets that sum, so the rewrite has no entry of a fix to put the "
                    "further addresses on; state them on that input by a `set` of the "
                    "record's `inputs`"
                )
            for taker in takers.get(index, []):
                self._why(taker, fix)
            drop.append(index)
        if self.done.problems:
            return fixes
        self.rewritten = {
            index: None if index in drop else fixes[index]
            for index in sorted(changed | set(drop))
            if index < count
        }
        self.new_fixes += [
            fix for index, fix in enumerate(fixes) if index >= count and index not in drop
        ]
        return [fix for index, fix in enumerate(fixes[:count]) if index not in drop]

    def _fixes_text(self, doc: _Text, expected_fixes: list[Any], *, whole: bool) -> str:
        """The fixes file with each rewritten fix in the place of the old one.

        Args:
            doc: The fixes file.
            expected_fixes: The file's own fixes as it is to state them.
            whole: Whether every fix the file keeps is written out, and not
                only those the rewrite changed.
        """
        doc.edits = []
        expected = copy.deepcopy(doc.data) if isinstance(doc.data, dict) else {}
        expected["fixes"] = [*expected_fixes, *self.new_fixes]
        if self.rewritten:
            listed = _pairs(doc.root)["fixes"][1]
            dash, spans = doc.items(listed, "the list of fixes")
            doc.defined = set()
            kept = iter(expected_fixes)
            for index, span in enumerate(spans):
                fix = None if self.rewritten.get(index, True) is None else next(kept)
                if fix is None:
                    doc.replace_lines(span[0], span[1], "")
                elif whole:
                    doc.replace_lines(span[0], span[1], _item_text(fix, dash))
                elif index in self.rewritten:
                    old = doc.data["fixes"][index]
                    text = _fix_text(doc, listed.value[index], span, old, fix, dash)
                    doc.replace_lines(span[0], span[1], text)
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
        carried: dict[str, dict[str, Any]],
        added: dict[str, dict[str, Any]],
    ) -> None:
        """Take in an ``add`` fix whose record is one channel's entry.

        Where a layer states the channel's quantity a read is added to that
        record: the fix becomes a ``set`` of its ``reads``. Where none does,
        the fix adds the quantity's record, with the channels of every other
        ``add`` fix of the quantity.
        """
        entry = _add_entry(fix)
        address = str(entry["address"])
        if self._node(address) is None:
            self.done.problems.append(
                f"{named}: the channel {address} it wires is on no device or place, so the "
                "record it adds has no node; place the channel and run again"
            )
            return
        joined = join_channels(model, [entry], self.channels).records[0]
        if joined.id not in self.stated:
            group = added.setdefault(
                joined.id, {"fix": fix, "model": model, "named": named, "entries": [], "others": []}
            )
            group["entries"].append(entry)
            if group["fix"] is not fix:
                group["others"].append(fix)
            return
        if not joined.record.get(READS):
            self.done.problems.append(
                f"{named}: an `add` fix adds a whole record, and the layers already state the "
                f"record {joined.id} that {address} is a channel of; state the channel under "
                f"`{INPUTS}` of that record and remove the fix"
            )
            return
        item = dict(joined.record[READS][0])
        if "calibration" in joined.record:
            item["calibration"] = joined.record["calibration"]
        state = self._side(joined.id, READS)
        state["entries"].append(item)
        state["origin"].append(item)
        self._carry(carried, joined.id, fix)

    def _on(self, inputs: list[Any]) -> dict[str, Any] | None:
        """The node of a record's setpoint where a further input is on another node.

        A record whose channels are on two nodes states the one whose
        quantity it is, and a sum is a quantity of its setpoint's node.
        """
        names = [
            name
            for item in inputs
            for name in (item.get("address"), item.get("weight"))
            if isinstance(name, str)
        ]
        nodes = [self._node(name) for name in names]
        if not nodes or nodes[0] is None or all(node in (None, nodes[0]) for node in nodes):
            return None
        if names[0] in self.placed:
            return {"device": self.placed[names[0]]}
        on: dict[str, Any] = copy.deepcopy(self.channels[names[0]]["on"])
        return on

    def _was_true(self, named: str, model: str, address: str, fix: Mapping[str, Any]) -> bool:
        """Whether a ``set`` fix states what each layer holds of every field it sets.

        The earlier build held a fix to that and refused one that was stale.
        The rewrite writes the ``was`` of the record the fix becomes, which
        is true of a fix only where its own ``was`` was.
        """
        current: dict[str, dict[str, Any]] = {}
        for key in fix["fields"]:
            layers = {
                layer: _as_held(key, entry[key])
                for layer, entry in self.old.get((model, address), [])
                if key in entry
            }
            if layers:
                current[key] = layers
        was = fix.get("was")
        if was is None and not current:
            return True
        if isinstance(was, dict) and all(isinstance(held, dict) for held in was.values()):
            stated = {
                key: {layer: _as_held(key, value) for layer, value in held.items()}
                for key, held in was.items()
            }
            if stated == current:
                return True
        state = "is missing" if was is None else "does not match the layers"
        now = f"`was: {_dumped(current)}`" if current else "no `was`"
        self.done.problems.append(
            f"{named}: `was` {state}, so the earlier build refused the fix as stale and it "
            f"was never applied; the layers hold {now} for what it sets: look at what they "
            "state now, correct the fix and run again"
        )
        return False

    def _summed_alone(self, fixes: list[Any]) -> dict[tuple[str, str], int]:
        """The ``add`` fixes that wire an input or a weight of a sum and name no quantity.

        The earlier form wired each of them by a record of its own. They are
        channels of the record that sums them now, so such a fix goes.

        Returns:
            The position of each such fix, by model and address.
        """
        summed: set[tuple[str, str]] = set()
        for new_id, layers in self.stated.items():
            model = new_id.partition("/")[0]
            for _layer, record in layers:
                for number, item in enumerate(record.get(INPUTS, [])):
                    names = [item.get("weight"), item.get("address") if number else None]
                    summed.update((model, name) for name in names if isinstance(name, str))
        for fix in fixes:
            if isinstance(fix, dict) and fix.get("kind") == "wiring":
                model = str(fix.get("id")).partition("/")[0]
                body = _stated(fix)
                names = _summed(body.get("sum") if isinstance(body, dict) else None)
                summed.update((model, name) for name in names)
        alone: dict[tuple[str, str], int] = {}
        for index, fix in enumerate(fixes):
            if not _old_add(fix):
                continue
            entry = _add_entry(fix)
            key = (str(fix.get("id")).partition("/")[0], str(entry["address"]))
            if (
                key in summed
                and key not in self.where
                and not names_quantity(entry)
                and "sum" not in entry
            ):
                alone.setdefault(key, index)
        return alone

    def _terms(
        self,
        named: str,
        model: str,
        stated: Any,
        alone: Mapping[tuple[str, str], int],
        fixes: list[Any],
    ) -> list[tuple[dict[str, Any], int | None]] | None:
        """The inputs a fix's ``sum`` states, each with the fix that wired its address alone.

        An input takes the ``also`` of the fix that wired it. ``None`` where
        the sum does not read, which is then a problem.
        """
        terms: list[tuple[dict[str, Any], int | None]] = []
        for term in stated if isinstance(stated, list) else [] if stated is None else [None]:
            address = term.get("address") if isinstance(term, dict) else None
            if not _names_address(term) or set(term) - {"address", "weight"}:
                self.done.problems.append(
                    f"{named}: an entry of `sum` is not an `address` with an optional `weight`; "
                    f"{_BY_HAND}"
                )
                return None
            address = str(address)
            item: dict[str, Any] = {"address": address}
            if term.get("weight") is not None:
                item["weight"] = term["weight"]
            source = alone.get((model, address))
            also = fixes[source]["record"].get("also") if source is not None else None
            if also:
                item["also"] = list(also)
            terms.append((item, source))
        return terms

    def _slices_fit(
        self,
        named: str,
        model: str,
        fix: Mapping[str, Any],
        found: tuple[dict[str, Any], str, dict[str, Any]],
    ) -> bool:
        """Whether a fix's ``slices`` can be the slices of the record its channel is in.

        A record states one list of slices for all its channels, and its id
        names their elements. A fix of the setpoint states the record's: an
        engine that pairs a readback with its setpoint served the readback
        from the setpoint's slices. A fix of a read states the record's only
        where the read is the record's one channel.
        """
        record, side, entry = found
        new_id = self.ids[id(record)]
        address = str(entry.get("address"))
        slices = fix["fields"]["slices"]
        ours = _slice_elements(record.get("slices")) or []
        theirs = _slice_elements(slices) or []
        if theirs != ours and sorted(map(str, theirs)) == sorted(map(str, ours)):
            self.done.problems.append(
                f"{named}: the fix sets `slices` that name the elements of the record {new_id} "
                "in another order, and the order of a record's slices is part of what the "
                f"record is; state them in the record's order ({', '.join(map(str, ours))})"
            )
            return False
        if not isinstance(slices, list) or theirs != ours:
            self.done.problems.append(
                f"{named}: the fix sets `slices` that name other elements than the record "
                f"{new_id} does, and a record's id names its elements; state the change as a "
                "`drop` of that record and an `add` of the record on the new elements"
            )
            return False
        others = [
            str(item.get("address"))
            for held in (INPUTS, READS)
            for item in record.get(held, [])
            if item is not entry
        ]
        unpaired = self.engines.get(model) in _READS_UNCONVERTED
        if (
            others
            and (side == READS or unpaired)
            and _canonical(slices) != _canonical(record.get("slices"))
        ):
            why = (
                f"the {self.engines.get(model)} engine served each channel from its own slices"
                if side == INPUTS
                else "a read is served from the slices of its record"
            )
            self.done.problems.append(
                f"{named}: the fix sets `slices` for {address} alone, and it is one channel of "
                f"the record {new_id} beside {', '.join(others)}: a record states one list of "
                f"slices, and {why}; decide whether the slices are the record's (`set` them on "
                f"{new_id}) or remove the fix"
            )
            return False
        return True

    def _keep_read_calibrations(self, new_id: str, calibration: Any) -> None:
        """Keep each read on its own calibration where a fix changes the setpoint's.

        A read that stated the calibration of its setpoint states none in the
        joined record. The fix was of the setpoint's entry alone, so the read
        states the calibration it had.
        """
        model = new_id.partition("/")[0]
        for _layer, held in self.stated[new_id]:
            before = held.get("calibration")
            if before is None or _canonical(before) == _canonical(calibration):
                continue
            state = self.sides.get((new_id, READS))
            for read in held.get(READS) or []:
                if (
                    "calibration" in read
                    or (model, str(read.get("address"))) not in self.calibrated
                ):
                    continue
                state = state or self._side(new_id, READS)
                found = [origin.get("address") == read.get("address") for origin in state["origin"]]
                if any(found) and "calibration" not in state["entries"][found.index(True)]:
                    state["entries"][found.index(True)]["calibration"] = copy.deepcopy(before)

    def _side(self, new_id: str, side: str) -> dict[str, Any]:
        """The channels of one side of a record as the fixes so far leave them.

        ``entries`` is the list a fix is to state and ``origin`` the layers'
        entry each of them came from, by which a fix finds its channel.
        """
        state = self.sides.get((new_id, side))
        if state is None:
            # Two layers may state one channel: a fix states it once.
            by_address = {
                str(e.get("address")): e
                for _layer, held in reversed(self.stated[new_id])
                for e in reversed(held.get(side) or [])
            }
            joined = list(reversed(by_address.values()))
            state = self.sides[(new_id, side)] = {
                "entries": copy.deepcopy(joined),
                "origin": list(joined),
            }
        return state

    @staticmethod
    def _carry(carried: dict[str, dict[str, Any]], new_id: str, fix: Any) -> dict[str, Any]:
        """The one fix of a record: the first that changes it carries the others' changes."""
        plan = carried.setdefault(new_id, {"fix": fix, "fields": {}, "others": []})
        if plan["fix"] is not fix and all(other is not fix for other in plan["others"]):
            plan["others"].append(fix)
        return plan

    @staticmethod
    def _why(first: Any, fix: Any) -> None:
        """Join a fix's reason onto the fix that carries its change."""
        if str(fix.get("why")) not in str(first.get("why")):
            first["why"] = f"{first.get('why')} {fix.get('why')}"


def _at(state: Mapping[str, Any], entry: Mapping[str, Any]) -> int:
    """Where a side holds the channel of a layer's entry."""
    found = [origin.get("address") == entry.get("address") for origin in state["origin"]]
    return found.index(True)


def _names_address(term: Any) -> bool:
    """Whether an entry of a ``sum`` names the channel it adds."""
    return (
        isinstance(term, Mapping) and isinstance(term.get("address"), str) and bool(term["address"])
    )


def _as_held(key: str, value: Any) -> Any:
    """A field's value as the earlier build compared it with a fix's ``was``."""
    if key == "also" and isinstance(value, list):
        return sorted(value, key=str)
    if key == "slices" and isinstance(value, list):
        return [{"weight": 1.0, **part} if isinstance(part, Mapping) else part for part in value]
    return value


def _fix_text(doc: _Text, node: Any, span: tuple[int, int], old: Any, fix: Any, dash: int) -> str:
    """A rewritten fix, each key that states what it stated as the file wrote it.

    A comment above a key the fix still states stays above it, and one
    behind a one-line value stays behind the key. A comment inside a value
    the rewrite changes is not kept.
    """
    entry = _Entry(doc, node, span)
    if not entry.block or not isinstance(old, dict):
        return _item_text(fix, dash)
    lines: list[str] = []
    for key, value in fix.items():
        if lines:
            lines.extend(entry.above.get(key, []))
        own = entry.key_lines(key) if key in old and old[key] == value else None
        if own is None:
            lines.append(f"{key}: {_dumped(value)}{entry.comment(key)}\n")
        else:
            lines.extend(own)
    indent = " " * dash
    return "".join(
        (f"{indent}{'- ' if not number else '  '}{line}" if line.strip() else "\n")
        for number, line in enumerate(lines)
    )


def _old_add(fix: Any) -> bool:
    """Whether a fix adds a wiring record in the form of one channel's entry.

    Such a record states no ``inputs``, ``reads`` or ``on``; its address is
    its own ``address`` or, where it states none, the one the fix's id names.
    """
    if not isinstance(fix, dict) or fix.get("kind") != "wiring" or fix.get("op") != "add":
        return False
    record = fix.get("record")
    return isinstance(record, dict) and not any(key in record for key in (INPUTS, READS, "on"))


def _add_entry(fix: Mapping[str, Any]) -> dict[str, Any]:
    """The channel entry an ``add`` fix of the earlier form states."""
    return {"address": str(fix.get("id")).partition("/")[2], **fix["record"]}


def _summed(stated: Any) -> list[str]:
    """The addresses a ``sum`` names: each entry's ``address`` and a ``weight`` that is one."""
    return [
        name
        for term in (stated if isinstance(stated, list) else [])
        if isinstance(term, dict)
        for name in (term.get("address"), term.get("weight"))
        if isinstance(name, str)
    ]


def _slice_elements(slices: Any) -> list[Any] | None:
    """The element each slice names, in order; ``None`` for no list of slices."""
    if not isinstance(slices, list):
        return None
    return [part.get("element") if isinstance(part, Mapping) else part for part in slices]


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
                parts.append(f"{key}: {text if text is not None else _in_flow(value)}")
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
        lines += [f"stated in {Path(name) / line}" for line in done.setpoints]
        lines += [
            f"the build will stop with wiring-conflict at {Path(name) / line}; "
            "settle the two records by hand"
            for line in done.conflicts
        ]
        lines += [
            f"added device {device} for {', '.join(done.held.get(device, []))}; "
            "rename it in records/devices.yaml where the facility has a better name"
            for device in done.devices
        ]
        lines += [
            f"wrote the rewritten records of {Path(name) / rel} out anew: the copied text did "
            "not read back; look for a comment inside one of them that is gone"
            for rel in done.relaid
        ]
        lines += [
            f"comment not kept, {Path(name) / rel} {comment}"
            for rel, comments in done.lost.items()
            for comment in comments
        ]
        lines += [f"not rewritten: {problem}" for problem in done.problems]
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        failed = failed or bool(done.problems)
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
