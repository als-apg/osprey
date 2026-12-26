"""Every entry answers on a repository holding a file that breaks its reader, and names it.

A file with a date no calendar has, a ``!!bool``, ``!!int`` or ``!!timestamp``
value that cannot be read, a path with a NUL in it or a block that merges itself
is for its reader to report; so is a list where a mapping belongs. A file behind a
link is one no entry writes. A file that breaks may also be written in an
encoding or a YAML style its keys are rarely written in. An entry that
raises on one blocks every command with a sentence that does not say what to
repair, one that never returns hangs them, and one that says nothing leaves the
repository half upgraded under a stamp that calls it done. Each automatic and
guided entry of both ledgers runs here on each of its own examples, and on the
tree its step makes of them, with every such fault laid in turn. It has to

- answer, or refuse with a sentence that names the file;
- change no file but the broken one in a way the healthy tree does not justify;
- name the broken file, itself or through its by-hand twin, when the file still
  holds the text of what the entry looks for, or when another file's change
  waited on it. What no entry can name stands in :data:`NOT_NAMED`, with why.

The entries are read from the ledgers, so an entry added later is covered as it
is. The faults go where the readers look: into every place of every YAML file of
the examples, and into a file at every path a ``files`` glob of the row names.
"""

from __future__ import annotations

import re
import shutil
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from textwrap import indent
from typing import Any, NamedTuple

import pytest
import yaml

from osprey.upgrade.pending import EntryCodeError, entry_answer
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    LedgerEntry,
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
)

#: Seconds one entry may take over every file with one fault. Far above what any
#: needs, so that only a walk without an end reaches it.
_LIMIT_S = 120

_ROWS = {"facility": FACILITY_ENTRIES, "deployment": DEPLOYMENT_ENTRIES}
_TAG = "tag:yaml.org,2002:"


#: Every entry that runs code; what is wrong with a folder is the ledger check's to say.
ENTRIES = [
    entry
    for row, directory in _ROWS.items()
    for entry in load_ledger(directory, row)[0]
    if entry.kind != "notice"
]

#: The guided entries that list what a step left, where none is the step's slug with
#: ``-by-hand`` behind it.
_TWINS = {
    "scenario-errors-address-keys": ("scenario-errors-by-location",),
    "scenario-servers-and-selections": (
        "stopped-servers",
        "scenario-selection-place-or-group",
        "scenario-start-set",
    ),
    "amsc-i2-stock-block": ("amsc-i2-to-amsc-mag",),
}


class NotNamed(NamedTuple):
    """A file nothing names although it broke: whose silence, on which fault, and why."""

    slug: str
    example: str
    file: str
    why: str
    #: The key or list position whose value is broken, or empty for any place.
    at: str = ""
    #: The one fault this holds for, or empty for any.
    fault: str = ""


_NO_DEVICE = (
    "the file states nothing retired: the step only adds a device to it, and the by-hand entry "
    "names the wiring record that waits for the device"
)
_NO_CLAIM = (
    "every rule file it claims is moved or named; a claim that stays in the build's file is of a "
    "file that is gone, and no build reads it"
)
_NO_MEMBER = (
    "a mapping is the current form, keyed by the members that see the app; the build names a "
    "member it does not know"
)
_NO_WORD = (
    "an address with a list behind it reads as an unknown fault word with its channels, which "
    "is the current form; the build names the word"
)
NOT_NAMED = (
    NotNamed(
        "channel-faults-by-word",
        "unknown-word",
        "simulation/scenarios/jammed.yaml",
        _NO_WORD,
        at="SR:DIAG:BPM:01:POSITION:X",
    ),
    NotNamed(
        "channel-faults-by-word-by-hand",
        "unknown-word",
        "simulation/scenarios/jammed.yaml",
        _NO_WORD,
        at="SR:DIAG:BPM:01:POSITION:X",
    ),
    NotNamed(
        "wiring-per-quantity", "one-file", "records/channels.yaml", _NO_DEVICE, fault="linked"
    ),
    NotNamed("wiring-per-quantity", "one-file", "records/devices.yaml", _NO_DEVICE, fault="linked"),
    NotNamed(
        "rule-files-to-agent-rules",
        "*",
        "build/config.yml",
        _NO_CLAIM,
        fault="linked",
    ),
    NotNamed(
        "rule-files-to-agent-rules",
        "*",
        "build/config.yml",
        _NO_CLAIM,
        fault="self-merging-block",
    ),
    NotNamed(
        "rule-files-to-agent-rules",
        "moved",
        "build/ring-logbook/config.yml",
        _NO_CLAIM,
        fault="linked",
    ),
    NotNamed(
        "rule-files-to-agent-rules",
        "moved",
        "build/ring-logbook/config.yml",
        _NO_CLAIM,
        fault="self-merging-block",
    ),
    NotNamed("rule-files-to-agent-rules", "*", "build/config.yml", _NO_CLAIM, fault="merged-in"),
    NotNamed(
        "rule-files-to-agent-rules",
        "moved",
        "build/ring-logbook/config.yml",
        _NO_CLAIM,
        fault="merged-in",
    ),
    NotNamed(
        "drop-tolerated-keys",
        "shipped-comment",
        "profile.yml",
        "the profile states none of the retired keys: the comment it ships about them has no reader",
    ),
    NotNamed(
        "app-lines-to-shown",
        "left-layers-beneath",
        "profile.yml",
        _NO_MEMBER,
        at="panel_hidden",
        fault="in-a-mapping",
    ),
    NotNamed(
        "app-lines-to-shown",
        "every-render",
        "profiles/lab.yml",
        _NO_MEMBER,
        at="access",
        fault="in-a-mapping",
    ),
    NotNamed(
        "app-lines-to-shown",
        "excluded-over-a-base",
        "site/base.yml",
        _NO_MEMBER,
        at="panel_hidden",
        fault="in-a-mapping",
    ),
    NotNamed(
        "app-lines-to-shown",
        "excluded-and-listed-again",
        "site/base.yml",
        _NO_MEMBER,
        at="panel_hidden",
        fault="in-a-mapping",
    ),
    NotNamed(
        "app-lines-to-shown-by-hand",
        "*",
        "profile.yml",
        _NO_MEMBER,
        at="panel_hidden",
        fault="in-a-mapping",
    ),
    NotNamed(
        "writes-enabled-to-writes-by-hand",
        "alias",
        "profile.yml",
        "the block merges itself in place of `x-machine`, whose retired key no block then takes",
        at="<<",
    ),
)

# --- the faults --------------------------------------------------------------------------


class Laid(NamedTuple):
    """One file with one fault in it."""

    data: bytes
    #: The key or list position whose value is broken; ``/`` for the whole document.
    at: str
    #: Whether every key and value the file held still stands in it.
    holds: bool
    #: Whether the value laid is one a reader may take, so that the file says something else.
    readable: bool = False


def _scalar(tag: str, value: str) -> Callable[[], yaml.Node]:
    return lambda: yaml.ScalarNode(_TAG + tag, value)


def _sequence(*items: yaml.Node) -> yaml.Node:
    return yaml.SequenceNode(f"{_TAG}seq", list(items))


def _mapping(*values: yaml.Node) -> yaml.Node:
    return yaml.MappingNode(f"{_TAG}map", [(_scalar("str", "x-wrong")(), v) for v in values])


#: The values that stop a file from loading, each as a fresh node.
_UNLOADABLE = {
    "impossible-date": _scalar("timestamp", "2026-13-45"),
    "unreadable-timestamp": _scalar("timestamp", "foo"),
    "unreadable-bool": _scalar("bool", "foo"),
    "unreadable-int": _scalar("int", "foo"),
    "empty-int": _scalar("int", ""),
}
#: Every value laid beside and in the place of a file's own; the last loads, and no
#: path can hold it.
_VALUES = {**_UNLOADABLE, "nul-in-a-path": _scalar("str", "a\0b")}
_SELF_MERGE = "self-merging-block"

#: The values of another kind than the one a place held. The first two keep it inside.
_SHAPES: dict[str, Callable[[yaml.Node], yaml.Node | None]] = {
    "in-a-list": lambda old: None if isinstance(old, yaml.SequenceNode) else _sequence(old),
    "in-a-mapping": lambda old: None if isinstance(old, yaml.MappingNode) else _mapping(old),
    "no-list": lambda old: None if isinstance(old, yaml.SequenceNode) else _sequence(),
    "no-mapping": lambda old: None if isinstance(old, yaml.MappingNode) else _mapping(),
    "text": lambda old: _scalar("str", "x-wrong")() if _collects(old) else None,
    "number": lambda _old: _scalar("int", "5")(),
    "nothing": lambda _old: _scalar("null", "")(),
}
#: Lines that end any file and leave all it held in place.
_TAILS = {
    "no-yaml": b"x-extra: [\n",
    "no-utf8": "x-extra: Z\u00fcrich\n".encode("latin-1"),
    # PyYAML raises what ``chr`` does: an OverflowError before Python 3.13, a ValueError since.
    "impossible-character": b'x-extra: "\\UFFFFFFFF"\n',
}


def _in_braces(document: yaml.MappingNode) -> str:
    """*document* as one line in braces that never close."""
    nodes = _nodes(document)
    for node in nodes:
        node.flow_style = True
    line = yaml.serialize(document, allow_unicode=True, width=float("inf")).strip()
    return f"{line[:-1]}, x-extra: [\n"


def _with_another_key_first(document: yaml.MappingNode) -> str:
    first = _scalar("str", "x-first")(), _scalar("int", "1")()
    return _in_braces(yaml.MappingNode(document.tag, [first, *document.value]))


def _with_aliases(document: yaml.MappingNode) -> str:
    """*document* with each block under one key at the top, and an alias where it belongs."""
    blocks = [node for node in _nodes(document)[:0:-1] if node.value]
    shared = _scalar("str", "x-shared")(), _sequence(*blocks)
    return f"{_block(yaml.MappingNode(document.tag, [shared, *document.value]))}x-extra: [\n"


#: A key at the start of a line, behind the markers of the lists it stands in.
_KEY = re.compile(r"""^( *(?:- )*)((?:[\w.<][^\s:]*|"[^"]*"|'[^']*')):(?= |$)""", re.MULTILINE)


def _with_question_marks(document: yaml.MappingNode) -> str:
    """*document* with each key behind a ``?`` and its value on the next line."""

    def spelled(key: re.Match[str]) -> str:
        return f"{key[1]}? {key[2]}\n{key[1].replace('-', ' ')}:"

    return f"{_KEY.sub(spelled, _block(document))}x-extra: [\n"


def _block(document: yaml.Node) -> str:
    return _text(document).decode("utf-8")


#: A whole file as a person may write it, and broken: no reader takes one of these.
_SPELLINGS: dict[str, Callable[[yaml.MappingNode], bytes]] = {
    "utf-16": lambda document: _block(document).encode("utf-16"),
    "utf-16-without-a-mark": lambda document: _block(document).encode("utf-16-be"),
    "byte-order-mark": lambda document: f"\ufeff{_block(document)}x-extra: [\n".encode(),
    "indented": lambda document: indent(f"{_block(document)}x-extra: [\n", "  ").encode(),
    "braces": lambda document: _in_braces(document).encode(),
    "braces-behind-the-marker": lambda document: f"--- {_in_braces(document)}".encode(),
    "braces-below-the-marker": lambda document: f"---\n{_in_braces(document)}".encode(),
    "braces-with-another-key-first": lambda document: _with_another_key_first(document).encode(),
    "question-marks": lambda document: _with_question_marks(document).encode(),
    "aliases": lambda document: _with_aliases(document).encode(),
}

#: A healthy file with a tab only the fast YAML scanner takes, as the build does.
_TAB = "tab"
#: A healthy file with everything one block holds in a mapping it merges in.
_MERGE = "merged-in"
#: A healthy file reached through a link that leads out of the repository.
_LINKED = "linked"

FAULTS = [*_VALUES, _SELF_MERGE, *_SHAPES, *_TAILS, *_SPELLINGS, _TAB, _MERGE, _LINKED]


def _readable(fault: str, old: yaml.Node) -> bool:
    """Whether *fault* in the place of *old* is a value its reader may take."""
    return fault in ("nul-in-a-path", "nothing", "text") or (
        fault == "number" and not _collects(old)
    )


def _collects(node: yaml.Node) -> bool:
    return isinstance(node, yaml.CollectionNode)


def _nodes(document: yaml.Node | None) -> list[yaml.Node]:
    """Every collection of the composed *document*, each once, in file order."""
    found: dict[int, yaml.Node] = {}
    waiting = [document] if isinstance(document, yaml.CollectionNode) else []
    while waiting:
        node = waiting.pop(0)
        if id(node) in found:
            continue
        found[id(node)] = node
        pairs = isinstance(node, yaml.MappingNode)
        children = [part for item in node.value for part in (item if pairs else (item,))]
        waiting.extend(child for child in children if isinstance(child, yaml.CollectionNode))
    return list(found.values())


def _places(document: yaml.Node) -> Iterator[tuple[str, yaml.Node, Callable[[yaml.Node], Any]]]:
    """Every value inside *document*: where it stands, itself, and what lays another there."""
    for node in _nodes(document):
        whole = node.value
        for index, item in enumerate(whole):
            pair = isinstance(node, yaml.MappingNode)

            def lay(value: yaml.Node, node=node, whole=whole, index=index, pair=pair) -> None:
                laid = (whole[index][0], value) if pair else value
                node.value = [*whole[:index], laid, *whole[index + 1 :]]

            yield (
                str(getattr(item[0], "value", "")) if pair else str(index),
                (item[1] if pair else item),
                lay,
            )
            node.value = whole


def _broken(text: str, fault: str) -> Iterator[Laid]:
    """*text* with *fault* in one place, once for each place it is laid in.

    A value goes beside those of the outermost mapping, and in the place of
    those the document states: a NUL and a value of another kind of each in
    turn, any other of every fifth, since it stops the whole file from loading
    wherever it stands. The merge goes into each mapping, which then merges
    itself, or the outermost block it lies in.
    """
    if fault == _LINKED:
        yield Laid(text.encode("utf-8"), "/", True)
        return
    if fault in _TAILS:
        yield Laid(text.encode("utf-8").rstrip(b"\n") + b"\n" + _TAILS[fault], "/", True)
        return
    document = _composed(text)
    if document is None:
        return
    if fault == _TAB:
        yield Laid(_text(document).rstrip(b"\n") + b"\t# x\n", "/", True)
        return
    if fault == _MERGE:
        for node in _nodes(document):
            if isinstance(node, yaml.MappingNode) and node.value:
                whole = node.value
                merge = yaml.ScalarNode(f"{_TAG}merge", "<<")
                node.value = [(merge, yaml.MappingNode(node.tag, whole))]
                yield Laid(_text(document), str(whole[0][0].value), True)
                node.value = whole
        return
    if fault in _SPELLINGS:
        if isinstance(document, yaml.MappingNode):
            yield Laid(_SPELLINGS[fault](document), "/", True)
        return
    if fault == _SELF_MERGE:
        for node in _nodes(document):
            whole = node.value
            for merged in (node, document) if isinstance(node, yaml.MappingNode) else ():
                node.value = [*whole, (yaml.ScalarNode(f"{_TAG}merge", "<<"), merged)]
                # A list merges its records into one of them, which then states more.
                more = isinstance(merged, yaml.SequenceNode)
                yield Laid(_text(document), "<<", not more, more)
            node.value = whole
        return
    if fault in _SHAPES:
        shape, holds = _SHAPES[fault], fault.startswith("in-a-")
        if (value := shape(document)) is not None:
            yield Laid(_text(value), "/", holds, _readable(fault, document))
        for at, old, lay in _places(document):
            if (value := shape(old)) is not None:
                lay(value)
                yield Laid(_text(document), at, holds, _readable(fault, old))
        return
    value = _VALUES[fault]()
    if isinstance(document, yaml.MappingNode):
        whole = document.value
        document.value = [*whole, (yaml.ScalarNode(f"{_TAG}str", "x-extra"), value)]
        yield Laid(_text(document), "x-extra", True, _readable(fault, value))
        document.value = whole
    unloadable = list(_UNLOADABLE)
    step = 1 if fault not in unloadable else len(unloadable)
    first = 0 if step == 1 else unloadable.index(fault)
    for number, (at, old, lay) in enumerate(_places(document)):
        if number % step == first:
            lay(value)
            yield Laid(_text(document), at, False, _readable(fault, old))


def _composed(text: str) -> yaml.Node | None:
    try:
        return yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return None


def _text(document: yaml.Node) -> bytes:
    return yaml.serialize(document, allow_unicode=True).encode("utf-8")


# --- the trees ---------------------------------------------------------------------------


def _examples(entry: LedgerEntry) -> list[Path]:
    """The tree before the entry, of its one example or of each of its cases."""
    example = entry.path / "example"
    return sorted([*example.glob("before"), *example.glob("*/before")])


def _named_files(row: str) -> list[str]:
    """One YAML file for each glob an entry of *row* names, spelled out."""
    globs = {glob for entry in ENTRIES if entry.row == row for glob in entry.files}
    suffix = ".yaml" if row == "facility" else ".yml"
    found = set()
    for glob in globs:
        path = glob.removesuffix("**") + f"extra{suffix}" if glob.endswith("**") else glob
        path = path.replace("**/", "").replace("*", "extra")
        found.add(path)
    return sorted(path for path in found if path.endswith((".yml", ".yaml")))


def _yaml_files(root: Path) -> Iterator[tuple[str, str]]:
    """Each YAML file of the tree at *root* and its text."""
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".yml", ".yaml") or path.is_symlink() or not path.is_file():
            continue
        try:
            yield path.relative_to(root).as_posix(), path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue


def _free_paths(root: Path, row: str) -> Iterator[str]:
    """Each path the *row* names at which the tree at *root* can take a new file."""
    for rel in _named_files(row):
        path = root / rel
        if not path.exists() and not any(parent.is_file() for parent in path.parents):
            yield rel


# --- what an entry answers ----------------------------------------------------------------

Plan = dict[str, Any]


class Answer(NamedTuple):
    """What the upgrade makes of one tree: the plan, and what is left by hand after it."""

    plan: Plan
    left: list[str]

    def moved(self, rel: str) -> set[str]:
        """*rel*, and where the plan moves it."""
        return {rel} | {
            to + rel[len(source) :]
            for to, source in self.plan.items()
            if isinstance(source, str) and (rel == source or rel.startswith(f"{source}/"))
        }

    def names(self, rel: str) -> bool:
        return any(name in line for name in self.moved(rel) for line in self.left)

    def works_on(self, rel: str) -> bool:
        return rel in self.plan or len(self.moved(rel)) > 1


class _Entry:
    """One entry of the ledger with its by-hand twins, answering on trees below *scratch*."""

    def __init__(self, entry: LedgerEntry, scratch: Path) -> None:
        self.automatic = entry.kind == "automatic"
        self._function = _function(entry)
        slugs = _TWINS.get(entry.slug, (f"{entry.slug}-by-hand",)) if self.automatic else ()
        self._twins = [
            _function(twin) for twin in ENTRIES if twin.row == entry.row and twin.slug in slugs
        ]
        self._scratch = scratch

    def plan(self, root: Path) -> Plan:
        """The plan on *root*, held to its rules; a guided entry plans nothing."""
        if not self.automatic:
            return {}
        plan = self._function(root)
        check_plan(plan, root)
        return plan

    def left(self, root: Path, plan: Plan) -> list[str]:
        """What the guided entry, or the twins once *plan* is applied, name on *root*."""
        if not self.automatic:
            return self._function(root)
        if not self._twins:
            return []
        after = self.applied(root, plan)
        try:
            return [line for twin in self._twins for line in twin(after)]
        finally:
            shutil.rmtree(after)

    def applied(self, root: Path, plan: Plan) -> Path:
        """A copy of *root* with *plan* applied."""
        after = self._scratch / "after"
        shutil.copytree(root, after, symlinks=True)
        apply_plan(check_plan(plan, after))
        return after

    def answer(self, root: Path) -> Answer:
        plan = self.plan(root)
        return Answer(plan, self.left(root, plan))


def _function(entry: LedgerEntry) -> Callable[[Path], Any]:
    code = {"automatic": ("step.py", "plan"), "guided": ("check.py", "remaining")}
    filename, name = code[entry.kind]
    return load_entry_function(entry.path / filename, name)


def _facts(data: bytes) -> set[object]:
    """What a file states: each value with the keys above it, lists without their order."""
    found: set[object] = set()

    def walk(node: yaml.Node | None, path: tuple[str, ...], above: tuple[int, ...]) -> None:
        if node is None or id(node) in above:
            return
        above = (*above, id(node))
        if isinstance(node, yaml.CollectionNode) and node.value:
            for item in node.value:
                if isinstance(node, yaml.MappingNode):
                    walk(item[1], (*path, *str(item[0].value).split(".")), above)
                else:
                    walk(item, (*path, "*"), above)
        else:
            found.add((path, str(node.value)))

    try:
        walk(yaml.compose(data.decode("utf-8")), (), ())
    except (UnicodeDecodeError, yaml.YAMLError):
        return {data}
    return found


def _justified(changed: object, held: Path, wanted: object) -> bool:
    """Whether a change to the file at *held* lies between it and the *wanted* change.

    It states nothing that neither states, and drops nothing that both state.
    """
    if changed == wanted:
        return True
    if not isinstance(changed, bytes) or not isinstance(wanted, bytes) or not held.is_file():
        return False
    before, after, now = _facts(held.read_bytes()), _facts(wanted), _facts(changed)
    return now <= before | after and before & after <= now


def _problem(entry: _Entry, root: Path, rel: str, laid: Laid, sound: Answer, done: bool) -> str:
    """What is wrong with the answer on *root*, whose *rel* holds a fault; empty when nothing.

    *sound* is the answer without the fault, on a tree the step is *done* with or not.
    """
    try:
        plan = entry.plan(root)
        left = None if entry.automatic else entry.left(root, plan)
    except Exception as exc:  # an entry may fail any way; every way is named at the end
        if rel in str(exc):  # a refusal that names the file says what to repair
            return ""
        last = traceback.extract_tb(exc.__traceback__)[-1]
        return f"raises {type(exc).__name__}: {exc} ({Path(last.filename).name}:{last.lineno})"
    if not laid.readable:
        if done and rel in plan:
            return "is changed because of the fault"
        own = Answer(plan, []).moved(rel)
        if plan.get(rel, "") is None:  # rewritten at the place it moves to
            own |= {path for path, change in plan.items() if not (root / path).exists()}
        for path, change in plan.items():
            if path not in own and not _justified(change, root / path, sound.plan.get(path)):
                return f"lets `{path}` change as the healthy tree does not justify"
    if not laid.holds or Answer(plan, []).works_on(rel):
        return ""
    held = sound.works_on(rel) or sound.names(rel)
    waiting = [path for path in sound.plan if path not in plan and path not in sound.moved(rel)]
    if left is not None:
        waiting = [line for line in sound.left if line not in left]
    if not held and not waiting:
        return ""
    if Answer(plan, entry.left(root, plan) if left is None else left).names(rel):
        return ""
    return "is not named" if held else f"is not named, and these wait on it: {waiting}"


#: Each entry on a worker of its own: ``--dist loadgroup`` keeps a file without groups on one,
#: and this one is the longest of the suite.
_EACH_ENTRY = [
    pytest.param(entry, id=name, marks=pytest.mark.xdist_group(f"broken-files-{name}"))
    for entry in ENTRIES
    for name in (f"{entry.row}-{entry.path.name}",)
]


@pytest.mark.timeout(_LIMIT_S)
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("entry", _EACH_ENTRY)
def test_an_entry_answers_beside_a_broken_file_and_names_it(
    entry: LedgerEntry, fault: str, tmp_path: Path
) -> None:
    runs = _Entry(entry, tmp_path)
    problems: dict[str, str] = {}
    examples = _examples(entry)
    assert examples
    for number, example in enumerate(examples):
        case = "" if example.parent.name == "example" else example.parent.name
        excused = [n for n in NOT_NAMED if n.slug == entry.slug and n.example in ("*", case)]
        old = tmp_path / f"{number}-old"
        shutil.copytree(example, old, symlinks=True)
        roots = [old]
        if plan := runs.plan(old):
            roots.append(runs.applied(old, plan).rename(tmp_path / f"{number}-new"))
        for root in roots:
            files = dict(_yaml_files(root))
            # A new file has no shape yet to be wrong.
            if number == 0 and root == old and fault not in _SHAPES:
                files.update(dict.fromkeys(_free_paths(root, entry.row), ""))
            for rel, text in files.items():
                path = root / rel
                held = path.read_bytes() if path.exists() else None
                if held is None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"")
                elif fault not in (*_TAILS, _LINKED) and (node := _composed(text)) is not None:
                    path.write_bytes(_text(node))  # as the fault is written, without comments
                sound = runs.answer(root)
                for laid in dict.fromkeys(_broken(text or "extends: a\n", fault)):
                    target = tmp_path / "elsewhere" if fault == _LINKED else path
                    if fault == _LINKED:
                        path.unlink()
                        path.symlink_to(target)
                    target.write_bytes(laid.data)
                    problem = _problem(runs, root, rel, laid, sound, root != old)
                    silent = problem.startswith("is not named")
                    if not problem or (
                        silent
                        and any(
                            n.file == rel and n.at in ("", laid.at) and n.fault in ("", fault)
                            for n in excused
                        )
                    ):
                        continue
                    where = f"{case or 'example'}, {root.name}, at `{laid.at}` of this {rel}"
                    shown = laid.data.decode("utf-8", errors="replace")
                    problems.setdefault(f"{rel} {problem}", f"{where}:\n{shown}")
                path.unlink()
                if held is not None:
                    path.write_bytes(held)
    assert not problems, f"{len(problems)} problems\n" + "\n".join(
        f"{problem}\n  {where}" for problem, where in problems.items()
    )


# --- the sentences about a value of the wrong shape --------------------------------------

_LISTED = "holds a list where a block belongs and"


@pytest.mark.parametrize(
    ("slug", "file", "text", "said"),
    [
        (
            "regroup-deployment-root-by-hand",
            "profile.yml",
            "- data: ./data\n",
            "line 1 holds `data: ./data`; once",
        ),
        (
            "roster-keys-to-tier-by-hand",
            "profile.yml",
            "config:\n  modules.web_terminals:\n  - personas: {ro: {}}\n",  # retired-spelling
            f"{_LISTED} uses a retired roster key: repair it",
        ),
        (
            "roster-keys-to-tier-by-hand",
            "tiers/ro.yml",
            "- name: x\n  deploy_services: false\n",
            f"{_LISTED} seems to state a key a login file may not: repair it",
        ),
        (
            "writes-enabled-to-writes-by-hand",
            "profile.yml",
            "config:\n- control_system.writes_enabled: true\n",
            f"{_LISTED} names the retired `writes_enabled` on line 2; fix the file",
        ),
        (
            "live-standin-to-standin-by-hand",
            "profile.yml",
            "config:\n  control_system.connector:\n  - live_standin: {}\n",
            f"{_LISTED} says `live_standin`: repair it",
        ),
        (
            "app-lines-to-shown-by-hand",
            "profile.yml",
            "apps:\n- trim: {shown: true}\n",
            "line 1 states `apps` in a form no build reads; correct it",
        ),
        (
            "tier-type-to-start-by-hand",
            "tiers/ro.yml",
            "config:\n- control_system.type: epics\n",
            f"{_LISTED} seems to set `control_system.type`: repair it",
        ),
        (
            "channel-directory-keys-by-hand",
            "profile.yml",
            "config:\n- pv_directory: {}\n",
            "cannot be read and seems to hold `pv_directory`; repair the file",
        ),
        (
            "regroup-pipeline-and-foreign-data",
            "profile.yml",
            "data: [../elsewhere]\n",
            "line 1 holds `data: ../elsewhere`, a directory of another repository",
        ),
        (
            "write-tools-to-server-writes",
            "profile.yml",
            "config:\n- control_system.write_tools: [a]\n",
            f"{_LISTED} names `control_system.write_tools` on line 2: repair the file",
        ),
        (
            "target-switch-keys-to-profile",
            "tiers/ro.yml",
            "config:\n- control_system.target: x\n",
            f"{_LISTED} seems to set a key the deployment decides: repair it",
        ),
        (
            "published-password-defaults",
            "profile.yml",
            "env:\n- defaults: {OSPREY_AUTH_PW_A: b}\n",
            f"{_LISTED} names `OSPREY_AUTH_PW_A` on line 2: repair the file",
        ),
        (
            "orbit-bump-app-removed",
            "profile.yml",
            "apps:\n- orbit-bump: {}\n",
            f"{_LISTED} names `orbit-bump` on line 2: repair the file",
        ),
        (
            "response-delay-by-hand",
            "profile.yml",
            "config:\n- control_system.connector.standin.response_delay_ms: 5\n",
            "line 2 states `response_delay_ms`, and the file states the simulator's keys in a form",
        ),
        (
            "amsc-i2-to-amsc-mag",
            "providers.yml",
            "providers:\n- amsc-i2: {}\n",
            "line 2 names `amsc-i2`, and the file lists its providers",
        ),
        (
            "live-rows-to-bytes",
            "profile.yml",
            "bluesky:\n- live_max_rows_per_run: 5\n",
            "line 2 sets `live_max_rows_per_run`, and the file holds a list where a block belongs",
        ),
    ],
)
def test_a_guided_entry_says_what_is_wrong_with_a_value_of_the_wrong_shape(
    tmp_path: Path, slug: str, file: str, text: str, said: str
) -> None:
    [entry] = [e for e in ENTRIES if e.row == "deployment" and e.slug == slug]
    files = {"profile.yml": "name: x\n", file: text}
    for rel, content in files.items():
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(content, encoding="utf-8")
    [sentence] = load_entry_function(entry.path / "check.py", "remaining")(tmp_path)
    assert sentence.startswith(f"`{file}` {said}")


# --- the sentence about an entry that raises all the same ---------------------------------


def _raising(ledger: Path, files: tuple[str, ...]) -> LedgerEntry:
    """An entry whose code raises on whatever it reads."""
    folder = ledger / "002-reads-files"
    folder.mkdir(parents=True)
    (folder / "check.py").write_text("def remaining(root):\n    raise KeyError('foo')\n")
    return LedgerEntry(
        slug="reads-files",
        row="deployment",
        format=2,
        kind="guided",
        warn_from=None,
        refuse_from="2026.12",
        files=files,
        title="Title 2",
        note="Entry 2.",
        path=folder,
    )


def _sentence(entry: LedgerEntry, root: Path) -> str:
    with pytest.raises(EntryCodeError) as raised:
        entry_answer(entry, root)
    return str(raised.value)


@pytest.mark.parametrize(
    ("files", "broken", "named"),
    [
        (
            ("profile.yml", "tiers/*.yml", "**/*.yml"),
            {"a/z.yml": "on: 2026-13-45\n", "tiers/b.yml": "x: !!bool foo\n"},
            "tiers/b.yml",
        ),
        (("**/*.yml",), {"b.yml": "x: [\n", "a/c.yml": "x: !!timestamp foo\n"}, "a/c.yml"),
        (
            ("build/**/.manifest.json",),
            {"build/ada/.manifest.json": "{"},
            "build/ada/.manifest.json",
        ),
        (("**/*.yml",), {"latin.yml": "x: caf\udce9\n"}, "latin.yml"),
        (("**/*.yml",), {"tag.yml": "x: !reference [2026-13-45]\n"}, "tag.yml"),
        (("**/*.yml",), {"two.yml": "a: 1\n---\nb: [\n"}, "two.yml"),
    ],
)
def test_an_entry_that_raises_names_the_first_of_its_files_that_does_not_load(
    tmp_path: Path, files: tuple[str, ...], broken: dict[str, str], named: str
) -> None:
    root = tmp_path / "repo"
    for rel, text in {"profile.yml": "name: x\n", "tiers/a.yml": "name: a\n", **broken}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.encode("utf-8", errors="surrogateescape"))
    sentence = _sentence(_raising(tmp_path / "ledger", files), root)
    assert "raises KeyError: 'foo'" in sentence
    assert sentence.endswith(f"`{named}` does not load, so repair that file")


def test_an_entry_that_raises_names_no_file_that_loads_or_is_not_its_own(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    for rel, text in {
        "profile.yml": "name: x\n",
        ".gitlab-ci.yml": "build:\n  script: !reference [.setup, script]\n",
        "two.yml": "%YAML 1.1\n---\na: !include other.yml\n---\nb: !fill {c: 1}\n",
        "notes.md": "x: [\n",
        "other.json": "{",
        ".venv/lib/case.yml": "x: [\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    sentence = _sentence(_raising(tmp_path / "ledger", ("**/*.yml", "*.md")), root)
    assert sentence.endswith("raises KeyError: 'foo'")
