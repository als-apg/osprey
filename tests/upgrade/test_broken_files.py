"""Every entry answers on a repository holding a file that breaks its reader.

A file with a date no calendar has, a ``!!bool``, ``!!int`` or ``!!timestamp``
value that cannot be read, a path with a NUL in it or a block that merges itself
is for its reader to report. An entry that raises on one blocks every command
with a sentence that does not say what to repair, and one that never returns
hangs them. Each automatic and guided entry of both ledgers runs here on each
of its own examples with every such fault laid in turn, and has to answer, or to
refuse with a sentence that names the file.

The entries are read from the ledgers, so an entry added later is covered as it
is. The faults go where the readers look: into every place of every YAML file of
the examples, and into a file at every path a ``files`` glob of the row names.
"""

from __future__ import annotations

import shutil
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml

from osprey.upgrade.pending import EntryCodeError, entry_answer
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import LedgerEntry, check_plan, load_entry_function, load_ledger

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

# --- the faults --------------------------------------------------------------------------


def _scalar(tag: str, value: str) -> Callable[[], yaml.Node]:
    return lambda: yaml.ScalarNode(_TAG + tag, value)


#: The values that stop a file from loading, each as a fresh node.
_UNLOADABLE = {
    "impossible-date": _scalar("timestamp", "2026-13-45"),
    "unreadable-timestamp": _scalar("timestamp", "foo"),
    "unreadable-bool": _scalar("bool", "foo"),
    "unreadable-int": _scalar("int", "foo"),
    "empty-int": _scalar("int", ""),
}
#: Every value laid; the last loads, and no path can hold it.
_VALUES = {**_UNLOADABLE, "nul-in-a-path": _scalar("str", "a\0b")}
_SELF_MERGE = "self-merging-block"
FAULTS = [*_VALUES, _SELF_MERGE]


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


def _broken(text: str, fault: str) -> Iterator[str]:
    """*text* with *fault* in one place, once for each place it is laid in.

    A value goes beside those of the outermost mapping, and in the place of
    those the document states: a NUL of each in turn, since only the reader of a
    path trips on it, any other of every fifth, since it stops the whole file
    from loading wherever it stands. The merge goes into each mapping, which
    then merges itself, or the outermost block it lies in.
    """
    try:
        document = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return
    if fault == _SELF_MERGE:
        for node in _nodes(document):
            whole = node.value
            for merged in (node, document) if isinstance(node, yaml.MappingNode) else ():
                node.value = [*whole, (yaml.ScalarNode(f"{_TAG}merge", "<<"), merged)]
                yield _text(document)
            node.value = whole
        return
    value = _VALUES[fault]()
    if isinstance(document, yaml.MappingNode):
        whole = document.value
        document.value = [*whole, (yaml.ScalarNode(f"{_TAG}str", "x-extra"), value)]
        yield _text(document)
        document.value = whole
    unloadable = list(_UNLOADABLE)
    step = 1 if fault not in unloadable else len(unloadable)
    first = 0 if step == 1 else unloadable.index(fault)
    places = [(node, at) for node in _nodes(document) for at in range(len(node.value))]
    for node, at in places[first::step]:
        whole = node.value
        laid = (whole[at][0], value) if isinstance(node, yaml.MappingNode) else value
        node.value = [*whole[:at], laid, *whole[at + 1 :]]
        yield _text(document)
        node.value = whole


def _text(document: yaml.Node) -> str:
    return yaml.serialize(document, allow_unicode=True)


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


def _in_place(root: Path, fault: str) -> Iterator[tuple[str, str]]:
    """Each ``(path, text)`` that lays *fault* in one YAML file of the tree at *root*."""
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".yml", ".yaml") or path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        for broken in dict.fromkeys(_broken(text, fault)):
            yield path.relative_to(root).as_posix(), broken


def _beside(root: Path, row: str, fault: str) -> Iterator[tuple[str, str]]:
    """Each ``(path, text)`` that lays *fault* in a new file at a path the *row* names."""
    for rel in _named_files(row):
        path = root / rel
        if not path.exists() and not any(parent.is_file() for parent in path.parents):
            yield from ((rel, broken) for broken in _broken("extends: a\n", fault))


# --- the entries -------------------------------------------------------------------------


def _where(exc: Exception, example: Path, rel: str, text: str) -> str:
    last = traceback.extract_tb(exc.__traceback__)[-1]
    raised_at = f"{Path(last.filename).name}:{last.lineno}"
    return f"{example.parent.name}, {raised_at}, with this {rel}:\n{text}"


@pytest.mark.timeout(_LIMIT_S)
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: f"{entry.row}-{entry.path.name}")
def test_an_entry_answers_beside_a_broken_file(
    entry: LedgerEntry, fault: str, tmp_path: Path
) -> None:
    code = {"automatic": ("step.py", "plan"), "guided": ("check.py", "remaining")}
    filename, name = code[entry.kind]
    answer = load_entry_function(entry.path / filename, name)
    raised: dict[str, str] = {}
    examples = _examples(entry)
    assert examples
    for number, example in enumerate(examples):
        root = tmp_path / str(number)
        shutil.copytree(example, root, symlinks=True)
        cases = list(_in_place(root, fault))
        if number == 0:
            cases.extend(_beside(root, entry.row, fault))
        for rel, text in cases:
            path = root / rel
            held = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
            try:
                answered = answer(root)
                if entry.kind == "automatic":
                    check_plan(answered, root)
            except Exception as exc:  # an entry may fail any way; every way is named at the end
                if rel not in str(exc):  # a refusal that names the file says what to repair
                    raised.setdefault(
                        f"{type(exc).__name__}: {exc}", _where(exc, example, rel, text)
                    )
            if held is None:
                path.unlink()
            else:
                path.write_bytes(held)
    assert not raised, "\n".join(f"{error}\n  {where}" for error, where in raised.items())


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
        "notes.md": "x: [\n",
        "other.json": "{",
        ".venv/lib/case.yml": "x: [\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    sentence = _sentence(_raising(tmp_path / "ledger", ("**/*.yml", "*.md")), root)
    assert sentence.endswith("raises KeyError: 'foo'")
