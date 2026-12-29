"""Delete ``approval.tools.<tool>`` for every tool the write switch governs.

The governed tools are the framework's own and the ones the same document's
``mcp_servers`` declare as writes. A deleted policy takes the comment right
above it along, and an ``approval.tools`` or ``approval`` mapping it leaves
empty goes too; every other tool keeps its policy and every other byte is kept.
Two comment stanzas a release shipped about the policies are replaced by their
successors. A file that cannot be read stops the step when its text seems to hold
such a policy, and so does a policy the step cannot delete where it stands.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_POLICIES = ("approval", "tools")
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")

#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")

#: The framework's tools whose calls the write switch decides.
_GOVERNED = frozenset(
    {
        "channel_write",
        "execute",
        "execute_file",
        "pyaml_apply",
        "pyaml_measure",
        "queue_add",
        "queue_start",
    }
)

#: A tool a server's ``permissions.allow`` lists counts as a write when its name holds one.
_DESTRUCTIVE = ("delete", "remove", "clear", "wipe", "purge", "destroy")

#: A permission entry holding one of these is a pattern, not a tool.
_PATTERN = frozenset("*.|()[]")


class _Stanza(NamedTuple):
    """The ``height`` comment lines a release shipped right above ``anchor``, and their successor.

    ``digest`` is the SHA-256 of those lines without their indentation, so a
    stanza somebody edited never matches. ``anchor`` is the line below, after
    the policies are deleted; the successor takes its indentation.
    """

    anchor: str
    height: int
    digest: str
    successor: tuple[str, ...] = ()


_STANZAS = (
    _Stanza(
        "approval.enabled: true",
        3,
        "f559167d66c10f91eb024fd3f8cd27ff24e77ae987ec7e6c96464710acadfdaf",
        (
            "# still pauses for a yes/no prompt, unless its slider stands at `allowed`.",
            "# Applied by the approval hook, so it reaches only hook-wired tools; the",
            "# health check, channel-finder queries and most workspace tools are gated by",
            "# the rendered settings.json permissions.",
        ),
    ),
    _Stanza(
        "approval.tools.channel_read: skip",
        3,
        "fcde28785b5bed12ec45b719243409fcb553a64337e45424854b6380f7bd1c43",
        (
            '# Policy for any hook-wired tool not listed below. "always" is fail-closed:',
            '# reads need their own "skip" entry to run unprompted.',
            "approval.default_policy: always",
            "# Per-tool policies: always (prompt every time) or skip (no prompt). A tool",
            "# the write switch governs, channel writes and Python execution among them,",
            "# takes no entry here: the slider on the control-target chip decides for it.",
        ),
    ),
)


class _Undecided(Exception):
    """The document cannot be edited in place; the build goes on refusing it."""


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    unread: list[str] = []
    left: list[str] = []
    for path in _profile_files(root):
        rel, data = path.relative_to(root).as_posix(), path.read_bytes()
        try:
            text = data.decode("utf-8")
            document = yaml.safe_load(text)
            if not _has_shape(document):
                raise ValueError
        except _UNREADABLE:
            policy = _policy_in(data.replace(b"\0", b"").decode("utf-8", errors="ignore"))
            if policy is not None:
                unread.append(f"`{rel}` cannot be read and seems to hold `{policy}`")
            continue
        own = _writable(path, root)
        rewritten = _rewrite(text, document) if own else text
        held = next(_policies_in(yaml.safe_load(rewritten)), None)
        if held is not None:
            left.append(_left(rel, held, own))
        elif rewritten != text:
            changes[rel] = rewritten.encode("utf-8")
    if unread or left:
        raise ValueError(_refusal(unread, left))
    return changes


def _left(rel: str, held: str, own: bool) -> str:
    """The sentence about the key *held*, which the step cannot change in *rel*."""
    where = (
        "in a block an anchor or a merge (`<<`) shares"
        if own
        else "and is a link or a file of another repository"
    )
    return f"`{rel}` holds `{held}` {where}; correct it there by hand"


def _refusal(unread: list[str], left: list[str]) -> str:
    return "; ".join([*unread, *(["repair the file first"] if unread else []), *left])


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and their ``extends`` bases inside *root*."""
    pending = [root / "profile.yml"]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    return _with_bases(pending, root)


def _with_bases(pending: list[Path], root: Path) -> list[Path]:
    """*pending* and every file inside *root* they reach through ``extends``, each once."""
    found: list[Path] = []
    pending = list(pending)
    while pending:
        path = pending.pop(0)
        if path in found or not path.is_relative_to(root) or not path.is_file():
            continue
        found.append(path)
        for base in _extends(path):
            pending.extend(Path(os.path.normpath(at / base)) for at in _anchors(path, root))
    return found


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    return [path.parent, root] if path.parent == root / "profiles" else [path.parent]


def _extends(path: Path) -> list[str]:
    data = path.read_bytes()
    try:
        document = yaml.safe_load(data.decode("utf-8"))
    except _UNREADABLE:
        text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    bases = document.get("extends") if isinstance(document, dict) else None
    return _texts(bases)


def _texts(value: Any, depth: int = 4) -> list[str]:
    """Every text in *value*, whatever its shape."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list) and depth:
        return [text for item in value for text in _texts(item, depth - 1)]
    return [value] if isinstance(value, str) else []


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* is a plain file of this repository, reached through no link."""
    step = root
    for part in path.relative_to(root).parts:
        step = step / part
        if step.is_symlink() or (step / ".git").exists():
            return False
    return True


# ── Which policies ───────────────────────────────────────────────────────────


def _governed(document: dict) -> frozenset[str]:
    """The framework's governed tools and the ones *document*'s own servers declare."""
    servers = document.get("mcp_servers")
    declared: set[str] = set()
    for name, spec in servers.items() if isinstance(servers, dict) else ():
        writes = spec.get("writes") if isinstance(spec, dict) else None
        if not isinstance(name, str) or not isinstance(writes, list):
            continue
        declared.update(tool for tool in writes if isinstance(tool, str))
        permissions = spec.get("permissions")
        for kind in ("ask", "allow"):
            entries = permissions.get(kind) if isinstance(permissions, dict) else None
            for entry in entries if isinstance(entries, list) else ():
                tool = entry.removeprefix(f"mcp__{name}__") if isinstance(entry, str) else ""
                marked = any(marker in tool.lower() for marker in _DESTRUCTIVE)
                if tool and not _PATTERN & set(tool) and (kind == "ask" or marked):
                    declared.add(tool)
    return _GOVERNED | declared


def _in_shape(node: Any, target: tuple[str, ...], path: tuple[str, ...] = ()) -> bool:
    """Whether every block of *node* on the way to *target* is a mapping."""
    if not isinstance(node, dict):
        return node is None
    below = [((*path, *key.split(".")), value) for key, value in node.items() if type(key) is str]
    return all(
        _in_shape(value, target, full)
        for full, value in below
        if len(full) < len(target) and target[: len(full)] == full
    )


def _has_shape(document: Any) -> bool:
    """Whether the policies and the servers' tools stand in blocks a reader takes."""
    if not _in_shape(document, ("config", *_POLICIES, "")):
        return False
    servers = (document or {}).get("mcp_servers") or {}
    return isinstance(servers, dict) and all(
        spec is None or isinstance(spec, dict) and isinstance(spec.get("writes"), list | None)
        for spec in servers.values()
    )


def _policies_in(document: Any) -> Iterator[str]:
    """Each governed policy *document* states, as its dotted path."""
    if not isinstance(document, dict):
        return
    governed = _governed(document)

    def below(mapping: Any, prefix: tuple[str, ...]) -> Iterator[str]:
        for key, value in mapping.items() if isinstance(mapping, dict) else ():
            path = (*prefix, *key.split(".")) if isinstance(key, str) else ()
            if path[:-1] == _POLICIES and path[-1] in governed:
                yield ".".join(path)
            elif path and path == _POLICIES[: len(path)]:
                yield from below(value, path)

    yield from below(document.get("config"), ())


def _policy_in(text: str) -> str | None:
    """The policy *text*, which no reader takes, seems to hold of a tool that may be governed.

    Which tools its own servers declare as writes cannot be told, so beside such
    a server any policy may be one.
    """
    for tool in sorted(_GOVERNED):
        if _seems_to_hold(text, *_POLICIES, tool):
            return ".".join((*_POLICIES, tool))
    declares = _seems_to_hold(text, "mcp_servers", "writes")
    return ".".join(_POLICIES) if declares and _seems_to_hold(text, *_POLICIES) else None


def _seems_to_hold(text: str, *names: str) -> bool:
    """Whether *text*, which no reader takes, spells each of the keys *names*.

    Where they stand, and in which order, does not count, nor does a comment.
    """
    text = _COMMENT.sub(r"\1", text)
    keys = (rf"(?<![\w/-]){re.escape(name)}[\"']?\s*[:.]" for name in names)
    return all(re.search(key, text) for key in keys)


def _without_policies(mapping: dict, governed: frozenset[str], prefix: tuple = ()) -> dict:
    """*mapping* without its governed policies, nor a mapping their removal empties."""
    kept: dict = {}
    for key, value in mapping.items():
        path = (*prefix, *key.split(".")) if isinstance(key, str) else ()
        if path[:-1] == _POLICIES and path[-1] in governed:
            continue
        if path and path == _POLICIES[: len(path)] and isinstance(value, dict):
            inner = _without_policies(value, governed, path)
            if value and not inner:
                continue
            value = inner
        kept[key] = value
    return kept


def _doomed(
    mapping: yaml.MappingNode, governed: frozenset[str], prefix: tuple = ()
) -> list[tuple[yaml.MappingNode, int]]:
    """The pairs to delete, as ``(mapping, position in it)``: the node form of the above."""
    doomed: list[tuple[yaml.MappingNode, int]] = []
    for index, (key, value) in enumerate(mapping.value):
        path = (*prefix, *key.value.split(".")) if isinstance(key, yaml.ScalarNode) else ()
        if path[:-1] == _POLICIES and path[-1] in governed:
            doomed.append((mapping, index))
        elif path and path == _POLICIES[: len(path)] and isinstance(value, yaml.MappingNode):
            inner = _doomed(value, governed, path)
            if value.value and sum(holder is value for holder, _index in inner) == len(value.value):
                inner = [(mapping, index)]
            doomed.extend(inner)
    return doomed


# ── One document ─────────────────────────────────────────────────────────────


def _rewrite(text: str, before: Any) -> str:
    """*text*, which loads as *before*, without its governed policies.

    Its shipped comments are brought along.
    """
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
        rewritten = _drop_policies(text, tree, before)
        after = yaml.safe_load(rewritten)
        commented = _rewrite_comments(rewritten)
        return commented if yaml.safe_load(commented) == after else rewritten
    except (_Undecided, yaml.YAMLError, ValueError, OverflowError, RecursionError):
        # The last: a block that holds itself has no end to compare.
        return text


def _drop_policies(text: str, tree: yaml.Node | None, before: Any) -> str:
    data = before.get("config") if isinstance(before, dict) else None
    if not isinstance(data, dict) or not isinstance(tree, yaml.MappingNode):
        return text
    governed = _governed(before)
    wanted = _without_policies(data, governed)
    if wanted == data:
        return text
    blocks = [
        (key, value)
        for key, value in tree.value
        if isinstance(key, yaml.ScalarNode) and key.value == "config"
    ]
    if not blocks:  # a merge brings it in
        raise _Undecided
    key, config = blocks[-1]
    if not isinstance(config, yaml.MappingNode):
        raise _Undecided
    doomed = _doomed(config, governed)
    spans: list[tuple[int, int, str]] = []
    if not wanted and not config.flow_style:
        colon = text.index(":", key.end_mark.index) + 1
        spans.append((colon, colon, " {}"))
    spans.extend(_span(text, holder, index, doomed) for holder, index in doomed)
    rewritten, limit = text, len(text)
    for start, end, new in sorted(spans, reverse=True):
        if end > limit:
            raise _Undecided
        rewritten, limit = rewritten[:start] + new + rewritten[end:], start
    if yaml.safe_load(rewritten) != {**before, "config": wanted}:
        raise _Undecided
    return rewritten


def _span(
    text: str, holder: yaml.MappingNode, index: int, doomed: list[tuple[yaml.MappingNode, int]]
) -> tuple[int, int, str]:
    """What to delete for one pair: its lines and the comment above, or its part of the braces."""
    pairs = holder.value
    key, value = pairs[index]
    start, end = key.start_mark.index, _end(text, key, value)
    if holder.flow_style:
        going = {position for other, position in doomed if other is holder}
        if not going.issuperset(range(index, len(pairs))):
            return start, pairs[index + 1][0].start_mark.index, ""
        # Nothing is kept after this pair, so the comma before it goes too.
        return (_end(text, *pairs[index - 1]) if index else start), end, ""
    line = text.rfind("\n", 0, start) + 1
    indent = text[line:start]
    if indent.strip():
        raise _Undecided
    newline = text.find("\n", end)
    while line:
        above = text.rfind("\n", 0, line - 1) + 1
        if not text[above:line].startswith(f"{indent}#"):
            break
        line = above
    return line, len(text) if newline < 0 else newline + 1, ""


def _end(text: str, key: yaml.Node, value: yaml.Node) -> int:
    """Where the pair's own text ends, short of the comments and blank lines below it."""
    if isinstance(value, yaml.CollectionNode) and value.value and not value.flow_style:
        last = value.value[-1]
        return _end(text, *last) if isinstance(last, tuple) else _end(text, last, last)
    end = max(key.end_mark.index, value.end_mark.index)
    while text[end - 1].isspace():
        end -= 1
    return end


# ── Comments ─────────────────────────────────────────────────────────────────


def _rewrite_comments(text: str) -> str:
    """*text* with both shipped stanzas, where nobody edited them, replaced."""
    lines = text.splitlines(keepends=True)
    eol = "\r\n" if "\r\n" in text else "\n"
    for stanza in _STANZAS:
        for index in range(len(lines) - 1, stanza.height - 1, -1):
            start = index - stanza.height
            if (
                lines[index].strip() == stanza.anchor
                and _digest(lines[start:index]) == stanza.digest
            ):
                pad = lines[index][: len(lines[index]) - len(lines[index].lstrip(" "))]
                lines[start:index] = [pad + line + eol for line in stanza.successor]
    return "".join(lines)


def _digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(line.strip() for line in lines).encode("utf-8")).hexdigest()
