"""Each plan file that says it writes nothing and takes a channel to move.

A plan file is any Python file of the repository whose module level sets
``PLAN_METADATA`` to a dict. It is read as a syntax tree and never run, so a value
only running it would show counts as not stated. ``build/`` and ``var/`` hold
nothing written by hand; they and hidden directories are left out.
"""

from __future__ import annotations

import ast
import os
import re
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_METADATA = "PLAN_METADATA"
_MOVABLE = ("MovableChannel", "MovableChannels", "OptionalMovableChannel")
#: The texts the plan loader reads as false, in any case.
_FALSE = ("0", "f", "false", "n", "no", "off")
_WRITTEN_BY_OSPREY = ("build", "var")

#: What reading a file as Python raises when it is none: broken syntax or
#: encoding, a NUL, or an expression nested too deep.
_NO_PYTHON = (SyntaxError, ValueError, RecursionError, MemoryError)


def remaining(root: Path) -> list[str]:
    left: list[str] = []
    for path in _python_files(root):
        name = path.relative_to(root).as_posix()
        try:
            text = path.read_bytes()
        except OSError:
            left.append(f"`{name}` cannot be read: give yourself access to it, or delete it.")
            continue
        if _METADATA.encode() not in text:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(text)
        except _NO_PYTHON:
            if any(_METADATA.encode() in line.partition(b"#")[0] for line in text.splitlines()):
                left.append(
                    f"`{name}` holds `{_METADATA}` and is not valid Python: repair the file, "
                    "or delete it."
                )
            continue
        stated, moved = _writes(tree), _moved(tree)
        if stated is not None and moved is not None and _is_false(stated):
            line, kind = moved
            left.append(
                f"`{name}` line {stated.lineno} says the plan writes nothing, and line {line} "
                f"takes a channel to move (`{kind}`): state `\"writes\": True`, or use the "
                "readable type when the plan only reads that channel."
            )
    return left


def _python_files(root: Path) -> Iterator[Path]:
    """Every Python file under *root*, in order; a linked directory is not followed."""
    for folder, directories, files in os.walk(root):
        here = Path(folder)
        directories[:] = sorted(
            name
            for name in directories
            if not name.startswith(".") and not (here == root and name in _WRITTEN_BY_OSPREY)
        )
        for name in sorted(files):
            if name.endswith(".py") and (here / name).is_file():
                yield here / name


def _writes(tree: ast.Module) -> ast.expr | None:
    """The value the module's plan metadata states for ``writes``, if it can be read."""
    metadata: ast.expr | None = None
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
            isinstance(target, ast.Name) and target.id == _METADATA for target in targets
        ):
            metadata = node.value or metadata
    stated: ast.expr | None = None
    if isinstance(metadata, ast.Dict):
        for key, value in zip(metadata.keys, metadata.values, strict=True):
            if key is None:  # a ``**spread`` may state the key again
                stated = None
            elif isinstance(key, ast.Constant) and key.value == "writes":
                stated = value
    return stated


def _is_false(value: ast.expr) -> bool:
    """Whether the plan loader takes *value* for false."""
    try:
        stated: Any = ast.literal_eval(value)
        if isinstance(stated, bytes):
            stated = stated.decode()
    except (TypeError, *_NO_PYTHON):
        return False
    if isinstance(stated, str):
        return stated.lower() in _FALSE
    return isinstance(stated, (bool, int, float)) and stated == 0


def _moved(tree: ast.Module) -> tuple[int, str] | None:
    """The first line that uses a movable channel type, and the type; an import uses none."""
    types = {name: name for name in _MOVABLE}
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            types.update((a.asname, a.name) for a in node.names if a.asname and a.name in _MOVABLE)
    uses: list[tuple[int, str]] = []
    for node in nodes:
        if isinstance(node, ast.Name) and node.id in types:
            uses.append((node.lineno, types[node.id]))
        elif isinstance(node, ast.Attribute) and node.attr in _MOVABLE:
            uses.append((node.lineno, node.attr))
        elif isinstance(node, ast.AnnAssign):  # an annotation may stand in quotes
            uses.extend(
                (part.lineno, types[word])
                for part in ast.walk(node.annotation)
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
                for word in re.findall(r"\w+", part.value)
                if word in types
            )
    return min(uses, default=None)
