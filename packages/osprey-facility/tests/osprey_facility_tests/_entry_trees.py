"""What the entry tests share: laying a facility tree, applying a step, and a guide's YAML."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from osprey_facility.ledger import apply_plan, check_plan

#: The facility files that hold a mapping; every other one holds a list.
MAPPINGS = ("limits.yaml", "provenance/fixes.yaml")
#: What keeps a facility file from being read.
BROKEN = ["unclosed", "dangling-link", "dangling-directory", "directory", "wrong-shape"]


def write_file(root: Path, rel: str, data: str | bytes) -> Path:
    """Write *data* to *rel* under *root*, line endings as given; the file's path.

    A lone surrogate in a text is written as the byte it stands for, so a text can hold
    what is not UTF-8.
    """
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        data.encode("utf-8", errors="surrogateescape") if isinstance(data, str) else data
    )
    return path


def write_files(root: Path, files: Mapping[str, str]) -> Path:
    """Write each ``{rel: text}`` of *files* under *root*; *root*."""
    for rel, text in files.items():
        write_file(root, rel, text)
    return root


def apply_step(plan: Callable[[Path], Any], root: Path) -> list[str]:
    """Apply *plan* to *root* as the upgrade does; the paths it changed.

    A second run on the tree it leaves finds no work.
    """
    changes = plan(root)
    apply_plan(check_plan(changes, root))
    assert plan(root) == {}
    return sorted(changes)


def guide_blocks(entry: Path, section: str) -> list[str]:
    """The YAML blocks of the guide of *entry* from *section* to the next heading, unindented."""
    part = (entry / "guide.md").read_text(encoding="utf-8").partition(section)[2]
    found = re.findall(r"^( *)```yaml\n(.*?)^ *```", part.partition("\n## ")[0], re.S | re.M)
    return [re.sub(f"^{indent}", "", block, flags=re.M) for indent, block in found]


def text_after(
    plan: Callable[[Path], dict[str, bytes | None]], root: Path, rel: str, text: str
) -> str:
    """The *text* of *rel* after the step *plan*, which then has no more work on it."""
    path = write_file(root, rel, text)
    changes = plan(root)
    if changes:
        assert list(changes) == [rel]
        rewritten = changes[rel]
        assert rewritten is not None
        path.write_bytes(rewritten)
        assert plan(root) == {}
    return path.read_bytes().decode("utf-8")


def break_file(root: Path, rel: str, fault: str) -> None:
    """Put at *rel*, or at its folder, what stands there and cannot be read."""
    path = root / rel
    if fault == "unclosed":
        write_file(root, rel, "x: [unclosed\n")
    elif fault == "wrong-shape":
        # A list where the file is a mapping, a mapping where it is a list.
        write_file(root, rel, "- {id: x}\n" if rel in MAPPINGS else "x: {id: x}\n")
    elif fault == "directory":
        path.unlink(missing_ok=True)
        path.mkdir(parents=True)
    else:
        link = path if fault == "dangling-link" or path.parent == root else path.parent
        if link.is_dir():
            shutil.rmtree(link)
        link.unlink(missing_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(root.parent / "nowhere")


def reads_what_the_build_reads(run: Callable[[Path], Any], example: Path, root: Path) -> None:
    """Hold *run* to its answer on *example* in two spellings the build reads alike.

    The one has a tab between a value and a comment, the other an empty mapping where the
    fixes are a list.
    """
    shutil.copytree(example, root)
    held = {path: path.read_bytes() for path in root.rglob("*.yaml")}
    wanted = run(root)
    for path, data in held.items():
        path.write_bytes(data.rstrip(b"\n") + b"\t# x\n")
    found = run(root)
    if isinstance(found, dict):
        found = {rel: data and data.replace(b"\t# x", b"") for rel, data in found.items()}
    assert found == wanted
    for path, data in held.items():
        path.write_bytes(data)
    write_file(root, "provenance/fixes.yaml", "fixes: []\n")
    wanted = run(root)
    write_file(root, "provenance/fixes.yaml", "fixes: {}\n")
    assert run(root) == wanted
