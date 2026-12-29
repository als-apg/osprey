"""Where a command's deployment repo, and the facility tree it names, lie.

:func:`deployment_root` finds the deployment repo a command reads and judges
it with the upgrade gate (:func:`osprey.upgrade.gate.refuse_pending_upgrade`)
before anything in it is read or written, so a repo whose stamp leaves work
for ``osprey upgrade`` is refused in one voice by every command that resolves
through it.

:func:`profile_facility_roots` reads the facility roots ``profile.yml``
names, and :func:`overlay_facility_roots` those a host overlay names instead,
raw, without resolving the profile: ``osprey upgrade`` and the gate read a repo
no current resolver may be able to read. :func:`overlay_machine_line` says which
file and line an overlay takes its ``machine:`` from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from osprey import repo_layout
from osprey_facility.roots import FacilityRoots

__all__ = [
    "MachineLine",
    "ProfileRootsUnread",
    "deployment_root",
    "overlay_facility_roots",
    "overlay_machine_line",
    "profile_facility_roots",
]


def deployment_root(repo: Path | None) -> Path:
    """The deployment repo *repo* selects, refused while it needs ``osprey upgrade``.

    The repo is found as :func:`osprey.cli.repo_resolver.find_repo_root` finds
    it, then judged by :func:`osprey.upgrade.gate.refuse_pending_upgrade`
    before anything in it is read or written.

    Args:
        repo: Value of ``--repo``, or ``None`` to walk up from the working
            directory.

    Raises:
        RepoNotFoundError: If no deployment repo encloses the search path.
        UpgradeRefused: If the repo's stamp leaves work that stops this release.
    """
    from osprey.cli.repo_resolver import find_repo_root
    from osprey.upgrade.gate import refuse_pending_upgrade

    repo_root = find_repo_root(repo)
    refuse_pending_upgrade(repo_root)
    return repo_root


@dataclass(frozen=True)
class ProfileRootsUnread:
    """Why ``profile.yml`` names no facility roots that can be read.

    ``sentence`` says what is wrong and how to repair it.
    """

    sentence: str


def profile_facility_roots(root: Path) -> FacilityRoots | ProfileRootsUnread:
    """The facility roots ``profile.yml`` at *root* names, read raw.

    The content root is the ``facility`` row; the machine root is the same
    tree unless ``machine:`` names another directory, in the profile or in a
    base its ``extends:`` reaches. Both roots are resolved before they are
    compared, as the build compares them, so a machine root reached through a
    symlink overlaps when its target does. The machine root is returned
    resolved. A profile or base that is not a readable mapping, a ``machine:``
    no path can hold, and two roots that overlap, are each a
    :class:`ProfileRootsUnread` with its own repair sentence.
    """
    profile = repo_layout.entry("profile.yml").path
    document = _load(root / profile)
    if not isinstance(document, dict):
        return _no_mapping(profile)
    return _named_roots(root, document)


def overlay_facility_roots(root: Path) -> dict[str, FacilityRoots]:
    """The facility roots each overlay in ``profiles/`` names, keyed by the overlay's path.

    An overlay lies over the profile before ``extends:`` is followed, as the
    build merges them, so its ``machine:`` and its ``extends:`` each replace the
    profile's, and a ``machine:`` in either file beats one in a base. An overlay
    that changes neither answer builds from the profile's tree and is absent
    here. One whose roots cannot be read is absent too: only a build of that
    overlay needs them, and it says what is wrong.
    """
    profile = _load(root / repo_layout.entry("profile.yml").path)
    beneath = profile if isinstance(profile, dict) else {}
    directory = repo_layout.entry("profiles").path
    found: dict[str, FacilityRoots] = {}
    for file in sorted((root / directory).glob("*.yml")):
        document = _load(file)
        if not isinstance(document, dict):
            continue
        if "machine" in document or ("extends" in document and "machine" not in beneath):
            roots = _named_roots(root, {**beneath, **document})
            if isinstance(roots, FacilityRoots):
                found[f"{directory}/{file.name}"] = roots
    return found


@dataclass(frozen=True)
class MachineLine:
    """Where a ``machine:`` is written.

    ``file`` is relative to the deployment, ``value`` is as written, and
    ``line`` counts from 1. ``line`` is ``None`` when the key reaches the
    file's mapping through a YAML merge key rather than a line of its own.
    """

    file: str
    line: int | None
    value: str


def overlay_machine_line(root: Path, overlay: str) -> MachineLine | None:
    """The ``machine:`` line a build of *overlay* takes: its own, or the nearest base's.

    Args:
        root: The deployment.
        overlay: The overlay's path as :func:`overlay_facility_roots` keys it.

    Returns:
        The line, or ``None`` when the overlay's ``machine:`` names no directory.
    """
    file = root.joinpath(*overlay.split("/"))
    document = _load(file)
    if not isinstance(document, dict):
        return None
    if "machine" not in document:
        reached = _nearest_machine(root, document)
        if isinstance(reached, ProfileRootsUnread):
            return None
        file, document = reached
    value = document.get("machine")
    if not isinstance(value, str) or not value.strip():
        return None
    shown = Path(os.path.relpath(file.resolve(), root.resolve())).as_posix()
    return MachineLine(shown, _line_of_machine(file), value)


def _line_of_machine(file: Path) -> int | None:
    """The line stating ``machine:`` in *file*'s mapping; the last, as YAML reads a repeated key."""
    try:
        tree = yaml.compose(file.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except (OSError, ValueError, OverflowError, yaml.YAMLError):
        return None
    if not isinstance(tree, yaml.MappingNode):
        return None
    lines = [key.start_mark.line + 1 for key, _value in tree.value if key.value == "machine"]
    return lines[-1] if lines else None


def _nearest_machine(
    root: Path, document: dict[Any, Any]
) -> tuple[Path, dict[Any, Any]] | ProfileRootsUnread:
    """The file and mapping stating the ``machine:`` that *document*, read as the profile, takes.

    A document stating no ``machine:`` takes the nearest one its ``extends:``
    chain states, each base looked up from the file naming it. A name with no
    file (a bundled preset, which names no machine) and a base already read end
    the chain; the mapping returned then states none.
    """
    named_in = root / repo_layout.entry("profile.yml").path
    read = {named_in.resolve()}
    while "machine" not in document and isinstance(document.get("extends"), str):
        base = _resolved(named_in.parent, document["extends"])
        if base is None or base in read or not os.path.isfile(base):
            break
        read.add(base)
        named_in, document = base, _load(base)
        if not isinstance(document, dict):
            return _no_mapping(os.path.relpath(base, root.resolve()))
    return named_in, document


def _named_roots(root: Path, document: dict[Any, Any]) -> FacilityRoots | ProfileRootsUnread:
    """The roots *document*, read as the profile at *root*, names, or why they cannot be told."""
    reached = _nearest_machine(root, document)
    if isinstance(reached, ProfileRootsUnread):
        return reached
    _file, document = reached
    facility = repo_layout.entry("facility").path
    content = root.joinpath(*facility.split("/"))
    machine = document.get("machine")
    if not isinstance(machine, str) or not machine.strip():
        return FacilityRoots.single(content)
    machine_dir = _resolved(root, machine)
    if machine_dir is None:
        return ProfileRootsUnread(
            f"`machine:` says {machine!r}, which cannot be read as a path; name the directory "
            "holding the machine's facility tree, relative to the deployment",
        )
    resolved_content = content.resolve()
    if machine_dir.is_relative_to(resolved_content) or resolved_content.is_relative_to(machine_dir):
        return ProfileRootsUnread(
            f"the machine root {machine!r} and the deployment's {facility}/ tree overlap, "
            f"so one directory would be read both as machine facts and as the deployment's "
            f"own content; point `machine:` at a directory outside the deployment's "
            f"`{facility}/` tree, and not at a directory holding it",
        )
    return FacilityRoots(machine=machine_dir, content=content)


def _no_mapping(file: str) -> ProfileRootsUnread:
    return ProfileRootsUnread(
        f"{file} cannot be read as a mapping of settings, so where the facility "
        f"tree lies is unknown; make {file} valid YAML with one key per line",
    )


def _resolved(directory: Path, value: str) -> Path | None:
    """*value* below *directory*, links followed; ``None`` when no path can be spelled so."""
    try:
        return (directory / value).resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _load(file: Path) -> Any:
    """The YAML document in *file*, or ``None`` when it cannot be read."""
    try:
        return yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, ValueError, OverflowError, LookupError, AttributeError, yaml.YAMLError):
        # An impossible date is a bare ValueError; an unreadable ``!!bool`` or ``!!timestamp``
        # a KeyError or an AttributeError; an escape past the last character an OverflowError
        # before Python 3.13.
        return None
