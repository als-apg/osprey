"""The two facility roots of a deployment and the predicates that walk them.

A deployment's facility facts live in one tree, ``facility/``, unless its
profile names a **machine root** (the ``machine:`` key). Then the machine facts
(identity, classes, records, imported layers, models, decks, seeds, limits,
scenarios, measurement, fixes) are read from the machine root, and the
deployment's own content is read from the **content root**, ``facility/``.
Without the key the one tree plays both roles: :meth:`FacilityRoots.single`.

Everything here is path arithmetic on relative paths; nothing touches the disk.
Every copy, hash and fold of the machine root filters its entries through
:func:`is_machine_entry`, so the digest, the profile-input fold, the render copy
and image staging agree on what a machine fact is. The engine packages a tree
declares (``simulation/engines.yaml``) are not machine entries: they reach the
engine image only through its build context, never a render or a digest.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath

from osprey_facility import source_tree

__all__ = [
    "DEPLOYMENT_CONTENT_DIRS",
    "FacilityRoots",
    "is_machine_entry",
    "is_vcs_metadata",
]

DEPLOYMENT_CONTENT_DIRS: tuple[str, ...] = tuple(
    dict.fromkeys(
        source_tree.path(row.name).split("/", 1)[0] for row in source_tree.slots() if row.content
    )
)
"""The top-level directories of a facility tree that belong to the deployment.

The first path segment of each content slot of the tree's layout declaration,
once each, in declaration order: ``knowledge/``, ``ariel/`` and ``benchmarks/``.
They are what a deployment writes about its own use of the machine rather than
what the machine is: ``knowledge/`` is the operators' notes the agent reads,
``ariel/`` the logbook vocabulary of the deployment's ARIEL service, and
``benchmarks/`` the query datasets the deployment scores its agent against. Two
deployments mounting the same machine differ in all three and agree on
everything else, so everything else is a machine fact. While mounted they are
read from the content root only, and the same names inside the machine root
are skipped.
"""

_VCS_METADATA = ".git"


@dataclass(frozen=True)
class FacilityRoots:
    """Where a deployment reads machine facts and where it reads its own content.

    ``machine`` holds the machine facts; ``content`` holds the deployment's
    :data:`DEPLOYMENT_CONTENT_DIRS`. They are the same directory for a
    single-tree deployment. ``engine_paths`` are the source directories and
    wheels the machine root declares as engine packages, relative to it; they
    are filled once by :func:`osprey_facility.engine_packages._with_engine_paths`.
    """

    machine: Path
    content: Path
    engine_paths: tuple[PurePosixPath, ...] = ()

    @property
    def mounted(self) -> bool:
        """True when the machine root is a separate tree from the content root."""
        return self.machine != self.content

    @classmethod
    def single(cls, path: Path, engine_paths: tuple[PurePosixPath, ...] = ()) -> FacilityRoots:
        """One facility tree playing both roles, as every deployment without ``machine:``."""
        return cls(machine=path, content=path, engine_paths=engine_paths)


def is_vcs_metadata(rel: PurePath) -> bool:
    """True when ``rel`` is, or lies inside, a ``.git`` entry at any depth.

    ``.git`` may be a directory (a clone) or a file (a submodule or worktree
    pointer); both are version control, never facts. ``.gitignore``,
    ``.gitattributes`` and ``.github`` are ordinary files and are not matched.
    """
    return _VCS_METADATA in rel.parts


def is_machine_entry(roots: FacilityRoots, rel: PurePath) -> bool:
    """True when ``rel`` (relative to ``roots.machine``) is a machine fact.

    VCS metadata never is. When mounted, a top-level content directory is not
    either, because the deployment's own copy in the content root is the one
    read; a content name deeper down (``imported/x/knowledge/a.yaml``) stays a
    machine entry. A single tree keeps its content directories, as today. A
    declared engine path or wheel, and everything under it, never is, mounted or
    not.
    """
    if is_vcs_metadata(rel):
        return False
    if any(rel.parts[: len(declared.parts)] == declared.parts for declared in roots.engine_paths):
        return False
    return not (roots.mounted and rel.parts and rel.parts[0] in DEPLOYMENT_CONTENT_DIRS)
