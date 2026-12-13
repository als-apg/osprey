# ruff: noqa: T201 -- the image checks report on the build log
"""The CANOPY panel's image checks: what an image build runs before the image exists.

The panel names two commands in the registry
(:attr:`~osprey.profiles.sidecar_panels.SidecarPanel.image_checks`), and
``Dockerfile.j2`` runs each from the deployment directory, on the tree the image
has just copied in::

    python -I -m osprey.integrations.canopy.image_check library
    python -I -m osprey.integrations.canopy.image_check collections

``library`` holds the screen library the image serves to its write-binding
report (``canopy_mcp.report --check``). ``collections`` holds every facility
collection the image serves to CANOPY's own rules (``canopy_mcp.collections_cli``),
then every screen member to the screens the viewer can open
(:func:`~osprey.integrations.canopy.library.collection_refusals`): a member
is held to that same library, unless it lies below the folder of a screen set
the rendered config declares. Those sets are the host's and the image holds
none of them, so such a member is left unjudged and the check says so; the
host-side build judges it against the set. A deployment without a collections
directory has none to check and says so.

Both run with the CANOPY the image carries. An image without CANOPY serves
neither and has nothing to check: each check says so and passes. Any other
failure, of the probe or of a check (a refused collection included), fails the
build with the check's own exit status. Every skip says so in its own words, so
a build log tells them apart.

``python -I`` keeps the copied deployment tree, which is the working directory,
from shadowing this module or CANOPY; each check runs CANOPY the same way. This
module imports nothing outside the standard library and its package's
stdlib-only names, so it runs in an image whatever else that image lacks. The
collections check alone reads the rendered config, with the YAML reader and
the workspace layout every OSPREY install carries, and only once it knows
CANOPY is there.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from osprey.integrations.canopy import FACILITY_COLLECTIONS_SUBPATH, LIBRARY_SUBPATH
from osprey.integrations.canopy.library import (
    DEPLOYMENT_IGNORED_NAMES,
    IGNORED_NAMES_ENV,
    ScreenSet,
    collection_refusals,
    configured_screen_sets,
    judge,
    scan,
    screen_ids,
)

#: What each check says when the image carries no CANOPY.
LIBRARY_NOT_INSTALLED = "canopy not installed, library not served"
COLLECTIONS_NOT_INSTALLED = "canopy not installed, collections not served"
#: What the collections check says when the deployment has no collections directory.
NO_COLLECTIONS = "no facility collections, none checked"

#: The CANOPY package both checks run.
CANOPY_PACKAGE = "canopy_mcp"
#: The exit status of a refused collection, CANOPY's own for one.
COLLECTIONS_REFUSED = 3
#: What starts each line of a screen member the collections check refuses.
REFUSED_PREFIX = "osprey.canopy.collections: refused: "


def canopy_installed() -> bool:
    """Whether this interpreter sees CANOPY's ``canopy_mcp`` package."""
    return importlib.util.find_spec(CANOPY_PACKAGE) is not None


def check_environment() -> dict[str, str]:
    """The environment each check runs CANOPY in."""
    return {**os.environ, IGNORED_NAMES_ENV: " ".join(DEPLOYMENT_IGNORED_NAMES)}


def _command(module: str, *args: str) -> list[str]:
    """``python -I -m <module> <args>`` under this interpreter."""
    return [sys.executable, "-I", "-m", module, *args]


def library_command() -> list[str]:
    """What the library check runs, from the deployment directory."""
    library = LIBRARY_SUBPATH.as_posix()
    return _command(f"{CANOPY_PACKAGE}.report", library, "--served-at", "library", "--check")


def collections_command() -> list[str]:
    """What the collections check runs of CANOPY, from the deployment directory.

    No ``--library``: the screen members are judged here, where the declared
    screen sets are known (:func:`check_collections`).
    """
    return _command(f"{CANOPY_PACKAGE}.collections_cli", FACILITY_COLLECTIONS_SUBPATH.as_posix())


def declared_sets() -> tuple[ScreenSet, ...]:
    """The screen sets the rendered config in the working directory declares; none without one."""
    from osprey_connectors.workspace import RENDERED_CONFIG_RELPATH

    path = Path(RENDERED_CONFIG_RELPATH)
    if not path.is_file():
        return ()
    import yaml

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return configured_screen_sets(config, Path(), LIBRARY_SUBPATH)


def _run(command: Sequence[str]) -> int:
    """Run *command* in :func:`check_environment`; its exit status."""
    sys.stdout.flush()
    return subprocess.call(list(command), env=check_environment())


def check_library() -> int:
    """The screen library against its write-binding report."""
    if not canopy_installed():
        print(LIBRARY_NOT_INSTALLED)
        return 0
    return _run(library_command())


def check_collections() -> int:
    """Every facility collection against CANOPY's rules, then its screen members.

    A member below a declared set's folder is noted on stdout, a member that
    names nothing is refused on stderr. The status is CANOPY's when its check
    fails, else :data:`COLLECTIONS_REFUSED` for a refused member.
    """
    if not canopy_installed():
        print(COLLECTIONS_NOT_INSTALLED)
        return 0
    if not Path(FACILITY_COLLECTIONS_SUBPATH).is_dir():
        print(NO_COLLECTIONS)
        return 0
    status = _run(collections_command())
    library = Path(LIBRARY_SUBPATH)
    listed = judge(scan(library)).files if library.is_dir() else ()
    screens = screen_ids(path for path, _sha in listed)
    faults, notes = collection_refusals(FACILITY_COLLECTIONS_SUBPATH, screens, declared_sets())
    for note in notes:
        print(note)
    for fault in faults:
        sys.stderr.write(f"{REFUSED_PREFIX}{fault}\n")
    if status:
        return status
    return COLLECTIONS_REFUSED if faults else 0


CHECKS = {"library": check_library, "collections": check_collections}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the one check *argv* names; its exit status, 2 for a bad call."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in CHECKS:
        sys.stderr.write(
            f"usage: python -I -m osprey.integrations.canopy.image_check {{{'|'.join(CHECKS)}}}\n"
        )
        return 2
    return CHECKS[args[0]]()


if __name__ == "__main__":
    sys.exit(main())
