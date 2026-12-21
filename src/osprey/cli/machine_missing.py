"""What to do when ``machine:`` names a directory that holds no machine.

The build refuses such a profile and ``osprey upgrade --check`` reports it;
both say the same remedy, built here. Reads the filesystem and
:mod:`osprey.repo_layout` only, so a read-only command may use it without
loading the build.
"""

from __future__ import annotations

from pathlib import Path

from osprey import repo_layout

__all__ = ["machine_missing_remedy"]


def machine_missing_remedy(named: str, machine: Path) -> str:
    """The remedy for a machine root that holds no ``identity.yaml``.

    Args:
        named: The machine root as the profile names it, without a trailing
            slash.
        machine: The machine root, resolved.

    Returns:
        The sentence that says where ``machine:`` should point. When the
        named directory holds a facility directory at the facility row's
        path, or at a former location of that row, the sentence names it:
        ``machine:`` then likely names the repository top. Otherwise it says
        where a machine repository holds its facility.
    """
    facility_in_repo = repo_layout.entry("facility").path
    # A machine repository is another deployment root on its own release: its
    # facility sits at the facility row's path, or at that row's former
    # location on a release before the move.
    spellings = (facility_in_repo, *repo_layout.former_locations(facility_in_repo))
    found = next((rel for rel in spellings if machine.joinpath(*rel.split("/")).is_dir()), None)
    if found is not None:
        hint = (
            f"; {named}/{found} exists, so `machine:` likely names the repository "
            f"top instead of its facility directory: state `machine: {named}/{found}`"
        )
    else:
        hint = "; a machine repository holds it at " + " or ".join(
            f"`<machine>/{rel}`" for rel in spellings
        )
    return (
        "point `machine:` at the machine repository's facility directory "
        "(the one holding identity.yaml); for a git submodule, run "
        "`git submodule update --init`" + hint
    )
