#!/usr/bin/env python3
"""The osprey-connectors V1 freeze: the public API stays as the V1 contract release states it.

From ``V1_CONTRACT_TAG`` until the maintainer lifts the freeze, the public API of
``osprey_connectors`` does not change (the contribute skill, "osprey-connectors V1
is frozen"). This guard reads the package's source twice with griffe, from the
tag's tree and from the working tree, without importing it, and fails on:

- a public object (a module, a name, a class member) the tag has and the tree
  does not, or the other way round;
- a breaking change griffe finds in what both have: an object of another kind,
  a parameter removed, moved, made required or given another default, a return
  type or a public attribute's value changed, a base class removed.

A public object is one griffe judges public: in ``__all__`` where a module has
one, otherwise not ``_``-prefixed; names re-exported from private modules count
under their public path.

A stated exception to the freeze is an addition accepted into V1 after the tag.
Each one is listed in ``ACCEPTED_NAMES``, exactly, by the path of the new public
name. Anything else at the same path, and any other new name, is a departure
like any other. A type that was widened is listed in ``ACCEPTED_CHANGES``, by its
path and the change in the guard's own words; any other change at the path is a
departure.

While the clone lacks the tag (not cut yet, or tags not fetched) the guard
stands down and says so.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import griffe

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The V1 contract release: its public API is the frozen V1 surface.
V1_CONTRACT_TAG = "osprey-connectors-v2026.12.2"

PACKAGE = "osprey_connectors"
SOURCE = "packages/osprey-connectors/src"
RULE = 'the contribute skill, "osprey-connectors V1 is frozen"'

#: Public names accepted into V1 after the tag: the stated exceptions to the freeze.
#: Each is optional and additive; no existing name, signature or value changes.
ACCEPTED_NAMES: frozenset[str] = frozenset(
    {
        # The element type of a waveform channel, as the view states it.
        "osprey_connectors.simulation.records.ChannelRecord.element_type",
        "osprey_connectors.simulation.view.Channel.element_type",
        # A seed's start value held as an array file in the view.
        "osprey_connectors.simulation.records.SeedRecord.nominal_array",
        "osprey_connectors.simulation.view.ARRAYS_DIR",
        "osprey_connectors.simulation.view.SEEDS_ARRAYS_SCHEMA",
        "osprey_connectors.simulation.view.SimulatorView.seed_array",
        # The archive's size rule for waveforms: the two knobs, what the rule
        # answers for a channel, and how a reduced trace states its reduction.
        "osprey_connectors.simulation.archive.REDUCTION_FIELD",
        "osprey_connectors.simulation.archive.SeedKnobs.stored_waveform",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_max_elements",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_note",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_oversize",
        "osprey_connectors.simulation.archive.StoredWaveform",
        "osprey_connectors.simulation.archive.StoredWaveform.__init__",
        "osprey_connectors.simulation.archive.StoredWaveform.factors",
        "osprey_connectors.simulation.archive.StoredWaveform.metadata",
        "osprey_connectors.simulation.archive.StoredWaveform.reduce",
        "osprey_connectors.simulation.archive.StoredWaveform.reduced",
        "osprey_connectors.simulation.archive.StoredWaveform.shape",
        "osprey_connectors.simulation.archive.StoredWaveform.stored_shape",
        # The cadence of archived waveforms: the knob, the cadence in force
        # and what the archive of a set of waveforms costs at it.
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_cadence_sec",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_cost_notes",
        "osprey_connectors.simulation.archive.SeedKnobs.waveform_grid_s",
        # The run lock, one read-write run per control target, moved from the
        # framework so every driver of a run can take it; its holder record is
        # a stored format every release reads.
        "osprey_connectors.run_lock",
        "osprey_connectors.run_lock.ActionContext",
        "osprey_connectors.run_lock.ActionContext.__init__",
        "osprey_connectors.run_lock.ActionContext.approved_target",
        "osprey_connectors.run_lock.ActionContext.limits_off",
        "osprey_connectors.run_lock.ActionContext.owner",
        "osprey_connectors.run_lock.ActionContext.target",
        "osprey_connectors.run_lock.ActionContext.tool",
        "osprey_connectors.run_lock.BLUESKY_PLAN_TOOL",
        "osprey_connectors.run_lock.ENV_CONTROL_IDENTITY",
        "osprey_connectors.run_lock.GUARDED_RUN_DIR",
        "osprey_connectors.run_lock.GUARDED_RUN_DIR_MODE",
        "osprey_connectors.run_lock.GuardedRunDirError",
        "osprey_connectors.run_lock.LOCK_DIR_ENV_VAR",
        "osprey_connectors.run_lock.LOCK_FILE_NAME",
        "osprey_connectors.run_lock.OspreyRunBusy",
        "osprey_connectors.run_lock.OspreyRunBusy.__init__",
        "osprey_connectors.run_lock.OspreyRunBusy.identity",
        "osprey_connectors.run_lock.OspreyRunBusy.owner",
        "osprey_connectors.run_lock.OspreyRunBusy.pid",
        "osprey_connectors.run_lock.OspreyRunBusy.root",
        "osprey_connectors.run_lock.OspreyRunBusy.started",
        "osprey_connectors.run_lock.OspreyRunBusy.target",
        "osprey_connectors.run_lock.OspreyRunBusy.tool",
        "osprey_connectors.run_lock.OspreyWriteRefused",
        "osprey_connectors.run_lock.OspreyWriteRefused.__init__",
        "osprey_connectors.run_lock.OspreyWriteRefused.channel_address",
        "osprey_connectors.run_lock.OspreyWriteRefused.reason",
        "osprey_connectors.run_lock.guarded_run_dir",
        "osprey_connectors.run_lock.guarded_run_target",
        "osprey_connectors.run_lock.held_context",
        "osprey_connectors.run_lock.lock",
        "osprey_connectors.run_lock.target_limits_off",
    }
)

#: Changes to what the tag has, accepted into V1 after it: path -> the change, as
#: the guard words it. Each widens a type; every value the tag's type takes stays one.
ACCEPTED_CHANGES: dict[str, str] = {
    # The value a simulator model holds for a waveform that states its element
    # type: the flat array of that type, beside the list of every other waveform.
    "osprey_connectors.simulation.values.StoredValue": (
        "Attribute value was changed: float | int | str | list[float] -> "
        "'float | int | str | list[float] | npt.NDArray[np.generic[object]]'"
    ),
}


def has_tag(repo: Path, tag: str) -> bool:
    """Whether the clone at *repo* has *tag*."""
    found = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    return found.returncode == 0


def public_paths(package: griffe.Object | griffe.Alias) -> set[str]:
    """The path of every public object of *package*, class members included.

    A name re-exported from another module counts under the path it is exported
    at; a re-exported module is not walked again under it.
    """
    paths: set[str] = set()
    walked: set[str] = set()

    def walk(obj: griffe.Object | griffe.Alias, path: str) -> None:
        for name, member in obj.members.items():
            try:
                if not member.is_public:
                    continue
                target = member.final_target if member.is_alias else member
            except (griffe.AliasResolutionError, griffe.CyclicAliasError):
                # A re-export of something outside the package: the name is public.
                paths.add(f"{path}.{name}")
                continue
            here = f"{path}.{name}"
            paths.add(here)
            if target.is_module:
                if member.is_alias or target.path in walked:
                    continue
                walked.add(target.path)
                walk(target, here)
            elif target.is_class:
                walk(target, here)

    walk(package, package.path)
    return paths


def _load(repo: Path, tag: str | None) -> griffe.Object | griffe.Alias:
    options = {"resolve_aliases": True, "resolve_external": False, "allow_inspection": False}
    if tag is None:
        return griffe.load(PACKAGE, search_paths=[repo / SOURCE], **options)
    return griffe.load_git(PACKAGE, ref=tag, repo=repo, search_paths=[SOURCE], **options)


def departures(repo: Path, tag: str) -> dict[str, list[str]] | None:
    """Each departure from *tag*'s public API, as path -> what changed; None without the tag."""
    if not has_tag(repo, tag):
        return None
    old, new = _load(repo, tag), _load(repo, None)
    found: dict[str, list[str]] = {}
    for breakage in griffe.find_breaking_changes(old, new):
        # Removals come from the public paths below: griffe misses a name dropped
        # from ``__all__`` whose object stays, and names a re-export by its definition.
        if breakage.kind is griffe.BreakageKind.OBJECT_REMOVED:
            continue
        change = f"{breakage.kind.value}: {breakage.old_value} -> {breakage.new_value}"
        if ACCEPTED_CHANGES.get(breakage.obj.path) == change:
            continue
        found.setdefault(breakage.obj.path, []).append(change)
    was, now = public_paths(old), public_paths(new) - ACCEPTED_NAMES
    # A module or class brings its members; the outermost object is the departure.
    for paths, change in ((now - was, "new public API"), (was - now, "no longer public API")):
        for path in sorted(paths):
            if path.rpartition(".")[0] not in paths:
                found.setdefault(path, []).append(change)
    return found


def check(repo: Path, tag: str) -> list[str] | None:
    """One line per departure from *tag*'s public API; None without the tag."""
    found = departures(repo, tag)
    if found is None:
        return None
    return [f"{path}: {change}" for path, changes in sorted(found.items()) for change in changes]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The osprey-connectors V1 freeze guard.")
    parser.add_argument("--tag", default=V1_CONTRACT_TAG, help="the release to compare with")
    args = parser.parse_args(argv)
    logging.getLogger("griffe").setLevel(logging.ERROR)
    lines = check(REPO_ROOT, args.tag)
    if lines is None:
        print(f"{args.tag} is not in this clone (not cut yet, or tags not fetched): stood down")
        return 0
    if not lines:
        print(f"the public API of {PACKAGE} is as {args.tag} states it")
        return 0
    print(f"the public API of {PACKAGE} departs from {args.tag}; V1 is frozen ({RULE}):")
    for line in lines:
        print(f"  {line}")
    print("Restore the frozen API; a new name can be made private, or wait for v2/.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
