# Finish regrouping the facility tree

The step `regroup-facility-tree` moved the tree's files into `vocabulary/`,
`simulation/` and `provenance/`. It never overwrites a file and never moves
another git repository. What it left is listed below.

## Where each path goes

Paths are relative to the facility root (`facility/` in a deployment, or the
root of a machine repository).

| Old path | New path |
| --- | --- |
| `classes.yaml`, `signals.yaml` | `vocabulary/<same>` |
| `models.yaml` | `simulation/models.yaml` |
| `seeds.yaml` | `simulation/seeds.yaml`, which a later step renames to `simulation/behaviours.yaml` |
| `decks/`, `measurement/`, `scenarios/` | `simulation/<same>/` |
| `fixes.yaml`, `documents.yaml`, `policy.yaml` | `provenance/<same>` |
| `benchmarks/cross_paradigm/queries/` | `benchmarks/channel_finder/` |

## How to finish

1. Two files that **both exist**: compare them, put what you want to keep at
   the new path, and delete the old one.
2. A path that is or holds **another git repository**: move it with
   `git mv <old> <new>` when it is a submodule, else with `mv`.
3. A **`deck:` value**: change it as listed, once the deck file is under
   `simulation/decks/`.
4. Run `osprey upgrade` again.
