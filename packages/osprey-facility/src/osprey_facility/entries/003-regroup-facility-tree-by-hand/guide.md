# Finish regrouping the facility tree

The step before this one, `regroup-facility-tree`, moved the tree's files into
`vocabulary/`, `simulation/` and `provenance/`. It never overwrites a file and
never moves another git repository, so what it could not decide is listed below
for you. The next entries read the new paths only, so finish this list first.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## Where each path goes

Paths are relative to the facility root (`facility/` in a deployment, or the
root of a machine repository).

| Old path | New path |
| --- | --- |
| `classes.yaml`, `signals.yaml` | `vocabulary/<same>` |
| `models.yaml`, `seeds.yaml` | `simulation/<same>` |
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
4. Run `osprey upgrade` again. A later entry renames `simulation/seeds.yaml`;
   leave it as it is here.
