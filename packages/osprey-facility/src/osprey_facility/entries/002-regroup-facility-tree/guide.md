# Regroup the facility tree

This entry brings a facility source tree to facility format 2. The tree's
files are regrouped into three folders, and every command that reads or writes
the tree (`osprey build`, `osprey validate`, `osprey facility validate`, `show`,
`import`, `osprey scaffold pull`) refuses a tree still laid out the old way.

## Already done?

A tree already in the regrouped layout has nothing left to do: if none of the
old paths below exists, and no authored `deck:` value starts with `decks/`, the
tree is at format 2. Trees made by `osprey init`, or revalidated, on recent
OSPREY may read as an older format and still need no change.

## What moved

Paths are relative to the facility root (`facility/` in a deployment, or the
root of a machine repository).

| Old path | New path |
| --- | --- |
| `classes.yaml` | `vocabulary/classes.yaml` |
| `signals.yaml` | `vocabulary/signals.yaml` |
| `models.yaml` | `simulation/models.yaml` |
| `seeds.yaml` | `simulation/seeds.yaml` |
| `decks/` | `simulation/decks/` |
| `measurement/` | `simulation/measurement/` |
| `scenarios/` | `simulation/scenarios/` |
| `fixes.yaml` | `provenance/fixes.yaml` |
| `documents.yaml` | `provenance/documents.yaml` |
| `policy.yaml` | `provenance/policy.yaml` |

`identity.yaml`, `limits.yaml`, `records/`, `knowledge/`, `ariel/` and
`imported/` stay where they are. Each authored `deck:` value changes from
`decks/<model>.json` to `simulation/decks/<model>.json`. The benchmark query
move (`benchmarks/cross_paradigm/queries/` to `benchmarks/channel_finder/`) is
recorded by the deployment's format-2 entry. A later facility entry renames
`simulation/seeds.yaml` to `simulation/behaviours.yaml`; this entry stops at
`simulation/seeds.yaml`.

`example/before/` and `example/after/` show the smallest tree before and after.

## How to finish

1. Upgrade OSPREY first. The refusal and `--revalidate` come with the new
   OSPREY, and an older OSPREY reads a moved tree without the moved files.
2. Run `osprey init --revalidate <repo>` with the new OSPREY. It moves every
   file in the table and rewrites the `deck:` values. Instead, you may run any
   command that reads the tree and paste the block it prints: the `mkdir -p`,
   `git mv` (or `mv`) and `deck:` edit lines, ending with
   `osprey init --revalidate <repo>` when nothing listed needs you first.
3. A file present at both its old and its new path is reported and left to you.
   Keep the one you mean, delete the other, and run the command again.
4. Run `osprey build`; the tree builds to the same facts as before. Commit.

### A machine repository mounted with `machine:`

A machine repository mounted from another repository is moved in that
repository, never by `--revalidate` in the deployment, which lists it under
what is left for you. Keep this order:

1. Upgrade OSPREY in every deployment that mounts the machine repository.
   Their builds then refuse the machine and print the commands that move it.
2. In the machine repository: upgrade OSPREY, run
   `osprey init --revalidate` (or the printed commands), commit.
3. In each deployment, commit the new submodule commit.

### App repositories

An app repository that builds trees for `osprey.apps.sdk.testing.write_tree`
updates its keys by hand: `models.yaml` becomes `simulation/models.yaml`, and
likewise for every other row in the table. `model()` defaults to the new
models file.
