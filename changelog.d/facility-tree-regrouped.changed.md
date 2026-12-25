**Breaking change:** the facility source tree under `data/facility/` is
regrouped, and a tree still laid out the old way is refused. Sources move:

- `classes.yaml`, `signals.yaml` to `vocabulary/`
- `models.yaml`, `seeds.yaml`, `decks/`, `measurement/`, `scenarios/` to
  `simulation/`
- `fixes.yaml`, `documents.yaml`, `policy.yaml` to `provenance/`
- `benchmarks/cross_paradigm/queries/` to `benchmarks/channel_finder/`

`identity.yaml`, `limits.yaml`, `records/`, `knowledge/`, `ariel/` and
`imported/` stay. Authored `deck:` values change from `decks/<model>.json` to
`simulation/decks/<model>.json`. Every command that reads or writes the tree
(`osprey build`, `osprey validate`, `osprey facility validate`, `show` and
`import`, `osprey scaffold pull`) now stops before reading anything while the
tree is at the old format, and names `osprey upgrade`. Run it to migrate:
`002-regroup-facility-tree` moves the files and rewrites the `deck:` values,
and `003-regroup-facility-tree-by-hand` lists what is left for you, such as a
file present at both an old and a new path. The tree then builds to the same
facts as before. `osprey init` writes the new layout.

App repositories that build trees for `osprey.apps.sdk.testing.write_tree`
update the keys by hand: `models.yaml` becomes `simulation/models.yaml`, and
likewise for the other moved files and directories; `model()` now defaults to
the new models file.

A machine repository mounted from another repository (`machine:`) is moved in
that repository, never by an upgrade of the deployment, which names it instead.
Upgrade OSPREY in every deployment that mounts it first; each deployment's
builds then refuse the machine. Next, run `osprey upgrade` in the machine
repository and commit, then commit the new submodule commit in each deployment.
An older OSPREY reads a moved machine without the moved files and says nothing,
so the upgrade comes first.

Upgrade entry: facility/002-regroup-facility-tree, facility/003-regroup-facility-tree-by-hand
