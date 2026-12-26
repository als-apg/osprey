**Breaking change:** the deployment root no longer has a `data/` directory,
and the `data:` profile key is retired. Sources move:

- `data/facility/` to `facility/`
- `data/landing/` to `web/landing/`
- `data/canopy/` (`library/`, `collections/`, `theme/`) to `web/canopy/`
- `data/<lane>_curve/` certificate directories from before the runtime move to
  `var/runtime/<lane>_curve/`

The render still writes these trees under `build/data/`, at the paths it wrote
them before. Content at the top of `data/` outside these trees no longer
reaches the render; content the render must see goes under `facility/`. The
`data/raw/` convention is retired: `data/raw/` is handled like any other
leftover.

Every command that reads the deployment root, `osprey set` included, now stops
before reading anything when a retired path, a `data:` line or anything else
left in `data/` is present, and names `osprey upgrade`. Run it to migrate:
`002-regroup-deployment-root` moves the files, rewrites the profile values that
name a moved path (keeping a `./` prefix) and deletes the `data:` line, and
`004-regroup-deployment-root-by-hand` lists what is left for you. The run stops
at that list until it is empty; run `osprey upgrade` again to go on.

A `data:` value that names one other directory inside the repository is
followed: the facility and web content move out of that directory, and the
line is deleted once the directory holds nothing else.

Left for you, never moved or guessed:

- a file present at both its old and its new path
- anything else still in `data/`, listed by name; only the `data/README.md`
  osprey shipped, unmodified, is deleted
- absolute and `{project_root}/` profile values that name a moved path
- a `data:` value naming different directories in different profile documents,
  or a directory that holds or lies inside a current entry: nothing is moved
  from it; move what it held by hand, then delete the line
- a `data:` value naming another repository, listed by
  `030-regroup-pipeline-and-foreign-data`

Certificates are moved as they are, without minting new keys, and a set is
never split over two directories. `osprey up` moves none: it refuses a repo
that still holds the old directories.

The image's copy of the repository moves with it, so tooling that spells
source paths as `/app/<project>/data/...` inside the image now spells them
`/app/<project>/facility/...` or `/app/<project>/web/...`; paths under
`build/data/` do not change. `osprey.apps.sdk.testing.synthetic_deployment`
places the facility tree at `facility/`.

Upgrade entry: deployment/002-regroup-deployment-root, deployment/004-regroup-deployment-root-by-hand, deployment/030-regroup-pipeline-and-foreign-data
