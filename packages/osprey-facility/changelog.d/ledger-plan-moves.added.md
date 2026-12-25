An automatic entry's `plan(root)` may map a path to a `str`, the relative path
it moves from: a file, a link or a whole directory. `osprey_facility.ledger`
holds every plan to one set of rules with `check_plan`, and applies a checked
plan with `apply_plan`, which returns the undo: its `restore` puts the tree
back and returns the paths it could not. `osprey upgrade` and `verify_examples`
both run plans through them. A plan is refused, before anything is written,
when a path passes through a symlinked directory or into another git
repository, writes onto a link, moves from a path that does not exist or onto
one that does, or has moves and writes that overlap. An example may hold one
folder per case, `example/<case>/`: `before/` and `after/` for an automatic
entry, and `before/` and `remaining.yml`, the sentences `remaining` lists
there, for a guided one. The single `example/before/` and `example/after/` pair
still works. Example trees now compare hidden files (all but `.git` and the
format stamps) and the set of directories, empty ones included.
