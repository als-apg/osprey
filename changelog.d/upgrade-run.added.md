`osprey upgrade` brings a repository to the formats the installed OSPREY
reads: it applies the automatic changes, stops at the first change to be made
by hand with its guide and what is left to do, and records in `.osprey/format`
the OSPREY release CI installs. A facility tree that lies outside the
repository is never written; the command prints where to run the upgrade
instead. A tree only an overlay in `profiles/` names through `machine:` is
upgraded with the rest, unless it lies in another repository. `osprey upgrade --json` without `--check` is a usage error.
