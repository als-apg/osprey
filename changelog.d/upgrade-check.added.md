`osprey upgrade --check` shows whether a repository's files are written in the
format the installed OSPREY reads, and lists the changes an older one is behind
on; it writes nothing. The format is recorded in `.osprey/format` for the
deployment and in `.osprey-format` at the root of the facility tree. A tree
only an overlay in `profiles/` names through `machine:`, in the overlay or in an
`extends:` base of it, has a row of its own. A repository with no stamp reads
as format 1.
