# Finish the move to `tiers/`

The build reads login files from `tiers/` only, one `tiers/<name>.yml` per
login. The entry before this one moved every login file it could out of the
retired `personas/`. This entry is done when `personas/` holds nothing.

## What to do

Each line of the list names one thing left:

- **Both directories hold the same login file.** Compare the two. Put what the
  login should have in `tiers/<name>.yml` and delete `personas/<name>.yml`.
  Check `control_system.writes` in particular: it decides whether the login may
  write to the machine.
- **A file or directory that is not a login file.** Move it out of `personas/`,
  a README for example to the repository's root. Do not put it in `tiers/`,
  where every file is read as a login. A login file ending in `.yaml` moves to
  `tiers/<name>.yml`.
- **`personas` is a link.** Copy the login files it leads to into `tiers/`, then
  delete the link. When it already leads to `tiers/`, only delete it.
- **`personas/` is a separate git repository.** Copy its login files into
  `tiers/`, then remove `personas/`; for a submodule, run `git rm personas`.
- **A login file still to be moved.** `tiers` is a link, a file or a separate
  git repository, so nothing was moved into it. Make `tiers/` a plain directory
  of this repository, then move the file there.

Also search your own scripts and `.gitlab-ci.yml` for `personas/` and write
`tiers/` there. The list does not include those lines.

Run `osprey upgrade` again when the list is empty.
