# Finish renaming the behaviours file

The step before this one, `behaviours-file`, renamed `simulation/seeds.yaml` to
`simulation/behaviours.yaml`. It never overwrites a file and never changes
another git repository, so what it could not decide is listed below for you.
OSPREY reads only `simulation/behaviours.yaml`.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **Both files exist**: compare them, put every channel you want to keep in
   `simulation/behaviours.yaml`, once each, and delete `simulation/seeds.yaml`.
2. **The file is still at its old path**: `simulation/` is a link or another
   git repository. Rename the file there, with `git mv` when git tracks it, and
   commit in that repository.
3. Run `osprey upgrade` again. A later entry renames the key `nominal` inside
   the file; leave it as it is here.
