# Finish renaming the behaviours file

The step `behaviours-file` renamed `simulation/seeds.yaml` to
`simulation/behaviours.yaml`. It never overwrites a file and never changes
another git repository. What it left is listed below.
OSPREY reads only `simulation/behaviours.yaml`.

## How to finish

1. **Both files exist**: compare them, put every channel you want to keep in
   `simulation/behaviours.yaml`, once each, and delete `simulation/seeds.yaml`.
2. **The file is still at its old path**: `simulation/` is a link or another
   git repository. Rename the file there, with `git mv` when git tracks it, and
   commit in that repository.
3. Run `osprey upgrade` again. A later step renames the key `nominal` inside
   the file; leave it as it is here.
