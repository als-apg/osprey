# Finish renaming `nominal` to `start`

A simulated channel starts at a value, `start` (was `nominal`), or at the
values in a file, `start_file` (was `nominal_file`). It states one of the two.
The step `behaviours-keys` renamed both keys where it could. What it left is
listed below with its file and line.

## How to finish

1. A channel that states **more than one of the four keys**: keep the one the
   channel should start at, a value as `start` or a file as `start_file`, and
   delete the others.
2. A channel that states **only `nominal` or only `nominal_file`**: rename the
   key to `start` or `start_file`. When the file is a link or lies in another
   git repository, change it there and commit in that repository.
3. A **fix** on a channel: do the same under its `fields` or `record`. Its `was`
   repeats what each layer states, so write there what the layer states after
   your change. The build refuses a fix whose `was` differs from the layer.
4. A **file** that is no valid YAML, has the wrong form or cannot be read:
   correct it first. The next run lists the keys in it.
5. Run `osprey upgrade` again.
