# Finish renaming `nominal` to `start`

The step `behaviours-keys` renamed `nominal`, the value a simulated channel
starts at, to `start`, in `simulation/behaviours.yaml` and in each `simulation`
mapping of `records/channels.yaml`. Each `nominal` it left is listed below with
its file and line. OSPREY reads only `start`.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. A channel that states **both keys**: keep the value the channel should start
   at as `start`, and delete the `nominal` line.
2. A channel that states **only `nominal`**: rename the key to `start`. When the
   file is a link or lies in another git repository, change it there and commit
   in that repository.
3. Run `osprey upgrade` again.
