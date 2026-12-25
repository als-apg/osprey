# Finish renaming `nominal` to `start`

The step `behaviours-keys` renamed `nominal`, the value a simulated channel
starts at, to `start`. It did so in `simulation/behaviours.yaml`, in each
`simulation` mapping of `records/channels.yaml` and of an imported layer's
`channels.yaml`, and in each fix on a channel in `provenance/fixes.yaml`. Each
`nominal` it left is listed below with its file and line. OSPREY reads only
`start`.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. A channel that states **both keys**: keep the value the channel should start
   at as `start`, and delete the `nominal` line.
2. A channel that states **only `nominal`**: rename the key to `start`. When the
   file is a link or lies in another git repository, change it there and commit
   in that repository.
3. A **fix** on a channel: do the same under its `fields` or `record`. Its `was`
   repeats what each layer states, so write there what the layer states after
   your change. The build refuses a fix whose `was` differs from the layer.
4. Run `osprey upgrade` again.
