**Breaking change:** The facility file that says how each simulated channel
starts and moves is `simulation/behaviours.yaml` (was `seeds.yaml`), and a
channel's starting value is `start` (was `nominal`); a tree that still holds
`seeds.yaml` or states `nominal` is refused. Run `osprey upgrade` to migrate:
the facility entries `005-behaviours-file` and `007-behaviours-keys` rename
the file and the key (in `simulation/behaviours.yaml`, in the `simulation`
mappings of `records/channels.yaml` and of imported layers, and in the channel
fixes of `provenance/fixes.yaml`, keeping every comment), and
`006-behaviours-file-by-hand` and `010-behaviours-keys-by-hand` list what is
left for you, such as a file present at both paths or a channel that states
both keys.

Upgrade entry: facility/005-behaviours-file, facility/006-behaviours-file-by-hand, facility/007-behaviours-keys, facility/010-behaviours-keys-by-hand
