**Breaking change:** The facility file that says how each simulated channel
starts and moves is `simulation/behaviours.yaml` (was `seeds.yaml`), a
channel's starting value is `start` (was `nominal`), and a file that holds it
is `start_file` (was `nominal_file`). `osprey upgrade` renames the file and the
keys, and lists what it leaves to you.

Upgrade entry: facility/005-behaviours-file, facility/006-behaviours-file-by-hand, facility/007-behaviours-keys, facility/010-behaviours-keys-by-hand
