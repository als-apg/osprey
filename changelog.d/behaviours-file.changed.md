**Breaking change:** The facility file that says how each simulated channel
starts and moves is `simulation/behaviours.yaml` (was `seeds.yaml`), and a
channel's starting value is `start` (was `nominal`, and `start_file` for
`nominal_file`); a tree that still holds `seeds.yaml` or states `nominal` is
refused with a message naming the new spelling.
