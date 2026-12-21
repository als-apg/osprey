**Breaking change:** The facility slot `seeds` (`simulation/seeds.yaml`) is now
`behaviours` (`simulation/behaviours.yaml`) and a behaviour's `nominal` and
`nominal_file` are `start` and `start_file`; the old path and keys are refused
with a message naming the new ones.
