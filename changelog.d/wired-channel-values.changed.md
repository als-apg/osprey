**Breaking change:** the build stops when `behaviours.yaml` states `linear`,
`gate`, `pulse` or `topoff_lifetime` on a channel a model wires, as it does for
`start` and `topoff`: the model gives the channel its value. `osprey upgrade`
lists each one (facility entry `019-wired-channel-values`): remove the key, or
take the channel out of the model's wiring.

Upgrade entry: facility/019-wired-channel-values
