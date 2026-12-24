**Breaking change:** the build stops when `behaviours.yaml` states `linear`,
`gate`, `pulse` or `topoff_lifetime` on a channel a model wires, as it does for
`start` and `topoff`: the model gives the channel its value. Remove the key.
