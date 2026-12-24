**Breaking change:** a scenario's errors are read from `errors`, by where each
sits (`channels`, `devices`, `elements`, `places`), and resolved to their
model; a scenario stating `faults`, or an error as a bare value, stops the
build. Write
`errors: {channels: {<address>: {polarity: -1}}}` where you wrote
`faults: {<model>: {<address>: {polarity: -1}}}`. The upgrade entry
`009-scenario-errors-address-keys` makes that move for every address a channel
record of the tree lists; elements, `lattice` and every other entry stay under
`faults` for the guided entry `012-scenario-errors-by-location`.
