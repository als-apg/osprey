**Breaking change:** a scenario's errors are read from `errors`, by where each
sits (`channels`, `devices`, `elements`, `places`), and resolved to their
model; a scenario stating `faults`, or an error as a bare value, stops the
build and names what to write instead. Write
`errors: {channels: {<address>: {polarity: -1}}}` where you wrote
`faults: {<model>: {<address>: {polarity: -1}}}`.
