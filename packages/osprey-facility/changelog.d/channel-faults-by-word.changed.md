**Breaking change:** a scenario's `channel_faults` is read keyed by the fault
word, each word listing addresses and selections, and resolved to
`{<address>: <word>}` by `osprey_facility.scenario_channels.channel_faults`; the
form keyed by address, `stopped_servers` and a selection that names a model
stop the build and name what to write instead.
