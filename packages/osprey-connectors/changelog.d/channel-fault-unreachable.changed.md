**Breaking change:** the simulator view's `scenarios.json` is schema
`osprey.facility.scenarios/5`: a scenario's channels that give no answer are
`unreachable` under `channel_faults`, `ScenarioRecord.stopped_servers` and
`simulation.servers.server_addresses` are gone, and `ChannelFault.answers`
says whether a fault still answers. Rebuild the view with `osprey build`.
