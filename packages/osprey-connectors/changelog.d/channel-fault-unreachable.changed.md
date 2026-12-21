**Breaking change:** the simulator view's `scenarios.json` is schema
`osprey.facility.scenarios/5`: a scenario's channels that give no answer are
`unreachable` under `channel_faults`, `ScenarioRecord.stopped_servers` and
`simulation.servers.server_addresses` are gone, and `ChannelFault.answers`
says whether a fault still answers. A fault on a channel the deployment does
not simulate is listed apart, under `ScenarioRecord.inactive_channel_faults`
with its model and why it has no effect. Rebuild the view with `osprey build`.
