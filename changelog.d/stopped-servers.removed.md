**Breaking change:** a scenario no longer stops a simulated server:
`stopped_servers` stops the build, and the channels that give no answer are
listed under `channel_faults.unreachable`. The example scenario
`bts-server-stopped` is now `bts-unreachable`.
