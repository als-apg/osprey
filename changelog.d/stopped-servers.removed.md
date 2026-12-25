**Breaking change:** a scenario no longer stops a simulated server:
`stopped_servers` stops the build, and the channels that give no answer are
listed under `channel_faults.unreachable`. `osprey upgrade` replaces each server
with the addresses of the channels it served (facility entry
`013-scenario-servers-and-selections`), and lists, by file and line, each server
it leaves for you (`014-stopped-servers`). It treats every model as simulated,
so a server of a model your deployment does not simulate, which stopped nothing,
can silence channels in the simulator for the first time.

Upgrade entry: facility/013-scenario-servers-and-selections, facility/014-stopped-servers
