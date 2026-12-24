**Breaking change:** a scenario no longer stops a simulated server:
`stopped_servers` stops the build, and the channels that give no answer are
listed under `channel_faults.unreachable`. `osprey upgrade` lists each server a
scenario still stops, for you to choose the channels (facility entry
`013-stopped-servers`).
