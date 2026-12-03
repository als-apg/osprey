`channel_directory.display.server_health_suffixes` lays the roles a deployment
lists over the default instead of replacing it: `{heartbeat: ":HB"}` changes
the heartbeat and keeps `uptime: UPTIME`. A deployment that listed one role to
drop the other now sets the other to `null`, so `{uptime: ":UP"}` no longer
leaves the default server class without a liveness channel; write
`{heartbeat: null, uptime: ":UP"}`.
