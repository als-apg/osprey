**Breaking change:** `channel_directory.display.server_health_suffixes` lays
the endings a deployment states over the defaults instead of replacing them:
`{heartbeat: ":HB"}` keeps `uptime: UPTIME`, and `null` switches one off.
`osprey upgrade` states both endings where one block sets them, and lists what
it leaves to you.

Upgrade entry: deployment/048-server-health-suffixes, deployment/049-server-health-suffixes-by-hand
