The admin login's safety switches are now the **Live switches** row of the
settings page: the admin turns code review or the safety watchdog off for
their own login only, with an optional reason and an optional number of
hours, after which the check comes back on by itself. Without hours it stays
off until turned back on. A banner names the check while it is off, and
**History** lists every move with who, when and the reason when one was
given. A switch that has expired or cannot be read reads as on. On a
multi-user deployment with an admin access level, `osprey build` adds the
`live-switches` service, which keeps the switches under `var/live_switches/`
so a switch-off survives a restart and a rebuild. Only that service binds
the store writable: an admin's terminal reads its own login's switches and
relays each move to the service, which refuses a move made with the
assistant's own credentials. A single-user deployment, or `osprey web` on a
host, keeps the switches in the terminal process, so a switch-off there ends
when the terminal restarts.
