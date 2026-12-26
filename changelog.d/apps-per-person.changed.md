**Breaking change:** Which apps a login sees is now chosen on the app's
`shown` line in `profile.yml`, where `host` keeps an app on the host render.
Tier files no longer take `apps:`. `osprey upgrade` moves each app so that
every login still sees the apps it had (entry `014-app-lines-to-shown`), and
lists the ones left for you to move by hand (entry
`025-app-lines-to-shown-by-hand`).

Upgrade entry: deployment/014-app-lines-to-shown, deployment/025-app-lines-to-shown-by-hand
