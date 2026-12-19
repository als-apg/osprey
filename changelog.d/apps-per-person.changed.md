**Breaking change:** Which apps a login sees is now chosen on the app's
`shown` line in `profile.yml`, where `host` keeps an app on the host render.
Tier files no longer take `apps:`. Run `osprey init --revalidate` to migrate an
existing project.
