**Breaking change:** `osprey init --revalidate` no longer moves a repository to
the current format. Run `osprey upgrade` for that; revalidate refuses a
repository that still needs it. Revalidate now only refreshes what came from
the presets: it applies what they changed since the repository last took them,
completes `providers.yml`, and with `--preset` switches to another preset.
Deployment entry `038-revalidate-refreshes-presets-only` says so during the
upgrade.

Upgrade entry: deployment/038-revalidate-refreshes-presets-only
