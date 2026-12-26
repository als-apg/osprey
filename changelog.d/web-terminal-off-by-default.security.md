**Breaking change:** The raw terminal beside the agent is off unless a login has
`web.terminal: true`, which the `admin` tier and the `hello-world` preset set.
It lets a login change the deployment, so `osprey build` refuses it on a card
others may open behind a sign-in, on the `default_tier` when `profile.yml`
leaves it off, and on the login in `dispatch.tier`. `osprey upgrade` lists the
files that turn it on for one of these.

Upgrade entry: deployment/052-raw-terminal-on-open-login, deployment/053-web-terminal-and-admin-off
