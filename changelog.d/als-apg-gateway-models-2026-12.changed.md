The `als-apg` provider follows the ALS-APG gateway's model list as of 2026-12-02. Its
default model is `claude-sonnet-5-5` and its health check pings `claude-haiku-5-5`. The
catalog lists `claude-fable-5-2` and `ergo-1-0`, and drops `claude-fable-5-1`,
`claude-sonnet-5` and `claude-haiku-4-5-20251001`. The gateway no longer serves the first
two, so a project whose own `providers.yml` names either one on `als-apg` gets a
model-not-found error until it switches.
