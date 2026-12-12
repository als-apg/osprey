A dispatch worker's container no longer reads the deployment's env chain
(`.env.shared` and `.env`). `osprey build` and every start write
`.env.dispatch-worker`, holding only the variables the worker's render uses:
what a web terminal on that render is given, the variables its `config.yml`,
`.mcp.json` and Claude Code settings reference, and the worker's own
`DISPATCH_*` and `RETENTION_DAYS`. Forge tokens such as `CHANGE_PROPOSALS_*`
and `PANEL_BUILDER_*` are never copied into it. Where the build reads the
env chain locally, a referenced variable outside the provider catalog that
the chain does not set fails the build by name; in registry mode it warns.
