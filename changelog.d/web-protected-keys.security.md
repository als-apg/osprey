The agent's `setup_patch` tool refuses to set the keys that decide who gets a
shell, which login is the admin's and who can reach them: `web_terminal.*`
(except `port`), `deployment.bind_address`, `web.terminal`,
`web.config_panel.enabled`, `web.allow_runtime_panels`, and an application
panel's `access`, `agent_routes` and `confirm_routes`; change them in the
profile and rebuild.
