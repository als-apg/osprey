The Config panel, the logbook config editor and the agent's `setup_patch` tool
refuse to set the keys that decide who gets a shell or the admin surface and
who can reach them: `web_terminal.*` (except `port`), `deployment.bind_address`,
`web.terminal`, `web.config_panel.enabled`, `web.scaffold_gallery.write_enabled`,
`web.allow_runtime_panels`, and an application panel's `access`, `agent_routes`
and `confirm_routes`; change them in the profile and rebuild.
