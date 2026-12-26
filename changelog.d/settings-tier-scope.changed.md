**Breaking change:** a login file under `tiers/` may no longer set a `config:`
key the deployment decides for every login, or a key below one. `osprey build`
and `osprey validate` refuse it, naming the file and line: move the line into
`profile.yml`. `osprey upgrade` lists each one (entry
`032-target-switch-keys-to-profile`). Among the keys a tier file can no longer
set:

- the roster and the login service, such as `modules.web_terminals.users` and
  `modules.web_terminals.default_tier`
- the landing page's notices, `modules.web_terminals.landing.notices`
- `control_system.target_switch.live_gateway_acknowledged`, `drain_timeout_s`,
  `probe_timeout_s` and `probe_interval_s`
- `bluesky.plan_dirs`
- `health.plugins`
- ARIEL paths, such as `ariel.vocabulary.path` and
  `ariel.enhancement_modules.qmd_export.mirror_path`
- `images.tag`
- `system.timezone` and the connector settings under
  `control_system.connector`

Hook declarations (`claude_code.hooks`) and `simulation.models` stay settable
per access level.

Upgrade entry: deployment/032-target-switch-keys-to-profile
