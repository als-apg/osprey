**Breaking change:** a login file under `tiers/` may no longer set a `config:`
key the deployment decides for every login, or a key below one. `osprey build`
and `osprey validate` refuse it, naming the file and line: move the line into
`profile.yml`. Among the keys a tier file can no longer set:

- the roster and the login service, such as `modules.web_terminals.users` and
  `modules.web_terminals.default_tier`
- the landing page's notices, `modules.web_terminals.landing.notices`
- `bluesky.plan_dirs`
- `health.plugins`
- ARIEL paths, such as `ariel.vocabulary.path` and
  `ariel.enhancement_modules.qmd_export.mirror_path`
- `images.tag`
- `system.timezone` and the connector settings under
  `control_system.connector`

Hook declarations (`claude_code.hooks`) and `simulation.models` stay settable
per access level.
