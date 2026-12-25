**Breaking change:** `osprey upgrade` deletes profile keys that no longer do
anything: `web.bar_items`, `web.ui_mode`, `artifact_server.example_artifact`,
`web.panels.lattice`, `lattice_dashboard`, `lattice` in `web_panels`, and
`default_panel: lattice` where the profile does not name the `lattice`
application (deployment entry `021-drop-tolerated-keys`). It also deletes the
comment `osprey init` wrote about `control_system.write_tools`, unless you
edited it.

Upgrade entry: deployment/021-drop-tolerated-keys
