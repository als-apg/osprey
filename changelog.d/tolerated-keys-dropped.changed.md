`osprey upgrade` deletes profile keys that no longer do anything:
`web.bar_items`, `web.ui_mode`, `artifact_server.example_artifact`,
`web.panels.lattice`, `lattice_dashboard`, `lattice` in `web_panels`, and
`default_panel: lattice` where the profile does not name the `lattice`
application (deployment entry 021).
