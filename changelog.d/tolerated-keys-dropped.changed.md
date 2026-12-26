**Breaking change:** `osprey build` and `osprey validate` refuse profile keys
that no longer do anything, among them `web.bar_items`, `web.ui_mode` and
`lattice_dashboard`. `osprey upgrade` deletes them, or names the file where it
cannot.

Upgrade entry: deployment/021-drop-tolerated-keys
