**Breaking change:** The admin login's safety switches and audit list are off
when `web.config_panel.enabled` is absent, so a profile that offers them states
it; the `hello-world` preset turns it on, with the raw terminal.

Upgrade entry: deployment/053-web-terminal-and-admin-off
