**Breaking change:** The Phoebus bridge (the `phoebus` MCP server, its
`phoebus_*` tools and the `PHOEBUS_*` variables the build set) is removed;
CANOPY shows Phoebus screens in the web terminal. `osprey upgrade` deletes its
keys from the profile, the login files and the variants (deployment entry
`039-phoebus-bridge-keys`): `phoebus.*`, `claude_code.servers.phoebus`, a server
with `extends: phoebus` and `approval.tools.phoebus_*`. Delete
`PHOEBUS_BRIDGE_URL`, `PHOEBUS_REQUIRE_HANDLE` and `PHOEBUS_ARCHIVER_URL` from
`.env` yourself.

Upgrade entry: deployment/039-phoebus-bridge-keys
