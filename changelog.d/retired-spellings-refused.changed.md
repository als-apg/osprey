**Breaking change:** `osprey build` and `osprey validate` refuse a profile that
still uses a retired spelling: the `persona` roster keys and the `personas:`
catalog, a `personas/` directory, `writes_enabled` in any spelling, an
`approval.tools` policy for a switch-governed tool, or a landing section of
`type: apps`. Run `osprey init --revalidate` to rewrite them. Change by hand a
non-empty `control_system.write_tools`, a facility tool that writes but is
missing from its server's `mcp_servers.<server>.writes`, an unknown hook
preset, or an unknown key in an `mcp_servers` entry;
each error names the fix.
