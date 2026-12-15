**Breaking change:** `osprey build` and `osprey validate` refuse a profile that
still uses a retired spelling: the old roster keys and catalog, the old layer
directory, `writes_enabled` in any spelling, an `approval.tools` policy for a
switch-governed tool, or a landing section of `type: apps`. Run
`osprey init --revalidate` to rewrite them. Change by hand a non-empty
`control_system.write_tools`, a facility tool that writes but is missing from
its server's `mcp_servers.<server>.writes`, a `writes_check` hook preset on a
facility server (declare `writes:` instead), an unknown hook preset, or an
unknown key in an `mcp_servers` entry. Each error names the key and its fix.
