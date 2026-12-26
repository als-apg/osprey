**Breaking change:** retired profile spellings are no longer read. These are
the old roster keys and catalog, the old layer directory, `writes_enabled` in
any spelling, an `approval.tools` policy for a switch-governed tool, and a
landing section of `type: apps`. `osprey build` and `osprey validate` stop
until `osprey upgrade` has brought the repository forward; it rewrites them. It
stops and lists what it cannot decide, such as a login file both directories
hold, for you to change by hand. Written into a profile again, a write or
approval key, or a login's tier under its old name, is still refused. Change by
hand a non-empty `control_system.write_tools`, a facility tool that writes but
is missing from its server's `mcp_servers.<server>.writes`, a `writes_check`
hook preset on a facility server (declare `writes:` instead), an unknown hook
preset, or an unknown key in an `mcp_servers` entry. Each of these is refused
with an error that names the key and its fix.

Upgrade entry: deployment/006-personas-dir-to-tiers, deployment/007-personas-dir-to-tiers-by-hand, deployment/008-roster-keys-to-tier, deployment/009-writes-enabled-to-writes, deployment/010-drop-governed-approval-policies, deployment/019-landing-group-type-shared, deployment/022-roster-keys-to-tier-by-hand, deployment/023-writes-enabled-to-writes-by-hand, deployment/031-write-tools-to-server-writes <!-- retired-spelling -->
