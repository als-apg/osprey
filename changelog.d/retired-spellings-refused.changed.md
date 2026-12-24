**Breaking change:** retired profile spellings are no longer read. These are the
old roster keys and catalog, the old layer directory, `writes_enabled` in any
spelling, an `approval.tools` policy for a switch-governed tool, and a landing
section of `type: apps`. `osprey build` and `osprey validate` stop until
`osprey upgrade` has brought the repository forward; it rewrites them
(deployment entries 006, 008, 009, 010 and 019). It stops and lists what it
cannot decide, such as a login file both directories hold, for you to change by
hand (entries 007, 022 and 023). Written into a profile again, a write or
approval key, or a login's tier under its old name, is still refused. Change
by hand a non-empty `control_system.write_tools` (entry 031), a facility tool
that writes but is missing from its server's `mcp_servers.<server>.writes`, a
`writes_check` hook preset on a facility server (declare `writes:` instead), an
unknown hook preset, or an unknown key in an `mcp_servers` entry. Each of these
is refused with an error that names the key and its fix.
