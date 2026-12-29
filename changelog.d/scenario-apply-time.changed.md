**Breaking change:** the active-scenario file records its apply time as
`applied_at=`; `osprey up`, `osprey sim list`, `osprey sim status` and
`osprey sim reset` refuse a file that states `anchor=` and name the line to
write, and `osprey sim apply` writes a new file. The file is on the host, so
`osprey upgrade` says what to do there and changes nothing (deployment entry
`046-scenario-apply-time`).

Upgrade entry: deployment/046-scenario-apply-time
