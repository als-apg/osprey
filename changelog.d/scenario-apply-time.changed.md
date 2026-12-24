**Breaking change:** the active-scenario file records its apply time as
`applied_at=`; `osprey up`, `osprey sim list`, `osprey sim status` and
`osprey sim reset` refuse a file that states `anchor=` and name the line to
write, and `osprey sim apply` writes a new file.
