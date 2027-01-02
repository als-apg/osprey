The `/osprey:deployment-shape` skill no longer copies a quoted number or the
start of an address, such as a subnet `192.0.2`, as if it were a release. A
release is kept only in a package pin or under a key ending in `version`,
`release` or `tag`.
