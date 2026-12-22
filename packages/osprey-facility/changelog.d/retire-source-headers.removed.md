A facility source no longer carries a `schema:` header; the stamp at the root
of the facility tree records the format. A top-level `schema` key in
`identity.yaml`, `limits.yaml`, `simulation/behaviours.yaml`,
`provenance/fixes.yaml`, `provenance/policy.yaml` or a scenario or measurement
file is refused naming the file, with the fix "remove the `schema:` line", and
`osprey upgrade` deletes the line from every such file while the tree is
stamped below facility format 3. `osprey_facility.combine.FIXES_HEADER` is
removed: `provenance/fixes.yaml` holds only its `fixes` list.
