**Breaking change:** A facility source no longer carries a `schema:` header;
the stamp at the root of the facility tree records the format. A top-level
`schema` key in `identity.yaml`, `limits.yaml`, `simulation/behaviours.yaml`,
`provenance/fixes.yaml`, `provenance/policy.yaml` or a scenario or measurement
file is refused as an unknown key, and `osprey upgrade` deletes the line from
every such file while the tree is stamped below facility format 4.
`osprey_facility.combine.FIXES_HEADER` is removed: `provenance/fixes.yaml`
holds only its `fixes` list.

Upgrade entry: facility/004-retire-source-headers
