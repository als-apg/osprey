**Breaking change:** a tier file may no longer set `control_system.type`; set
`control_system.target_switch.start` to `live`, `va` or `standin` instead.
`osprey upgrade` does this for a tier set to `epics`, `virtual_accelerator` or
`standin` (entry `018-tier-type-to-start`). It lists every other tier file that
sets the type for you to change (entry `028-tier-type-to-start-by-hand`).

Upgrade entry: deployment/018-tier-type-to-start, deployment/028-tier-type-to-start-by-hand
