**Breaking change:** a tier file may no longer set `control_system.type`; set
`control_system.target_switch.start` to `live`, `va` or `standin` instead, which
`osprey init --revalidate` does for a tier set to `epics`,
`virtual_accelerator` or `live_standin`.
