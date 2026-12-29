**Breaking change:** In a pyAT model, only the setpoint states how its value is
split between the elements of its `slices`. A readback on the same elements,
`attribute` and `index` that states other weights stops `osprey build`; until now
it kept its start value whatever was written. A readback that states no weights
now follows its setpoint. `osprey upgrade` lists each readback you have to settle.

Upgrade entry: facility/017-wiring-per-quantity, facility/022-readback-weights
