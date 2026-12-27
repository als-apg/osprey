**Breaking change:** The facility file is now `osprey.facility.facility/6` and a
wiring record is one quantity of the device or place it drives, with the
channels that set it under `inputs` and those that read it under `reads`.
`osprey upgrade` rewrites a facility written with one record per address
(facility entry `017-wiring-per-quantity`) and lists, by file and line, each
record and fix it leaves for you (`018-wiring-per-quantity-by-hand`).

Upgrade entry: facility/017-wiring-per-quantity, facility/018-wiring-per-quantity-by-hand
