**Breaking change:** The facility file is now `osprey.facility.facility/7` and a
wiring record of several inputs states its own setpoint as `setpoint`, the
address of one of its inputs or `null` for none; the build refuses it without
the key. `osprey upgrade` writes what each record had, its first input
(facility entry `026-record-setpoint`), and lists the records it leaves for you
(`027-record-setpoint-by-hand`).

Upgrade entry: facility/026-record-setpoint, facility/027-record-setpoint-by-hand
