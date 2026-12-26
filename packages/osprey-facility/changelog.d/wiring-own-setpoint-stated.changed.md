**Breaking change:** `facility.json` is now `osprey.facility.facility/7`: a wiring
record of several inputs states `setpoint`, the address of the input that is the
quantity's own setpoint or `null` for none, and the build refuses such a record
without the key.

Upgrade entry: facility/026-record-setpoint, facility/027-record-setpoint-by-hand
