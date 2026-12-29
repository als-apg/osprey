**Breaking change:** The pyAML view names each magnet after its device id instead
of its setpoint address: `SR:MAG:QF:01:CURRENT:SP` on `SR/QF01` is now `SR_QF01`,
and a corrector for both planes is `<name>_h` and `<name>_v`. The build now
stops when a device has several strength setpoints that are not one per corrector
plane, and when a measurement group names a device whose class is missing or is
no magnet or BPM class.

Upgrade entry: deployment/056-pyaml-names
