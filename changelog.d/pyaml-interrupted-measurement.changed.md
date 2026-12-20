A bipolar `orm` or `dispersion` measurement that stops or fails now writes the
setpoint it was stepping back to its value before the measurement, as `trm` and
`crm` by magnet and `chromaticity_monitor` already did; a unipolar `orm` or
`dispersion`, a `trm` or `crm` by group and a killed run still leave it where it
stopped. Every `pyaml_measure` result names the setpoints written back in
`restored`.
