**Breaking change:** `facility.json` is now `osprey.facility.facility/5`, since a
channel's `simulation.nominal` and `simulation.nominal_file` are `start` and
`start_file`; `osprey_facility.reading` reads `/5` only, and a `/4` document is
refused with a message to rebuild it.
