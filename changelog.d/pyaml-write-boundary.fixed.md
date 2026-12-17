A read-write `execute` script can no longer step setpoints through pyAML by
calling `run_tool` itself; pyAML writes now go through only in a
`pyaml_measure` run, as documented.
