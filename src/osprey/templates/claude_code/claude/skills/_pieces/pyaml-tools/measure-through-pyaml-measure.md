## Measure through `pyaml_measure`

- Every measurement goes through `mcp__python__pyaml_measure`. Never step setpoints for a measurement in `mcp__python__execute`: pyAML writes there are refused.
- `pyaml_measure` steps the setpoints under the control target's run lock. An interrupted bipolar `orm` or `dispersion` writes the setpoint it was stepping back to its value before the measurement; any other run that stops or fails leaves each setpoint where it stopped.
- Every call asks for approval. The prompt shows the model, the kind, the pyAML view's digest and every setpoint it steps; the measurement runs only on that view.
- Arguments:
  - `kind`: one of the kinds below.
  - `model`: the model; omit when only one model has a pyAML view.
