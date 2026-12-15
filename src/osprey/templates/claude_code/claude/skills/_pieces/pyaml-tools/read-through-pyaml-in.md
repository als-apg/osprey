## Read through pyAML in `execute`

- Load a view in `mcp__python__execute`: `Accelerator.load("{pyaml_dir}/<model>/configuration.yaml")` from `pyaml.accelerator`.
- `sr.live` reads the machine; `sr.design` computes on the design lattice and touches no hardware.
