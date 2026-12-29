## Correct through `pyaml_correct` and `pyaml_apply`

- A correction is two calls: compute, show the numbers, then apply.
- `mcp__python__pyaml_correct(tool, target, model, measured)` computes one correction from the view's `trm.json` (`tune`) or `crm.json` (`chromaticity`). It runs read-only and asks for no approval.
  - `target`: `[x, y]`, the tune or chromaticity to correct to.
  - `measured`: the present chromaticity `[x, y]` from a `pyaml_measure` `chromaticity` result; required for `chromaticity`. A tune correction reads the tune monitor; omit `measured`.
  - A view built without a correction (no response matrix, or one of rank below 2) refuses it; the `osprey build` notes say why.
- Show the operator `present`, `target`, `predicted` and each setpoint's `before` and `after` from the result before applying.
- `mcp__python__pyaml_apply(record)` writes the record `pyaml_correct` returned, as one batch under the control target's run lock, and waits for each readback to settle. Every call asks for approval; the prompt lists every setpoint with its value before and after.
- `pyaml_apply` refuses a record whose starting setpoints the machine no longer holds, each within its settle bound, and a record computed on another view. Compute again then.
- `moved` lists every setpoint written with its value before the call; report it to the operator when `completed` is false.

---
