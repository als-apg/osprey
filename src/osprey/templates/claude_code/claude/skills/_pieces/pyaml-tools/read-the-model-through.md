## Read the model through `model_response_matrix`

- `mcp__python__model_response_matrix(model, correctors)` solves a simulated model's orbit response on the model's own deck. It writes nothing and asks for no approval.
- Each corrector steps by the measurement file's `corrector_delta`, converted to the corrector's hardware unit; each entry is a readback change in its hardware unit per setpoint change in its own.
- `rows` and `columns` name each monitor readback and each corrector by address and device id.
- A corrector with no solve has no column; `missing` names it with the engine's text: name every entry to the operator (see the Partial answers rule); never read a missing column as zero response.
- A solve longer than the executor's timeout is stopped and refused; name fewer correctors.

---
