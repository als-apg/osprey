  ```

  Do **not** scan `FamName` with substring/regex heuristics to find "the BPMs" — type
  enumeration is authoritative and drift-proof.

- **Look up a single named element by its flat `FamName`** (the harmonized flat names,
  e.g. `BPM03`, `QF07`):

  ```python
