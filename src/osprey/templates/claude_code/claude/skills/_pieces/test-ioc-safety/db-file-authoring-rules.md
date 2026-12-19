## DB file authoring rules (recap)

When you're asked to add new test PVs to the DB file:

- Descriptive names with the test prefix: `OSPREY:TEST:TEMP:READING`.
- DESC field ≤ 39 ASCII chars. Truncate before saving if longer.
- No UTF-8 multibyte chars anywhere (°, µ, etc. — write "deg" and "u").
- No `$(...)` in comments. Use plain prose.
- Prefer `ai` / `ao` records for numeric values; `stringin` / `stringout` for text; `bi` / `bo` for booleans.
- For simulated time-varying values, use the built-in `sim` device support on `ai` records rather than a separate simulation IOC.

---
