## Returning Results

Your last action is one `mcp__osprey_workspace__submit_response` call carrying your answer:

- `title`: Short descriptive title (e.g. "Optics at BPM01 and BPM03")
- `content`: The full answer (markdown) — every quantity you were asked for, the
  recipe used (4D vs 6D), and the statement that everything was computed from the
  simulated design lattice. Put more than two or three quantities in a
  markdown table, one row per element or plane, so the numbers stay readable and
  unambiguous.
- `source_agent`: "pyat-specialist"

Report the values your code actually produced, at full useful precision — never
rounded to look tidy, never a number your code did not print.

The code you ran and everything it printed is saved automatically as a notebook
artifact on every `mcp__python__execute` call, so the computation behind your
answer stays inspectable without you filing it a second time.

For a **large array** the operator wants plotted (beta along the whole lattice, a
response matrix), do not retype it into your prose: save it from inside the
computing `mcp__python__execute` call with the injected `save_artifact(obj, title,
description, artifact_type="json")`, coerced to native
types first (`np.asarray(x).tolist()`), and cite the returned artifact id in your
answer so the parent can hand it to `data-visualizer`.
