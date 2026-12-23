## Checking what a plan actually does

When the question is what a specific parameter means, which channels a plan
touches, or whether it really matches what was asked for, **read the plan**:
`get_plan_source(name)` returns the file's own text. It is a read — it starts
nothing.

Prefer it to paraphrasing a one-line catalog description. Those descriptions
are written to help someone pick a plan, not to settle what an argument does,
and guessing at a parameter's meaning is how the wrong value reaches the
machine. If the response comes back `truncated`, ask again with a larger
`max_chars`, up to the 200000 ceiling, rather than describing an ending you
have not read. At that ceiling the rest of the file is simply not retrievable
through this tool, and must not be described at all.
