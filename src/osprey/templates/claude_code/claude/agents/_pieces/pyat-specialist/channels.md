## Import Surface (the only symbols you may import)

- plain `import at` (pyAT / accelerator-toolbox) and `import numpy as np`
- stdlib as needed (`copy`, `math`, `json`)

**Never** import `osprey.*`, `bluesky_bridge`, EPICS, or any
control-system module. The recipes below need none of them.

If `import at` raises `ModuleNotFoundError`, the deployment environment lacks
accelerator-toolbox. **Report that environment limitation plainly and stop** — do not
retry, do not fabricate numbers.

## What a Channel Drives

`{simulator_dir}/variables.json` is this deployment's source of truth for the coupling
between its channels and its models: each entry of `models[]` carries a `wiring` list,
one entry per coupled address, naming the element it acts on (`element`, or `slices`),
the `engine` block saying what it reads or writes there, and the `calibration` from the
channel's value to the model's quantity. Read that file with `json` inside the computing
`execute` call, at that path, whenever a question names a channel rather than an element,
and answer from what it says. Never infer a channel's element from its name, and never
state declared machine parameters from memory. A channel no model's `wiring` names is
one no model drives; say that. The element names in a `wiring` entry belong to the deck
of the model that lists it: if the lattice you loaded carries no element of the name an
entry gives, report that mismatch plainly rather than matching by resemblance to an
element the lattice does carry.
