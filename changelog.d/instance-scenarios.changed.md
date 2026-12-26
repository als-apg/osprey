**Breaking change:** Each simulator of a deployment has an active scenario set
of its own. On a deployment that runs the virtual accelerator and the stand-in,
`osprey sim apply` and `osprey sim list` act on the one `--target va` or
`--target standin` names; without `--target` they act on the deployment's
default target when that is one of the two, else on `va`. The logbook and the
stored archive follow the `va` set. `simulation.default_scenarios` also accepts
`{va: [...], standin: [...]}`.

Upgrade entry: deployment/054-scenarios-per-simulator
